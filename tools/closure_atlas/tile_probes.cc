// Sustained lane-operation rates and register memory bandwidth probes on the
// same worker count, QoS, and page mapping as the field evaluator.
//
// Usage:
//   tile_probes arithmetic [samples=7]
//   tile_probes bandwidth [samples=5]
#include "tile_runtime.h"
#include "field_counters.h"
#include <algorithm>
#include <barrier>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <pthread.h>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace cca::tiles;
using cca::tiles::Size;
using field_counters::Sample;
using namespace std::chrono_literals;

namespace arithmetic_probe {
// No operand traffic inside the timed inner loop. For FP and DOT, one multiply
// plus one addition counts as two ops.
constexpr Size repeat = 16, steps = 1024;
#define CHAINS(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) \
                  X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15)
#define ZERO_V(i) "movi v" #i ".16b,#0\n"
#define ZERO_X(i) "mov x" #i ",#0\n"
#define ADD_X(i) "add x" #i ",x" #i ",#1\n"
#define ADD_H(i) "add v" #i ".8h,v" #i ".8h,v21.8h\n"
#define ADD_S(i) "add v" #i ".4s,v" #i ".4s,v21.4s\n"
#define ADD_D(i) "add v" #i ".2d,v" #i ".2d,v21.2d\n"
#define FMA_D(i) "fmla v" #i ".2d,v20.2d,v20.2d\n"
#define FMA_S(i) "fmla v" #i ".4s,v22.4s,v22.4s\n"
#define DOT(i) "sdot v" #i ".4s,v21.16b,v21.16b\n"
#define BOTH(i) ADD_X(i) FMA_D(i)
#define X(i) "x" #i,
#define V(i) "v" #i,
#define KERNEL(NAME,OP) \
    [[gnu::noinline]] void NAME(){ \
        Size n=steps; \
        asm volatile(CHAINS(ZERO_X) CHAINS(ZERO_V) \
           "fmov v20.2d,#1.0\nmovi v21.16b,#1\nfmov v22.4s,#1.0\n" \
           ".p2align 6\n1:\n.rept %c1\n" CHAINS(OP) \
           ".endr\nsubs %0,%0,#1\nb.ne 1b\n" \
           :"+r"(n):"i"(repeat):CHAINS(X) CHAINS(V) "v20","v21","v22","cc"); \
    }
KERNEL(add_x,ADD_X)
KERNEL(add_h,ADD_H)
KERNEL(add_s,ADD_S)
KERNEL(add_d,ADD_D)
KERNEL(fma_d,FMA_D)
KERNEL(fma_s,FMA_S)
KERNEL(dot,DOT)
KERNEL(both,BOTH)
struct Op {const char* name; Size intops,flops; void (*run)();};
constexpr Op ops[]={
    {"ADD.X",1,0,add_x},{"ADD.8H",8,0,add_h},{"ADD.4S",4,0,add_s},
    {"ADD.2D",2,0,add_d},{"FMLA.2D",0,4,fma_d},{"FMLA.4S",0,8,fma_s},
    {"SDOT.4S",32,0,dot},{"ADD.X+FMLA.2D",1,4,both}
};
struct alignas(128) Count {Size loops;};

int main(int argc, char** argv) {
    const Size n = hardware().workers;
    const Size samples = argc > 2 ? std::stoul(argv[2]) : 7;
    std::vector<Count> count(n);
    std::vector<std::jthread> team;
    Sample a, z;
    std::barrier start(n, [&]() noexcept { a = Sample::now(); });
    std::barrier stop(n, [&]() noexcept { z = Sample::now(); });
    std::barrier next(n);
    std::cout << "workers\tinstruction\tsample\tchains\tns\tcore_cycles\tinstructions\tGINTops\tGFLOPs\n";
    for (Size j = 0; j < n; ++j) team.emplace_back([&, j] {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
        for (auto op : ops) for (Size i = 0; i < samples; ++i) {
            op.run();
            Size k = 0;
            start.arrive_and_wait();
            do { op.run(); ++k; } while (Sample::Clock::now() < a.at + 50ms);
            count[j].loops = k;
            stop.arrive_and_wait();
            if (!j) {
                auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(z.at - a.at).count();
                Size m = 0;
                for (auto c : count) m += c.loops * steps * repeat * 16;
                std::cout << n << '\t' << op.name << '\t' << i << '\t' << m << '\t' << ns
                          << '\t' << z.cycles - a.cycles << '\t' << z.instructions - a.instructions
                          << '\t' << double(m) * op.intops / ns
                          << '\t' << double(m) * op.flops / ns << '\n';
            }
            next.arrive_and_wait();
        }
    });
    team.clear();
    return 0;
}
}  // namespace arithmetic_probe

namespace bandwidth_probe {
// Each worker uses its own disjoint, pre-touched region. QoS is a placement
// request; macOS is free to migrate any worker.
enum class Op {read, write, copy};
#define TILE_LOAD \
    "ldp q0, q1, [%0, #0]\n" \
    "ldp q2, q3, [%0, #32]\n" \
    "ldp q4, q5, [%0, #64]\n" \
    "ldp q6, q7, [%0, #96]\n" \
    "ldp q16, q17, [%0, #128]\n" \
    "ldp q18, q19, [%0, #160]\n" \
    "ldp q20, q21, [%0, #192]\n" \
    "ldp q22, q23, [%0, #224]\n"
#define TILE_STORE \
    "stp q0, q1, [%1, #0]\n" \
    "stp q2, q3, [%1, #32]\n" \
    "stp q4, q5, [%1, #64]\n" \
    "stp q6, q7, [%1, #96]\n" \
    "stp q16, q17, [%1, #128]\n" \
    "stp q18, q19, [%1, #160]\n" \
    "stp q20, q21, [%1, #192]\n" \
    "stp q22, q23, [%1, #224]\n"
#define TILE_CLOBBER "memory","v0","v1","v2","v3","v4","v5","v6","v7", \
                     "v16","v17","v18","v19","v20","v21","v22","v23"
template<Op op>
__attribute__((noinline)) void stream(Byte* begin, Size bytes, Size passes) {
    // 8 vector registers per 128-byte line. Two independent lines per loop.
    // In copy mode the first half is read and the second written.
    const Size half = op == Op::copy ? bytes / 2 : bytes;
    if constexpr (op == Op::write) asm volatile(TILE_LOAD :: "r"(begin) : TILE_CLOBBER);
    for (Size loop = 0; loop < passes; ++loop) {
        Byte* to = begin + (op == Op::copy ? half : 0);
        for (Size i = 0; i < half; i += 256) {
            if constexpr (op == Op::read) asm volatile(TILE_LOAD :: "r"(begin + i) : TILE_CLOBBER);
            if constexpr (op == Op::copy) asm volatile(TILE_LOAD TILE_STORE :: "r"(begin + i), "r"(to + i) : TILE_CLOBBER);
            if constexpr (op == Op::write) asm volatile(TILE_STORE :: "r"(begin), "r"(to + i) : TILE_CLOBBER);
        }
    }
}

struct alignas(128) Volume {Size bytes = 0;};
void run(Byte* pool, Size n, Size bytes, Op op, bool background, int samples) {
    std::vector<Volume> lanes(n);
    Sample start, end;
    std::barrier begin(n, [&]() noexcept { start = Sample::now(); });
    std::barrier complete(n, [&]() noexcept { end = Sample::now(); });
    std::barrier resume(n);
    std::vector<std::jthread> team;
    for (Size lane = 0; lane < n; ++lane) team.emplace_back([&, lane] {
        pthread_set_qos_class_self_np(background ? QOS_CLASS_BACKGROUND : QOS_CLASS_USER_INITIATED, 0);
        auto* base = pool + lane * bytes;
        auto kernel = op == Op::read ? stream<Op::read> : op == Op::write ? stream<Op::write> : stream<Op::copy>;
        const auto stride = std::max<Size>(1, 1024 * 1024 / bytes);
        kernel(base, bytes, 2 * stride);
        for (int j = 0; j < samples; ++j) {
            Size total = 0;
            begin.arrive_and_wait();
            do {
                kernel(base, bytes, stride);
                total += bytes * stride;
            } while (Sample::Clock::now() < start.at + 25ms);
            lanes[lane].bytes = total;
            complete.arrive_and_wait();
            if (!lane) {
                const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end.at - start.at).count();
                Size sum = 0;
                for (auto& v : lanes) sum += v.bytes;
                const auto cyc = end.cycles - start.cycles;
                std::cout << (background ? "background" : "user") << '\t' << n << '\t' << bytes
                          << '\t' << (op == Op::read ? "read" : op == Op::write ? "write" : "copy")
                          << '\t' << j << '\t' << sum << '\t' << ns << '\t' << cyc
                          << '\t' << end.pcycles - start.pcycles
                          << '\t' << end.instructions - start.instructions
                          << '\t' << double(sum) / ns
                          << '\t' << double(cyc) * 128 / sum << '\n';
            }
            resume.arrive_and_wait();
        }
    });
}

int main(int argc, char** argv) {
    const int samples = argc > 2 ? std::stoi(argv[2]) : 5;
    const Size lanes = hardware().workers;
    Pages memory(std::span<Byte>{});
    const auto bytes = lanes * (32UL << 20);
    auto data = std::span(memory.take(bytes), bytes);
    std::memset(data.data(), 0x5a, data.size());
    std::cout << "qos\tworkers\tresident_per_lane\toperation\tsample\tbytes\tns\tcore_cycles\tpcycles\tinstructions\tGBps\tcore_cycles_per_line\n"
              << std::fixed << std::setprecision(5);
    for (auto n : {Size(1), lanes / 2, lanes}) for (bool background : {false, true}) {
        if (!n || (background && n == lanes)) continue;
        for (auto kib : {32, 512, 1024, 2048, 3072, 32768}) {
            for (auto op : {Op::read, Op::write, Op::copy})
                run(data.data(), n, Size(kib) * 1024, op, background, samples);
            std::cout.flush();
        }
    }
    return 0;
}
}  // namespace bandwidth_probe
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: " << argv[0] << " {arithmetic|bandwidth} [samples]\n";
        return 2;
    }
    const std::string_view mode(argv[1]);
    if (mode == "arithmetic") return arithmetic_probe::main(argc, argv);
    if (mode == "bandwidth") return bandwidth_probe::main(argc, argv);
    std::cerr << "usage: " << argv[0] << " {arithmetic|bandwidth} [samples]\n";
    return 2;
}
