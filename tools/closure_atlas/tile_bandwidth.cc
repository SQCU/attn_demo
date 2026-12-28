// Sustained register loads, stores and paired transfers on the production
// page mapping. Each worker uses its own disjoint, pre-touched region.
// QoS is a placement request. macOS is free to migrate any worker.
#include "tile_runtime.h"
#include <vector>
#include "field_counters.h"
#include <barrier>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <pthread.h>
using namespace cca::tiles;
using field_counters::Sample;
using namespace std::chrono_literals;

enum class Op {read,write,copy};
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
__attribute__((noinline)) void stream(Byte* begin,Size bytes,Size passes) {
    // 8 vector registers per 128-byte line. Two independent lines per
    // loop. In copy mode the first half is read and the second written.
    const Size half=op==Op::copy?bytes/2:bytes;
    if constexpr(op==Op::write) asm volatile(TILE_LOAD :: "r"(begin): TILE_CLOBBER);
    for (Size loop=0;loop<passes;++loop) {
        Byte* to=begin+(op==Op::copy?half:0);
        for(Size i=0;i<half;i+=256) {
            if constexpr(op==Op::read) asm volatile(TILE_LOAD :: "r"(begin+i): TILE_CLOBBER);
            if constexpr(op==Op::copy) asm volatile(TILE_LOAD TILE_STORE :: "r"(begin+i),"r"(to+i): TILE_CLOBBER);
            if constexpr(op==Op::write)
                asm volatile(TILE_STORE :: "r"(begin),"r"(to+i): TILE_CLOBBER);
        }
    }
}

struct alignas(128) Volume {Size bytes=0;};
void run(Byte* pool,Size n,Size bytes,Op op,bool background,int samples) {
    std::vector<Volume> lanes(n);
    Sample start,end;
    std::barrier begin(n,[&]() noexcept {start=Sample::now();});
    std::barrier complete(n,[&]() noexcept {end=Sample::now();});
    std::barrier resume(n);
    std::vector<std::jthread> team;
    for (Size lane=0;lane<n;++lane) team.emplace_back([&,lane] {
        pthread_set_qos_class_self_np(background?QOS_CLASS_BACKGROUND:QOS_CLASS_USER_INITIATED,0);
        auto* base=pool+lane*bytes;
        auto kernel=op==Op::read ? stream<Op::read> : op==Op::write ? stream<Op::write> : stream<Op::copy>;
        const auto stride=std::max<Size>(1,1024*1024/bytes);
        kernel(base,bytes,2*stride);
        for(int j=0;j<samples;++j) {
            Size total=0;
            begin.arrive_and_wait();
            do {
                kernel(base,bytes,stride);
                total+=bytes*stride;
            } while (Sample::Clock::now()<start.at+25ms);
            lanes[lane].bytes=total;
            complete.arrive_and_wait();
            if(!lane) {
                const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(end.at-start.at).count();
                Size sum=0;
                for(auto& v:lanes) sum+=v.bytes;
                const auto cyc=end.cycles-start.cycles;
                std::cout<<(background?"background":"user")<<'\t'<<n<<'\t'<<bytes<<'\t'
                  <<(op==Op::read?"read":op==Op::write?"write":"copy")<<'\t'<<j<<'\t'<<sum
                  <<'\t'<<ns<<'\t'<<cyc<<'\t'<<end.pcycles-start.pcycles<<'\t'<<end.instructions-start.instructions
                  <<'\t'<<double(sum)/ns<<'\t'<<double(cyc)*128/sum<<'\n';
            }
            resume.arrive_and_wait();
        }
    });
}
int main(int argc,char** argv) {
    const int samples=argc>1?std::stoi(argv[1]):5;
    const Size lanes=hardware().workers;
    Pages memory(std::span<Byte>{});
    const auto bytes=lanes*(32UL<<20);
    auto data=std::span(memory.take(bytes),bytes);
    std::memset(data.data(),0x5a,data.size());
    std::cout<<"qos\tworkers\tresident_per_lane\toperation\tsample\tbytes\tns\tcore_cycles\tpcycles\tinstructions\tGBps\tcore_cycles_per_line\n"
             <<std::fixed<<std::setprecision(5);
    for (auto n:{Size(1),lanes/2,lanes}) for(bool background:{false,true}) {
        if (!n || (background && n==lanes)) continue;
        for(auto kib:{32,512,1024,2048,3072,32768}) {
            for(auto op:{Op::read,Op::write,Op::copy})
                run(data.data(),n,Size(kib)*1024,op,background,samples);
            std::cout.flush();
        }
    }
}
