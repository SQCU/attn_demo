// Sustained lane-operation rates on the same worker count and QoS
// as the field evaluator. No operand traffic inside the timed inner loop.
// For FP and DOT, one multiply plus one addition counts as two ops.
#include "tile_runtime.h"
#include "field_counters.h"
#include <barrier>
#include <iostream>
#include <pthread.h>
#include <vector>

namespace {
using namespace cca::tiles;
using field_counters::Sample;
constexpr Size repeat=16, steps=1024;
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
}
int main(int argc,char** argv) {
    const Size n=hardware().workers;
    const Size samples=argc>1?std::stoul(argv[1]):7;
    std::vector<Count> count(n);
    std::vector<std::jthread> team;
    Sample a,z;
    std::barrier start(n,[&]() noexcept {a=Sample::now();});
    std::barrier stop(n,[&]() noexcept {z=Sample::now();});
    std::barrier next(n);
    std::cout<<"workers\tinstruction\tsample\tchains\tns\tcore_cycles\tinstructions\tGINTops\tGFLOPs\n";
    for(Size j=0;j<n;++j) team.emplace_back([&,j] {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED,0);
        for(auto op:ops) for(Size i=0;i<samples;++i) {
            op.run();
            Size k=0;
            start.arrive_and_wait();
            do {op.run();++k;} while(Sample::Clock::now()<a.at+std::chrono::milliseconds(50));
            count[j].loops=k;
            stop.arrive_and_wait();
            if(!j) {
                auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(z.at-a.at).count();
                Size m=0;
                for(auto c:count) m+=c.loops*steps*repeat*16;
                std::cout<<n<<'\t'<<op.name<<'\t'<<i<<'\t'<<m<<'\t'<<ns<<'\t'<<z.cycles-a.cycles
                  <<'\t'<<z.instructions-a.instructions<<'\t'<<double(m)*op.intops/ns
                  <<'\t'<<double(m)*op.flops/ns<<'\n';
            }
            next.arrive_and_wait();
        }
    });
    team.clear();
}
