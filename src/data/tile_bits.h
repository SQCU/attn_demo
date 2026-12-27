// Shared ABI for occupied lanes. Plane k is one machine word, independent
// of the number of live lanes. Mask and ordinal are always in logical order.
#pragma once
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#define CCC_BITS(x) metal::popcount(x)
#else
#include <bit>
#include <cstdint>
#define CCC_BITS(x) std::popcount(x)
#endif

namespace cca { namespace tiles {
#ifdef __METAL_VERSION__
using Slot16=ushort;
using Slot32=uint;
using Slot64=ulong;
#else
using Slot16=uint16_t;
using Slot32=uint32_t;
using Slot64=uint64_t;
#endif

template<class T, unsigned N> struct Planes {
    T mask[N];
    static constexpr unsigned width=8*sizeof(T);
    static inline T below(unsigned n) {return n>=width ? T(~T(0)) : T((T(1)<<n)-1);}
    static inline unsigned rank(T occupied,unsigned i) {
        return CCC_BITS(T(occupied&below(i)));
    }
    static inline T lane(unsigned i) {return T(T(1)<<i);}
#ifndef __METAL_VERSION__
    template<class F> inline void each(F emit) const {
        for(unsigned p=0;p<N;++p) {
            unsigned k=0;
            for(auto live=mask[p];live;live=T(live&(live-1))) {
                emit(p,unsigned(std::countr_zero(live)),k++);
            }
        }
    }
#endif
};
using Sites=Planes<Slot16,4>;
using Register=Planes<Slot64,1>;
using Halves=Planes<Slot32,2>;

// Plane 0 contains candidate starts, 1 contains crossed boundaries,
// 2 contains value changes and 3 contains the carry across the high cut.
// Only a rank and a selection mask survive after resolving the overlap.
enum : unsigned { Candidates, Crossed, Changes, Overhang };
using Coverage=Planes<Slot32,4>;
struct Selection {
    Slot64 starts;
    Slot32 rank;
    Slot32 overhang;
};
struct Arc {Slot32 child,sibling; Slot16 id; unsigned char label;};
struct SpanView {Slot64 address,begin,end;};
struct Measurement {Slot32 start,count,own,mask;};
struct Stripe {
    Slot64 cpuBase,length,words;
    Slot32 grain,reverse,entries;
};
struct Incidence {
#ifdef __METAL_VERSION__
    long weight;
#else
    int64_t weight;
#endif
    Slot32 offset,mask;};
} }
#undef CCC_BITS
