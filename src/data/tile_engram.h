// Shared Engram vocabulary and pre-action histories. Host evaluation
// and direct AIR emission instantiate the same order of all 24 heads.
#pragma once
#include "tile_bits.h"
namespace cca::tiles::engram {
enum Field {X0,X1,X2,X3,S0,S1,S2,E1,E2};
struct Head {Slot64 salt;unsigned n;Field field[5];};
inline constexpr Head heads[]={
    {0x243f6a8885a308d3ULL,2,{X1,X0}},
    {0x13198a2e03707344ULL,2,{X1,X0}},
    {0xa4093822299f31d0ULL,2,{X1,X0}},
    {0x082efa98ec4e6c89ULL,2,{X1,X0}},
    {0x452821e638d01377ULL,3,{X2,X1,X0}},
    {0xbe5466cf34e90c6cULL,3,{X2,X1,X0}},
    {0xc0ac29b7c97c50ddULL,3,{X2,X1,X0}},
    {0x3f84d5b5b5470917ULL,3,{X2,X1,X0}},
    {0x9216d5d98979fb1bULL,4,{X3,X2,X1,X0}},
    {0xd1310ba698dfb5acULL,4,{X3,X2,X1,X0}},
    {0x2ffd72dbd01adfb7ULL,4,{X3,X2,X1,X0}},
    {0xb8e1afed6a267e96ULL,4,{X3,X2,X1,X0}},
    {0xba7c9045f12c7f99ULL,2,{S0,X0}},
    {0x24a19947b3916cf7ULL,2,{S0,X0}},
    {0x0801f2e2858efc16ULL,3,{S0,E1,X0}},
    {0x636920d871574e69ULL,3,{S0,E1,X0}},
    {0xa458fea3f4933d7eULL,4,{S0,E2,E1,X0}},
    {0x0d95748f728eb658ULL,4,{S0,E2,E1,X0}},
    {0x718bcd5882154aeeULL,3,{S1,S0,X0}},
    {0x7b54a41dc25a59b5ULL,3,{S1,S0,X0}},
    {0x9c30d5392af26013ULL,3,{S0,X1,X0}},
    {0xc5d1b023286085f0ULL,4,{S0,X2,X1,X0}},
    {0xca417918b8db38efULL,4,{S2,S1,S0,X0}},
    {0x8e79dcb0603a180eULL,5,{S0,X3,X2,X1,X0}},
};
template<class T,class Emit> inline void keys(const std::array<T,9>& history,Emit emit) {
    for(unsigned i=0;i<std::size(heads);++i) {
        const auto& h=heads[i];
        auto v=scramble(history[h.field[0]]^h.salt);
        for(unsigned j=1;j<h.n;++j) v=scramble(v^history[h.field[j]]);
        emit(i,v);
    }
}
} // namespace cca::tiles::engram
