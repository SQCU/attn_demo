#pragma once
#include "builder.h"
#include "tile_bits.h"

namespace cca::air {
// A row is one key of the temporal order. Each lane addresses a present
// spatial record. A pair of populations fits one 32-bit shuffle for a
// 32-record tile (32*16 digits and at most 32*160 excess octets).
template<bool Place> void channels(Region& r) {
    r.init({TY_GI64,TY_GI64,TY_GI64},2);
    V slab=r.arg(2),bytes=slab.as(TY_GI8),u=slab.as(TY_GI32);
    V row=packed_row(r,r.gid()>>5,sizeof(tiles::ChannelRow)/8);
    V items=slab.load(row)>>3,count=slab.load(row+1);
    V lane=r.lane(),zero=r.u32(0);
    std::array<V,8> origins;
    auto at=[&](unsigned c){return row*2+6+c;};
    if constexpr(Place) {
        V base=slab.load(row+2);
        for(unsigned c=0;c<4;++c) {
            origins[c]=base;
            origins[c+4]=base+u.load(at(c)).u64();
            base=origins[c+4]+u.load(at(c+4)).u64();
        }
    }
    auto result=r.loop(std::array{r.u64(0),zero,zero,zero,zero,zero,zero,zero,zero},
        [&](auto x){return x[0]<count;},[&](auto x) {
            V j=x[0]+lane.u64();
            auto head=r.where(j<count,std::array{r.u64(0),r.u64(0),r.u64(0)},[&]{
                V a=slab.load(items+3*j+2);
                V mask=bytes.addr(a).as(TY_GI64).load(0);
                V widths=bytes.addr(a+8).as(TY_GI32).load(0).u64();
                return std::array{a+sizeof(tiles::RankHeader),mask,widths};
            });
            auto [p,m,lengths]=head;
            for(unsigned c=0;c<4;++c) {
                V digit=pop((m>>(16*c)).u32()&65535);
                V high=(lengths.u32()>>(8*c))&255;
                V pair=digit|(high<<16),sum;
                if constexpr(Place) {
                    V rank=exclusive(pair);
                    sum=shuffle(rank+pair,r.u32(31));
                    V lo=origins[c]+(x[c+1]+(rank&65535)).u64();
                    V hi=origins[c+4]+(x[c+5]+(rank>>16)).u64();
                    r.loop(std::array{zero},[&](auto b){return b[0]<digit+high;},[&](auto b) {
                        V i=b[0],target=choose(i<digit,lo+i.u64(),hi+(i-digit).u64());
                        bytes.store(target,bytes.load(p+i.u64()));
                        return std::array{i+1};
                    });
                    p=p+(digit+high).u64();
                } else sum=intrinsic("air.simd_sum.u.i32",TY_I32,pair);
                x[c+1]=x[c+1]+(sum&65535);
                x[c+5]=x[c+5]+(sum>>16);
            }
            x[0]=x[0]+32;
            return x;
        });
    if constexpr(!Place) r.when(lane==0,[&]{
        for(unsigned c=0;c<8;++c) u.store(at(c),result[1+c]);
    });
}
} // namespace cca::air
