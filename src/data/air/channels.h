#pragma once
#include "builder.h"
#include "tile_bits.h"

namespace cca::air {
// A row is one key of the temporal order. Each lane addresses a present
// spatial record. A pair of populations fits one 32-bit shuffle for a
// 32-record tile (32*16 digits and at most 32*160 excess octets).
// Tensor projection uses three exact counts per channel. Each record
// contains up to 16 significant digits. A carry length is split into
// low seven bits and its remaining bit. No sum exceeds 16*127.
template<bool Place,int Phase=0> void channels(Region& r) {
    if constexpr(Phase==0) r.init({TY_GI64,TY_GI64,TY_GI64},2);
    else r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI32,TY_GF16},Phase==1?4:2);
    V slab=r.arg(2),bytes=slab.as(TY_GI8),u=slab.as(TY_GI32);
    V row,column,pitch,plane;
    constexpr auto stride=sizeof(tiles::ChannelRow)/8;
    if constexpr(Phase==0) row=packed_row(r,r.gid()>>5,stride);
    else {
        V i=r.gid()>>5,part=span_rank(r,i)*2;
        row=r.arg(1).load(part)+i.u64()*stride;
        column=r.arg(1).load(part+1)+slab.load(row+7);
        pitch=r.arg(3).load(0).u64();plane=r.arg(4);
    }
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
    auto result=r.loop(std::array{r.u64(0),zero,zero,zero,zero,zero,zero,zero,zero,r.u64(0)},
        [&](auto x){return x[0]<count;},[&](auto x) {
            V j=x[0]+lane.u64();
            if constexpr(!Place && Phase!=1) {
                V width=r.where(j<count,zero,[&]{return (slab.load(items+3*j)>>32).u32();});
                x[9]=x[9]+intrinsic("air.simd_sum.u.i32",TY_I32,width).u64();
            }
            V index;
            if constexpr(Phase!=0) index=column+12*(j>>4)+(j&15)*pitch;
            std::array head{r.u64(0),r.u64(0),r.u64(0)};
            if constexpr(Place || Phase!=2) head=r.where(j<count,head,[&]{
                V a=slab.load(items+3*j+2);
                V mask=bytes.addr(a).as(TY_GI64).load(0);
                V widths=bytes.addr(a+8).as(TY_GI32).load(0).u64();
                return std::array{a+sizeof(tiles::RankHeader),mask,widths};
            });
            auto [p,m,lengths]=head;
            for(unsigned c=0;c<4;++c) {
                V digit=pop((m>>(16*c)).u32()&65535);
                V high=(lengths.u32()>>(8*c))&255;
                V pair=digit|(high<<16),sum,rank;
                if constexpr(Phase==1) {
                    r.when(j<count,[&]{
                        V at=index+3*c;
                        plane.store(at,digit.u16().convert(TY_F16));
                        plane.store(at+1,(high&127).u16().convert(TY_F16));
                        plane.store(at+2,(high>>7).u16().convert(TY_F16));
                    });
                    continue;
                }
                if constexpr(Phase==2) {
                    V prefix=r.where(j<count,zero,[&]{
                        V at=index+3*c;
                        auto read=[&](unsigned k){return plane.load(at+k).convert(TY_I16).u32();};
                        return read(0)|((read(1)+(read(2)<<7))<<16);
                    });
                    V both=prefix+choose(lane>=16,shuffle(prefix,r.u32(15)),0);
                    sum=shuffle(both,min(r.u32(31),(count-x[0]-1).u32()));
                    rank=both-pair;
                } else if constexpr(Place) {
                    rank=exclusive(pair);
                    sum=shuffle(rank+pair,r.u32(31));
                } else sum=intrinsic("air.simd_sum.u.i32",TY_I32,pair);
                if constexpr(Place) {
                    V lo=origins[c]+(x[c+1]+(rank&65535)).u64();
                    V hi=origins[c+4]+(x[c+5]+(rank>>16)).u64();
                    r.loop(std::array{zero},[&](auto b){return b[0]<digit+high;},[&](auto b) {
                        V i=b[0],target=choose(i<digit,lo+i.u64(),hi+(i-digit).u64());
                        bytes.store(target,bytes.load(p+i.u64()));
                        return std::array{i+1};
                    });
                    p=p+(digit+high).u64();
                }
                x[c+1]=x[c+1]+(sum&65535);
                x[c+5]=x[c+5]+(sum>>16);
            }
            x[0]=x[0]+32;
            return x;
        });
    if constexpr(!Place && Phase!=1) r.when(lane==0,[&]{
        for(unsigned c=0;c<8;++c) u.store(at(c),result[1+c]);
        slab.store(row+2,result[9]);
    });
}
} // namespace cca::air
