#pragma once
#include "builder.h"
#include "tile_bits.h"

namespace cca::air {
// Map each occupied run between its strided four-channel view and the
// exact planar spatial axis of the ANE. Both producers own disjoint sites.
enum class Form { Gather, Scatter, Product };
template<Form mode> void planar(Region& r) {
    r.init({TY_GI64,TY_GI32,TY_GI16,TY_GF16},2);
    V run=r.gid()>>5;
    V directory=r.arg(0),view=r.arg(1),field=r.arg(2),plane=r.arg(3);
    V offset=directory.load(run*2)>>1;
    V row=directory.load(run*2+1);
    V first=row.u32(),n=(row>>32).u32();
    V stride=view.load(6)>>1;
    r.loop(std::array{r.lane()},[&](auto x){return x[0]<n;},[&](auto x){
        auto sample=offset+x[0].u64()*4;
        auto pos=first+x[0];
        if constexpr(mode==Form::Product) {
            V v[4];
            for(unsigned c=0;c<4;++c) v[c]=field.load(sample+c);
            for(unsigned c=0;c<4;++c) field.store(sample+c,tiles::opponent_product(v,c));
        } else for(unsigned c=0;c<4;++c) {
            auto at=pos+stride*c;
            if constexpr(mode==Form::Gather) plane.store(at,field.load(sample+c).convert(TY_F16));
            else field.store(sample+c,plane.load(at).convert(TY_I16));
        }
        return std::array{x[0]+32};
    });
}

// Contraction of a sparse incidence row with four signed channels.
// Address rank, channel presence, digit and carry ranks remain in SSA.
// No scratch output for absent lanes and no append counter.
inline void project(Region& r) {
    r.init({TY_GI64,TY_GI64,TY_GI8},2);
    V tasks=r.arg(0),points=r.arg(1),slab=r.arg(2);
    V row=r.gid()>>4,lane=r.gid()&15,bit=1<<lane,first=r.lane()&16;
    V span=tasks.load(row*4),weights=tasks.load(row*4+1),output=tasks.load(row*4+2);
    V start=span.u32(),stop=start+(span>>32).u32();
    V initial=r.u64(1ULL<<31);
    auto sum=r.loop(std::array{start,initial,initial,initial,initial},
        [&](auto x){return x[0]<stop;},[&](auto x){
            V j=x[0]*2;
            V src=points.load(j+1);
            V weight=slab.as(TY_GI64).load(weights+points.load(j));
            // One quad per occupied column. No substitution of the first
            // sample for empty positions, even on a sparse input row.
            auto y=r.where(((src.u32()&bit)!=0)&(weight!=0),
                           std::array{x[1],x[2],x[3],x[4]},[&]{
                V rank=pop(src.u32()&(bit-1));
                V quad=slab.as(TY_GI64).load((src>>19)+rank.u64());
                std::array<V,4> result;
                for(unsigned c=0;c<4;++c)
                    result[c]=x[c+1]+weight*(quad>>(16*c)).u16().i64();
                return result;
            });
            return std::array{x[0]+1,y[0],y[1],y[2],y[3]};
        });
    std::array<V,4> mask,digit,carry,extra,prefix,position;
    V size=r.u32(12);
    for(unsigned c=0;c<4;++c) {
        V v=(sum[c+1]>>32).u32();
        V zz=(v<<1)^v.ashr(31);
        V y=zz-1;
        digit[c]=min(y,r.u32(255));
        carry[c]=zz-256;
        V n=(zz>=256).u32();
        for(unsigned k=7;k<=28;k+=7) n=n+(zz>=((1u<<k)+256u)).u32();
        V ballot=unite(choose(zz!=0,1<<r.lane(),0));
        mask[c]=(ballot>>first)&65535;
        V rank=exclusive(n);
        position[c]=rank-shuffle(rank,first);
        extra[c]=shuffle(position[c]+n,first+15);
        prefix[c]=size;
        size=size+pop(mask[c])+extra[c];
    }
    V bytes=slab.addr(output>>16);
    r.when(lane==0,[&]{
        r.when(size==12,[&]{
            V cell=tasks.load(row*4+3);
            slab.addr(cell).as(TY_GI64).store(r.u32(0),r.u64(0));
        });
        r.when(size>12,[&]{
            for(unsigned c=0;c<4;++c) {
                bytes.as(TY_GI16).store(r.u32(c),mask[c].u16());
                bytes.store(r.u32(8+c),extra[c].u8());
            }
        });
    });
    for(unsigned c=0;c<4;++c) {
        r.when((mask[c]&bit)!=0,[&]{
            V j=pop(mask[c]&(bit-1));
            bytes.store(prefix[c]+j,digit[c].u8());
            r.when(digit[c]==255,[&]{
                V at=prefix[c]+pop(mask[c])+position[c];
                auto state=r.loop(std::array{at,carry[c]},[](auto x){return x[1]>=128;},[&](auto x){
                    bytes.store(x[0],(x[1]|128).u8());
                    return std::array{x[0]+1,x[1]>>7};
                });
                bytes.store(state[0],state[1].u8());
            });
        });
    }
}
} // namespace cca::air
