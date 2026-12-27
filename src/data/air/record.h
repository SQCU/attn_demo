#pragma once
#include "builder.h"
#include "tile_bits.h"

namespace cca::air {
// A logical row names 32 entries in a ragged view. The outer address
// directory finds the source, the inner one finds the spatial interval.
template<bool Place,int Phase> void records(Region& r) {
    if constexpr(Phase==0) r.init({TY_GI64,TY_GI64,TY_GI64},2);
    else r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI32,TY_GF16},2);
    V slab=r.arg(2),arr=r.arg(1);
    V group=r.gid()>>5,p=2*span_rank(r,group);
    V row=arr.load(p),word=group.u64()-arr.load(p+1);
    auto get=[&](unsigned k){return slab.load(row+k);};
    V src=get(0)>>3,parts=get(1)>>3,positions=get(2)>>2;
    V bits=(get(3)>>2)+word,totals=(get(4)>>3)+word,dst=get(5)>>3;
    V n=get(6),heads=get(7)!=0,lane=r.lane(),flag=1<<lane;
    V j=word*32+lane.u64(),valid=j<n,u=slab.as(TY_GI32);
    auto segment=[&] {
        V index=src+(j>>6)*2;
        V k=slab.load(index)+pop(slab.load(index+1)&below(j&63));
        V cell=parts+k*2,address=slab.load(cell)+2*j;
        return std::array{address,cell};
    };
    V mask,keep;
    if constexpr(Place || Phase==2) {
        mask=u.load(bits);keep=(mask&flag)!=0;
    } else {
        keep=r.where(valid,r.u32(0),[&]{
            return r.either(heads,[&]{
                V a=src+3*j,b=choose(j==0,a,a-3);
                return std::array{((j==0)|(slab.load(a)!=slab.load(b))).u32()};
            },[&]{return std::array{(slab.load(segment()[0])!=0).u32()};})[0];
        })!=0;
        mask=unite(choose(keep,flag,0));
        r.when(lane==0,[&]{u.store(bits,mask);});
    }
    V prefix;
    if constexpr(Phase==0) prefix=pop(mask&(flag|(flag-1)));
    else {
        V at=(lane&15).u64()*r.arg(3).load(0).u64()+(r.gid()>>4).u64();
        V plane=r.arg(4);
        if constexpr(Phase==1) {
            plane.store(at,keep.u32().u16().convert(TY_F16));
            return;
        } else {
            V sum=plane.load(at).convert(TY_I16).u32();
            prefix=sum+choose(lane>=16,shuffle(sum,r.u32(15)),0);
        }
    }
    if constexpr(!Place) {
        r.when(lane==31,[&]{slab.store(totals,prefix.u64());});
    } else r.when(keep,[&]{
        V index=slab.load(totals)+(prefix-1).u64();
        r.when(heads,[&]{slab.store(dst+index,j);});
        r.when(heads==0,[&]{
            auto [record,part]=segment();
            V tick=slab.load(record+1).u32();
            V key=r.where(tick!=0,r.u32(0),[&]{return u.load(positions+tick.u64())+1;});
            V target=dst+3*index;
            slab.store(target,key.u64());
            slab.store(target+1,slab.load(part+1));
            slab.store(target+2,slab.load(record));
        });
    });
}
} // namespace cca::air
