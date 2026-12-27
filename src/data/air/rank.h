#pragma once
#include "tree.h"
#include "arrays.h"
#include "product.h"

namespace cca::air {
// Rank contraction over one 16-channel physical surface. Support counts
// use one column. Arbitrary unsigned counts use ten base-128 digits.
// The largest partial sum is 16*127=2032, and 16*64=1024 for a mask.
// Recombination is integer addition, including carry between digits.
template<bool Support,bool Gather,bool Down=false> void rank_columns(Region& r) {
    V j,i,n,pitch,tags,columns,values,totals;
    if constexpr(Support) {
        r.init({TY_GI64,TY_GI64,TY_GI8,TY_GI16,TY_GI64,TY_GI8,TY_GI8,TY_GI8,TY_GF16},1);
        auto config=r.arg(0);
        j=r.gid().u64();i=j+config.load(4);pitch=config.load(5);
        n=config.load(1);tags=config.load(2);columns=r.arg(8);totals=r.arg(4);
    } else {
        r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI32,TY_GF16},2);
        Ordinal a(r);
        j=r.gid().u64();i=a.i;n=a.n;tags=a.tags;values=a.x;totals=a.totals;
        pitch=r.arg(3).load(0).u64();columns=r.arg(4);
    }
    V live=i<n;
    auto lane=r.lane();
    constexpr unsigned digits=Support?1:10;
    V start=(j&15)*pitch+(j>>4)*digits;
    if constexpr(Gather) {
        V value,tag;
        if constexpr(Support) {
            Tree x(r);
            auto [count,fault]=x.survey(i);
            value=count.u64();tag=fault;
        } else {
            value=r.where(live,r.u64(0),[&]{return values.load(i);});
            V seen=unite(choose((value>>63)!=0,1<<lane,0));
            V first=pop((seen&(0-seen))-1)&31;
            V fault=Paths::move(value,first);
            tag=choose(((tags&1)!=0)&(seen!=0),fault,0);
        }
        for(unsigned k=0;k<digits;++k)
            columns.store(start+k,((value>>(7*k))&127).u16().convert(TY_F16));
        if constexpr(!Down) r.when(lane==31,[&]{totals.store(i>>5,tag);});
    } else {
        V sum=r.u64(0);
        for(unsigned k=0;k<digits;++k)
            sum=sum+(columns.load(start+k).convert(TY_I16).u64()<<(7*k));
        V left=Paths::move(sum,r.u32(15));
        V prev=Paths::move(sum,(lane-1)&31);
        V before=choose((lane&15)==0,0,prev)+choose(lane>=16,left,0);
        if constexpr(Support) {
            r.when(live&((tags&2)!=0),[&]{r.arg(3).store(i,before.u16());});
        } else if constexpr(Down) {
            r.when(live,[&]{values.store(i,totals.load(i>>5)+before);});
        } else r.when(live&((tags&2)!=0),[&]{values.store(i,before);});
        if constexpr(!Down) r.when(lane==31,[&]{
            V fault=totals.load(i>>5);
            totals.store(i>>5,choose(fault!=0,fault,left+sum));
        });
    }
}
} // namespace cca::air
