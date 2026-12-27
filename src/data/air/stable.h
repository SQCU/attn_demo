#pragma once
#include "builder.h"
#include "tile_bits.h"
namespace cca::air {
// One bit-sliced query per lane. Intersection with five planes yields
// the ballot for any radix digit. Query the lane number for a histogram
// and the lane's key for stable peer rank. There is no atomic cursor.
template<bool Place> void stable(Region& r) {
    r.init({TY_GI64,TY_GI64,TY_GI64},2);
    V slab=r.arg(2),u=slab.as(TY_GI32);
    V a=packed_row(r,r.gid()>>5,sizeof(tiles::DigitRun)/8);
    V src=slab.load(a)>>2,dst=slab.load(a+1)>>2;
    V base=slab.load(a+2)>>3,rows=slab.load(a+3),ordinal=slab.load(a+4);
    V shape=slab.load(a+5),words=shape.u32(),n=(shape>>32).u32(),shift=slab.load(a+6).u32();
    V wide=slab.load(a+6)>>32;
    V lane=r.lane(),flag=1<<lane,zero=r.u32(0);
    auto index=base+rows*lane.u64()+ordinal;
    auto get=[&](V i) {
        V pos=i+lane,live=pos<n;
        V id=r.where(live,zero,[&]{
            V base=src+pos.u64()*words.u64();
            V key=u.load(base).u64();
            V high=r.where((wide!=0)&(shift>=28),r.u64(0),[&]{return u.load(base+1).u64()<<32;});
            return ((key|high)>>shift.u64()).u32()&31;
        });
        return std::array{unite(choose(live,flag,0)),id};
    };
    auto same=[&](V live,V id,V want) {
        for(unsigned j=0;j<tiles::DigitRun::depth;++j) {
            V ones=unite(choose(((id>>j)&1)!=0,flag,0));
            live=live&choose(((want>>j)&1)!=0,ones,ones^UINT32_MAX);
        }
        return live;
    };
    auto count=[&] {
        return r.loop(std::array{zero,zero},[&](auto x){return x[0]<n;},[&](auto x) {
            auto [live,id]=get(x[0]);
            return std::array{x[0]+32,x[1]+pop(same(live,id,lane))};
        })[1];
    };
    if constexpr(!Place) slab.store(index,count().u64());
    else {
        V offset=r.either(rows==1,[&]{return std::array{exclusive(count()).u64()};},
                                  [&]{return std::array{slab.load(index)};})[0];
        r.loop(std::array{r.u64(0),offset},[&](auto x){return x[0]<n.u64();},[&](auto x) {
            auto [live,id]=get(x[0].u32());
            V peers=same(live,id,id);
            V owned=same(live,id,lane);
            V start=shuffle(x[1].u32(),id).u64()|(shuffle((x[1]>>32).u32(),id).u64()<<32);
            V item=x[0]+lane.u64(),target=start+pop(peers&(flag-1)).u64();
            r.when(item<n.u64(),[&]{
                V from=src+item*words.u64(),to=dst+target*words.u64();
                r.loop(std::array{zero},[&](auto y){return y[0]<words;},[&](auto y) {
                    u.store(to+y[0].u64(),u.load(from+y[0].u64()));
                    return std::array{y[0]+1};
                });
            });
            return std::array{x[0]+32,x[1]+pop(owned).u64()};
        });
    }
}
} // namespace cca::air
