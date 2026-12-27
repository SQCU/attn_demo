#pragma once
#include "rows.h"
#include "tile_bits.h"
namespace cca::air {
// One bit-sliced query per lane. Intersection with five planes yields
// the ballot for any radix digit. Query the lane number for a histogram
// and the lane's key for stable peer rank. There is no atomic cursor.
template<bool Place,int Phase> void stable(Region& r) {
    Rank32<Phase> rank(r,sizeof(tiles::DigitRun)/8);
    V slab=rank.slab,u=slab.as(TY_GI32),a=rank.row;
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
    // Each digit owns the column of its populations in successive
    // 32-record ballots. Sixteen inclusive sums (at most 512) give
    // both the block count and every stable destination within it.
    V column=slab.load(a+7)+lane.u64();
    if constexpr(Phase==1) {
        r.loop(std::array{zero},[&](auto x){return x[0]<n;},[&](auto x){
            auto [live,id]=get(x[0]);
            rank.send(column+(x[0]>>9).u64()*32,(x[0]>>5)&15,pop(same(live,id,lane)));
            return std::array{x[0]+32};
        });
        return;
    }
    auto included=[&](V item) {
        return rank.read(column+((item>>9)*32).u64(),(item>>5)&15);
    };
    auto count=[&] {
        if constexpr(Phase==2) {
            return r.loop(std::array{zero,zero},[&](auto x){return x[0]<n;},[&](auto x){
                return std::array{x[0]+512,x[1]+included(min(n-1,x[0]+511))};
            })[1];
        }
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
            V subtotal=x[1],advance;
            if constexpr(Phase==2) {
                V i=x[0].u32(),prefix=included(i);
                V prev=r.where((i&511)!=0,zero,[&]{return included(i-32);});
                subtotal=subtotal+prev.u64();
                advance=choose((i&511)==480,prefix,0);
            } else advance=pop(same(live,id,lane));
            V start=shuffle(subtotal.u32(),id).u64()|(shuffle((subtotal>>32).u32(),id).u64()<<32);
            V item=x[0]+lane.u64(),target=start+pop(peers&(flag-1)).u64();
            r.when(item<n.u64(),[&]{
                V from=src+item*words.u64(),to=dst+target*words.u64();
                r.loop(std::array{zero},[&](auto y){return y[0]<words;},[&](auto y) {
                    u.store(to+y[0].u64(),u.load(from+y[0].u64()));
                    return std::array{y[0]+1};
                });
            });
            return std::array{x[0]+32,x[1]+advance.u64()};
        });
    }
}
} // namespace cca::air
