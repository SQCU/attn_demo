#pragma once
#include "rows.h"

namespace cca::air {
inline void binding_index(Region& r) {
    r.init({TY_GI64,TY_GI64,TY_GI64},2);
    auto args=r.arg(0),site=r.arg(1),dest=r.arg(2);
    auto j=r.gid().u64();
    dest.store(j*2,min(site.load(j)-args.load(0),args.load(1)));
    dest.store(j*2+1,j);
}

inline void restore_values(Region& r) {
    r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI8},3);
    V args=r.arg(0),sites=r.arg(1),values=r.arg(2),out=r.arg(3);
    V lo=args.load(0),extent=args.load(1),n=args.load(2),mode=args.load(3);
    V j=r.gid().u64(),ordered=(mode&4)!=0;
    V k=sites.load(choose(ordered,j*2,j))-choose(ordered,0,lo);
    V next=sites.load(choose(ordered,min(j+1,n-1)*2,j));
    V last=(ordered==0)|((j+1)==n)|(next!=k);
    r.when((k<extent)&last,[&]{
        V source=r.where(ordered,j,[&]{return sites.load(j*2+1);});
        V value=values.load(source);
        r.when((mode&1)!=0,[&]{out.as(TY_GI64).store(k,value);});
        r.when((mode&1)==0,[&]{
            V byte=r.where((mode&2)!=0,value,[&]{
                V hi=choose(ordered,j,0);
                return r.loop(std::array{hi,value^out.load(k).u64()},[&](auto x){
                    V p=choose(x[0]==0,0,x[0]-1);
                    return (x[0]!=0)&(sites.load(p*2)==k);
                },[&](auto x){
                    V prev=x[0]-1;
                    return std::array{prev,x[1]^values.load(sites.load(2*prev+1))};
                })[1];
            });
            out.store(k,byte.u8());
        });
    });
}

// One warp owns 32 output addresses. A sorted support has at most 32
// hits in this interval. One common lower bound and an OR ballot give
// every output lane its value rank with no private rank buffer.
template<int Phase> void refinements(Region& r) {
    r.array<Phase>({TY_GI64,TY_GI64,TY_GI64,TY_GI64,TY_GI64},4);
    Rank32<Phase> rank(r);
    auto cfg=r.arg(0),sites=r.arg(1),values=r.arg(2),steps=r.arg(3),out=r.arg(4);
    V i=r.gid().u64()+cfg.load(4),begin=i&(UINT64_MAX-31),limit=cfg.load(1);
    V lane=r.lane(),bit=1<<lane,zero=r.u64(0);
    auto answer=r.loop(std::array{zero,zero},[&](auto x){return x[0]<limit;},[&](auto x){
        V rec=x[0]*4,start=steps.load(rec),count=steps.load(rec+2);
        V value=r.where((sites.load(start)<(begin+32))&(sites.load(start+count-1)>=begin),x[1],[&]{
            V first=r.loop(std::array{zero,count},[&](auto b){return b[0]<b[1];},[&](auto b) {
                V m=(b[0]+b[1])>>1,lower=sites.load(start+m)<begin;
                return std::array{choose(lower,m+1,b[0]),choose(lower,b[1],m)};
            })[0];
            V j=first+lane.u64();
            V pos=sites.load(start+min(j,count-1))-begin;
            V domain=unite(choose((j<count)&(pos<32),1<<(pos.u32()&31),0));
            V ordinal;
            if constexpr(!Phase) ordinal=pop(domain&(bit-1));
            else {
                V group=(r.gid()>>5).u64()*limit+x[0];
                ordinal=rank.sum_at((domain>>lane)&1,2*group)-1;
                if constexpr(Phase==1) return x[1];
            }
            return r.where((domain&bit)!=0,x[1],[&]{
                V k=steps.load(rec+1)+first+ordinal.u64();
                V code=steps.load(rec+3),mag=r.u64(1)<<(code>>1);
                V set=values.load(k)!=0,neg=(x[1]>>63)!=0;
                V delta=choose(neg,0-mag,mag);
                return choose((code&1)!=0,choose(set,0-mag,mag),x[1]+choose(set,delta,0));
            });
        });
        return std::array{x[0]+1,value};
    });
    if constexpr(Phase!=1) r.when(i<cfg.load(0),[&]{out.store(i,answer[1]);});
}
} // namespace cca::air
