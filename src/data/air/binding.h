#pragma once
#include "rows.h"

namespace cca::air {
template<int Phase> void binding_index(Region& r) {
    r.array<Phase>({TY_GI64,TY_GI64,TY_GI64,TY_GI64,TY_GI64},2);
    auto cfg=r.arg(0),sites=r.arg(1),bases=r.arg(2),values=r.arg(3),dst=r.arg(4);
    auto i=r.gid().u64()+cfg.load(4),row=i>>5,n=cfg.load(2);
    V k=sites.load(min(i,n-1))-cfg.load(0),hit=(i<n)&(k<cfg.load(1));
    V end=Rank32<Phase>(r).sum(hit.u32());
    if constexpr(Phase==1) return;
    r.when((cfg.load(3)==0)&(r.lane()==31),[&]{bases.store(row,end.u64());});
    r.when((cfg.load(3)!=0)&hit,[&]{
        V slot=2*(bases.load(row)+end.u64()-1);
        dst.store(slot,k);
        dst.store(slot+1,values.load(i));
    });
}

// Bit counts modulo two are XOR prefixes. Subtract the prefix just
// before the first occurrence of this key. Only a run extending into
// an earlier block can have a nonzero inherited parity.
template<int Phase> void restore_values(Region& r) {
    r.array<Phase>({TY_GI64,TY_GI64,TY_GI64,TY_GI8,TY_GI64},1);
    V cfg=r.arg(0),sites=r.arg(1),values=r.arg(2),out=r.arg(3),parent=r.arg(4);
    V lo=cfg.load(0),extent=cfg.load(1),n=cfg.load(2),mode=cfg.load(3);
    V i=r.gid().u64()+cfg.load(4),j=min(i,n-1),row=i>>5,lane=r.lane();
    V ordered=(mode&4)!=0,fold=(mode&tiles::BindingFold)!=0,prefix=(mode&tiles::BindingPrefix)!=0;
    V k=sites.load(choose(ordered,j*2,j))-choose(ordered,0,lo);
    V value=r.either(ordered,[&]{return std::array{sites.load(2*j+1)};},
        [&]{return std::array{values.load(j)};})[0];
    V result=r.where((mode&6)==6,value,[&]{
        V bit=1<<lane,all=r.u32(0);
        Rank32<Phase> scan(r);
        for(unsigned b=0;b<8;++b) {
            V x=(value.u32()>>b)&1;
            V parity=scan.sum(x,b,8)&1;
            all=all|(parity<<b);
        }
        if constexpr(Phase==1) return value;
        V previous=(lane-1)&31;
        V prev=shuffle(k.u32(),previous).u64()|(shuffle((k>>32).u32(),previous).u64()<<32);
        V heads=unite(choose((k!=prev)|(lane==0),bit,0))&(bit|(bit-1));
        for(unsigned b=1;b<32;b*=2) heads=heads|(heads>>b);
        V v=all^choose(heads!=1,shuffle(all,(pop(heads)-2)&31),0);
        return r.where(((mode&32)!=0)&(fold==0)&(row!=0),v.u64(),[&]{
            V p=2*row-2;
            return v.u64()^choose(parent.load(p)==k,parent.load(p+1),0);
        });
    });
    if constexpr(Phase==1) return;
    r.when(fold&(i<n)&((lane==31)|(i+1==n)),[&]{
        parent.store(row*2,k);parent.store(row*2+1,result);
    });
    r.when(prefix&(i<n),[&]{sites.store(2*i+1,result);});
    r.when(((mode&24)==0)&(i<n)&(k<extent),[&]{
        V next=sites.load(choose(ordered,min(j+1,n-1)*2,j));
        r.when((ordered==0)|((j+1)==n)|(next!=k),[&]{
            r.when((mode&1)!=0,[&]{out.as(TY_GI64).store(k,result);});
            r.when((mode&1)==0,[&]{
                V v=r.where((mode&2)!=0,result,[&]{return result^out.load(k).u64();});
                out.store(k,v.u8());
            });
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
