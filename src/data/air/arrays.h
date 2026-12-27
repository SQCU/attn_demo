#pragma once
#include "rows.h"

namespace cca::air {
// The three partial sums (27 + 27 + 10 bits) each fit an unsigned
// 32-bit register across 32 lanes, even when the total crosses 2^32.
inline V prefix64(V value) {
    constexpr uint32_t mask=(1u<<27)-1;
    V a=exclusive(value.u32()&mask),b=exclusive((value>>27).u32()&mask);
    V c=exclusive((value>>54).u32());
    return a.u64()+(b.u64()<<27)+(c.u64()<<54);
}
struct Ordinal {
    V i,n,tags,x,totals;
    explicit Ordinal(Region& r) {
        V row=r.gid()>>5,j=span_rank(r,row)*2,view=r.arg(1),slab=r.arg(2);
        V start=view.load(j+1).u32(),entry=slab.addr(view.load(j));
        x=slab.addr(entry.load(0)>>3);
        totals=slab.addr(entry.load(1)>>3);
        i=(r.gid()-(start<<5)).u64();n=entry.load(2);tags=entry.load(3);
    }
};
inline void rank_reduce(Region& r) {
    r.init({TY_GI64,TY_GI64,TY_GI64},2);
    auto [i,n,tags,x,totals]=Ordinal{r};
    V v=r.where(i<n,r.u64(0),[&]{return x.load(i);});
    V rank=prefix64(v),sum=rank+v;
    // Negative tagged counts name the first faulty word. Every raw
    // rank is below 2^54, leaving the upper bit outside its domain.
    V total=r.where((tags&1)!=0,sum,[&]{
        V seen=unite(choose((v>>63)!=0,1<<r.lane(),0));
        V first=pop((seen&(0-seen))-1)&31;
        V tag=shuffle(v.u32(),first).u64()|(shuffle((v>>32).u32(),first).u64()<<32);
        return choose(seen!=0,tag,sum);
    });
    r.when((i<n)&((tags&2)!=0),[&]{x.store(i,rank);});
    r.when(r.lane()==31,[&]{totals.store(i>>5,total);});
}
inline void rank_rebase(Region& r) {
    r.init({TY_GI64,TY_GI64,TY_GI64},2);
    auto [i,n,tags,x,totals]=Ordinal{r};
    V width=r.where(i<n,r.u64(0),[&]{return x.load(i);});
    V rank=prefix64(width)+totals.load(i>>5);
    r.when(i<n,[&]{x.store(i,rank);});
}

// Two byte broadcasts per 16 scope entries. Seeding channel zero
// suffices for the lower-triangular product to fill a whole column.
// A plain byte copy has no scope column and bids for memory moves only.
template<int Phase> void transfer(Region& r) {
    r.array<Phase>({TY_GI64,TY_GI8,TY_GI8,TY_GI16,TY_GI8},2);
    V cfg=r.arg(0),flags=cfg.load(0),i=r.gid().u64()+cfg.load(4);
    V key=cfg.load(1);
    if constexpr(Phase) {
        Rank32<Phase> rank(r);
        V col=(r.gid()>>5).u64()*2,lane=r.lane();
        if constexpr(Phase==1) {
            V part=(key>>((lane>>4).u64()*8))&255;
            rank.send(col+(lane>>4).u64(),lane&15,choose((lane&15)==0,part,0));
            return;
        } else {
            V lo=rank.read(col,lane>>1),hi=rank.read(col+1,lane>>1);
            key=(lo|(hi<<8)).u64();
        }
    }
    r.when(i<cfg.load(2),[&]{
        r.when((flags&1)!=0,[&]{r.arg(2).store(i,r.arg(1).load(i));});
        r.when(((flags&2)!=0)&((i&1)==0),[&]{r.arg(3).store(i>>1,key.u16());});
    });
}

// A single transition at the first admitted prediction generates all
// the weights in a warp. A physical stripe cannot move this logical cut.
template<int Phase> void targets(Region& r) {
    r.array<Phase>({TY_GI64,TY_GI16,TY_GI16,TY_GI16,TY_GI16,TY_GI32},2);
    V cfg=r.arg(0),i=r.gid().u64()+cfg.load(4),key=cfg.load(0),skip=cfg.load(1),n=cfg.load(2);
    V shape=cfg.load(3),materialize=(shape&1)!=0;
    V active=i>=skip;
    if constexpr(Phase) {
        V start=(i==skip)|((r.lane()==0)&active);
        V w=Rank32<Phase>(r).sum(start.u32());
        if constexpr(Phase==1) return;
        active=w!=0;
    }
    r.when(i<(shape>>1),[&]{
        V id=r.arg(1).load(i);
        r.when(materialize,[&]{r.arg(2).store(i,id);});
        r.when(i<n,[&]{
            r.arg(3).store(i,id);
            r.when(materialize,[&]{r.arg(4).store(i,key.u16());});
        });
        r.arg(5).store(i,choose(active,r.u32(0x3f800000),0));
    });
}

// A 32-lane group keeps two bins per lane. The bit planes of the
// first significant bit give both the membership of a bin and all
// earlier sites in the same bin. No atomics or dense site directory.
template<bool Scatter,int Phase>
void planes(Region& r) {
    r.array<Phase>({TY_GI64,TY_GI64,TY_GI64,TY_GI64,TY_GI64},Scatter?3:2);
    Rank32<Phase> scan(r);
    V shape=r.arg(0),input=r.arg(1),counts=r.arg(2),sites=r.arg(3),values=r.arg(4);
    V row=(r.gid().u64()+shape.load(4))>>5,lane=r.lane(),bit=1<<lane;
    V size=shape.load(0),grain=shape.load(1),left=row*grain,right=min(left+grain,size);
    V minimum=shape.load(2).u32();
    V column=(r.gid()>>5).u64()*64*((grain+511)>>9)+lane.u64();
    auto end=r.loop(std::array{left,r.u32(0),r.u32(0)},
        [&](auto x){return x[0]<right;},[&](auto x) {
            V item=x[0]-left;
            if constexpr(Phase==2 && !Scatter) {
                V j=min(right-left-1,item+511);
                return std::array{x[0]+512,x[1]+scan.template included<64>(column,j),
                                             x[2]+scan.template included<64>(column+32,j)};
            }
            V i=x[0]+lane.u64();
            V v=r.where(i<right,r.u64(0),[&]{return input.load(i);});
            V sign=v.ashr(63),bits=(v^sign)-sign;
            for(unsigned d=1;d<=32;d*=2) bits=bits|(bits>>d);
            V level=pop(bits).u32()-1;
            V live=unite(choose(v!=0,bit,0)),bin=live,peers=live;
            V high;
            for(unsigned k=0;k<6;++k) {
                V domain=(level&(1u<<k))!=0;
                V occupancy=unite(choose(domain,bit,0));
                if(k==5) high=occupancy;
                else bin=bin&choose((lane&(1u<<k))!=0,occupancy,occupancy^0xffffffffu);
                if constexpr(Scatter)
                    peers=peers&choose(domain,occupancy,occupancy^0xffffffffu);
            }
            V low=pop(bin&(high^0xffffffffu)),upper=pop(bin&high);
            if constexpr(Phase==1) {
                scan.template ballot<64>(column,item,low);
                scan.template ballot<64>(column+32,item,upper);
                return std::array{x[0]+32,x[1],x[2]};
            }
            if constexpr(Scatter) {
                V a=x[1],b=x[2];
                if constexpr(Phase==2) {
                    a=a+scan.template before<64>(column,item);
                    b=b+scan.template before<64>(column+32,item);
                    low=scan.template advance<64>(column,item);
                    upper=scan.template advance<64>(column+32,item);
                }
                a=shuffle(a,level&31);b=shuffle(b,level&31);
                V offset=choose(level<32,a,b)+pop(peers&(bit-1));
                r.when((v!=0)&(level>=minimum),[&]{
                    V base=counts.load((63-level).u64()*shape.load(3)+row);
                    V at=base+offset.u64();
                    sites.store(at,i);values.store(at,v);
                });
            }
            return std::array{x[0]+32,x[1]+low,x[2]+upper};
        });
    if constexpr(!Scatter && Phase!=1) {
        V n=shape.load(3);
        counts.store((63-lane).u64()*n+row,choose(lane>=minimum,end[1],0).u64());
        counts.store((31-lane).u64()*n+row,choose(lane+32>=minimum,end[2],0).u64());
    }
}
} // namespace cca::air
