#pragma once
#include "rows.h"
#include "tile_bits.h"

namespace cca::air {
// The word ending at b owns exactly those terminations in (b-64,b].
// At most 64 can occur. The contraction gives each word the rank of
// its first owner independently of how the bytes were partitioned.
template<int Phase> void directory(Region& r) {
    Rank32<Phase> a(r,0);
    V s=a.slab,m=s.addr(a.row),src=(m.load(0)>>3)-1,step=m.load(4);
    V first=((r.gid()>>5).u64()-a.origin)*32;
    V j=first+a.lane.u64(),hi=64*(j+1);
    auto end=[&](V p){return s.load(src+(p+1)*step);};
    auto rank=[&](V bound) {
        return r.loop(std::array{r.u64(0),m.load(2)},[&](auto b){return b[0]<b[1];},
            [&](auto b){
                V k=(b[0]+b[1])>>1,left=end(k)<=bound;
                return std::array{choose(left,k+1,b[0]),choose(left,b[1],k)};
            })[0];
    };
    V base;
    if constexpr(!Phase) base=rank(hi-64);
    else {
        V anchor=rank(first*64);
        if constexpr(Phase==1) {
            V through=(rank(hi)-anchor).u32();
            V count=through-choose(a.lane!=0,shuffle(through,(a.lane-1)&31),0);
            a.sum(count);
            return;
        } else {
            V through=a.sum(r.u32(0));
            base=anchor+choose(a.lane!=0,shuffle(through,(a.lane-1)&31),0).u64();
        }
    }
    r.when(j<m.load(3),[&]{
        auto x=r.loop(std::array{base,r.u64(0)},[&](auto b) {
            return (b[0]<m.load(2))&(end(min(m.load(2)-1,b[0]))<=hi);
        },[&](auto b){
            return std::array{b[0]+1,b[1]|(r.u64(1)<<((end(b[0])-1)&63))};
        });
        V p=(m.load(1)>>3)+2*j;
        s.store(p,base);s.store(p+1,x[1]);
    });
}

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
    V n=get(6),key=get(7),heads=key!=0,lane=r.lane(),flag=1<<lane;
    V j=word*32+lane.u64(),valid=j<n,u=slab.as(TY_GI32);
    auto segment=[&] {
        V index=src+(j>>6)*2;
        V k=slab.load(index)+pop(slab.load(index+1)&below(j&63));
        V cell=parts+k*3,address=slab.load(cell)+2*j;
        return std::array{address,cell};
    };
    V mask,keep;
    if constexpr(Place || Phase==2) {
        mask=u.load(bits);keep=(mask&flag)!=0;
    } else {
        keep=r.where(valid,r.u32(0),[&]{
            return r.either(heads,[&]{
                auto at=[&](V k) {
                    return r.either(key==unsigned(tiles::HeadKey::Tick),[&]{
                        return std::array{slab.load(src+3*k).u32().u64()};
                    },[&]{
                        V tick=key==unsigned(tiles::HeadKey::LowTick);
                        V i=r.where(tick,k,[&]{return slab.load(parts+k);});
                        V p=(get(0)>>2)+3*i;
                        return std::array{(u.load(p).u64()<<32)|choose(tick,0,u.load(p+1).u64()>>5)};
                    })[0];
                };
                return std::array{((j==0)|(at(j)!=at(choose(j==0,j,j-1)))).u32()};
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
            V receipt=slab.load(record+1),tick=receipt.u32();
            V key=r.where(tick!=0,r.u32(0),[&]{return u.load(positions+tick.u64())+1;});
            V target=dst+3*index;
            slab.store(target,key.u64()|(receipt&0xffffffff00000000ULL));
            slab.store(target+1,slab.load(part+1));
            slab.store(target+2,slab.load(record));
        });
    });
}

// An assignment at t consumes its own rank, plus one further rank
// precisely when its disposal is observable between t and the next draw.
template<int Phase> void carries(Region& r) {
    Rank32<Phase> a(r,0);
    V s=a.slab,m=s.addr(a.row),group=(r.gid()>>5).u64()-a.origin;
    V j=32*group+a.lane.u64(),key=m.load(3),count=key.u32().u64();
    V src=(m.load(0)>>3)+4*j,valid=j<count;
    V gap=r.where(valid,r.u32(0),[&]{
        V next=r.where(j+1<count,(key>>32).u32(),[&]{return s.load(src+4).u32();});
        return tiles::insert_carry((s.load(src+3)>>32).u32(),s.load(src).u32(),next).u32();
    });
    V prefix=a.sum(gap);
    if constexpr(Phase==1) return;
    V at=(m.load(2)>>3)+group,dst=m.load(1),only=count<=32;
    r.when((a.lane==31)&((dst==0)|only),[&]{s.store(at,prefix.u64());});
    r.when(valid&(dst!=0),[&]{
        V base=r.where(only==0,r.u64(0),[&]{return s.load(at);});
        V out=(dst>>3)+4*(base+j+(prefix-gap).u64());
        for(unsigned k=0;k<4;++k) s.store(out+k,s.load(src+k));
        r.when(gap!=0,[&]{
            s.store(out+4,s.load(src).u32().u64()+1);
            for(unsigned k=5;k<8;++k) s.store(out+k,r.u64(0));
        });
    });
}

// One warp per promoted clock. The row keys are a set, so the order
// used to obtain the low coefficients cannot affect the index.
template<int Phase> void claim_rows(Region& r) {
    Rank32<Phase> a(r,0);
    V s=a.slab,u=s.as(TY_GI32),m=s.addr(a.row),lane=a.lane;
    V j=(r.gid()>>5).u64()-a.origin,points=m.load(0),first=m.load(1)>>3;
    V t=(m.load(2)>>3)+j,lo=s.load(t),hi=s.load(t+1);
    V k=lo+lane.u64(),valid=k<hi,w=choose(valid,k,lo);
    V at=s.load(first+w),cell=(points>>2)+3*at;
    V y=u.load(cell+1)>>5,bit=1<<y;
    V mask=unite(choose(valid,bit,0)),rank;
    if constexpr(!Phase) rank=pop(mask&(bit-1));
    else {
        V sum=a.sum((mask>>lane)&1);
        if constexpr(Phase==1) return;
        rank=shuffle(sum,y)-1;
    }
    r.when(valid,[&]{
        V map=(m.load(6)>>3)+3*k,target=m.load(5)+4*(at+2*k);
        s.store(map,points+at*sizeof(tiles::LowPoint));
        s.store(map+1,target);
        s.store(map+2,s.load(first+k+1)-at);
        s.store((m.load(4)>>3)+lo+rank.u64(),target);
    });
    r.when(lane==0,[&]{
        V dst=(m.load(3)>>3)+4*j;
        s.store(dst,u.load(cell).u64()|(mask.u64()<<32));
        s.store(dst+1,r.u64(0));
        s.store(dst+2,m.load(4)+8*lo);
        s.store(dst+3,(s.load(first+hi)-at)*sizeof(tiles::LowPoint));
    });
}
} // namespace cca::air
