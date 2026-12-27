#pragma once
#include "builder.h"
#include "tile_bits.h"

namespace cca::air {
// Clock and contrast both operate on disjoint 32-element segments.
// In each operation the second half inherits the first inclusive total.
template<int Phase> struct Clock {
    Region& r;
    V row,slab,lane,pitch,surface,column;
    Clock(Region& r):r(r) {
        if constexpr(Phase==0) r.init({TY_GI64,TY_GI64,TY_GI64},2);
        else r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI32,TY_GF16},Phase==1?4:2);
        slab=r.arg(2);lane=r.lane();
        constexpr auto stride=sizeof(tiles::ClockRow)/8;
        V i=r.gid()>>5;
        if constexpr(Phase==0) {
            row=packed_row(r,i,stride);
            column=r.u64(0);
        } else {
            V j=span_rank(r,i)*2;
            row=r.arg(1).load(j)+i.u64()*stride;
            column=r.arg(1).load(j+1)+read(17);
            pitch=r.arg(3).load(0).u64();surface=r.arg(4);
        }
    }
    V read(unsigned k){return slab.load(row+k);}
    void write(unsigned k,V x){slab.store(row+k,x);}
    V inclusive(V x,V base,V valid) {
        if constexpr(Phase==0) return exclusive(x)+x;
        else {
            V k=base+(lane>>4).u64()+(lane&15).u64()*pitch;
            if constexpr(Phase==1) {
                r.when(valid,[&]{surface.store(k,x.u16().convert(TY_F16));});
                return x;
            }
            V prefix=r.where(valid,r.u32(0),[&]{return surface.load(k).convert(TY_I16).u32();});
            return prefix+choose(lane>=16,shuffle(prefix,r.u32(15)),0);
        }
    }
    V last(V m,V value,V prior) {
        auto b=m;
        for(unsigned i=1;i<32;i*=2) b=b|(b>>i);
        return choose(m!=0,shuffle(value,(pop(b)-1)&31),prior);
    }
    V sum(V x){return intrinsic("air.simd_sum.u.i32",TY_I32,x);}
};

// Zero, one and 64 encode absence, a temporal operand and an already
// projected digit row. Both ordinal components fit a 16-column sum.
template<int Phase> void fold_clock(Region& r) {
    Clock<Phase> c(r);
    V slab=c.slab,src=c.read(0)>>3,n=c.read(1),bound=c.read(2);
    V filter=c.read(3)>>3,points=(c.read(4)>>3)+2*c.read(5);
    V z=r.u64(0),none=r.u32(tiles::no_clock),lane=c.lane,bit=1<<lane;
    auto totals=r.loop(std::array{z,z,c.column,none,z,z,z,z,z,z,z},[&](auto x){
        return x[0]<n;
    },[&](auto x){
        V span=src+2*x[0],count=slab.load(span+1),at=x[1]+lane.u64();
        V here=(slab.load(span)>>3)+2*at,valid=at<count;
        auto item=r.where(valid,std::array{z,z},[&]{
            return std::array{slab.load(here),slab.load(here+1)};
        });
        V label=item[0],tick=label.u32(),starts=(label>>32).u32()&65535;
        V address=item[1],mask=address.u32()&65535;
        V present=mask!=0,temporal=present&(starts!=0);
        V value=choose(present,choose(temporal,r.u32(1),64),0);
        V prefix=c.inclusive(value,x[2],valid);
        if constexpr(Phase!=1) {
            V live=unite(choose(temporal,bit,0));
            V prev=c.last(live&(bit-1),tick,x[3]);
            V prior=prefix-value;
            V before=x[4]+(prior&63).u64(),tail=x[5]+(prior>>6).u64();
            // A pivot belongs to this point iff the preceding live point
            // lies outside its half-open support. This includes the root.
            auto path=r.loop(std::array{choose(temporal,tick,none),r.u32(0)},
                [&](auto p){return p[0]!=none;},[&](auto p){
                    V k=filter+4*p[0].u64();
                    V fresh=(prev==none)|(prev<slab.load(k+1).u32());
                    return std::array{choose(fresh,slab.load(k+2).u32(),none),p[1]+fresh.u32()};
                });
            r.when(present,[&]{
                V j=points+2*choose(temporal,before,bound-tail-1);
                slab.store(j,(label&0xffffffffffffull)|(path[1].u64()<<48));
                slab.store(j+1,address);
            });
            V taps=r.where(temporal,r.u32(0),[&]{
                return (slab.load(filter+4*tick.u64()+2)>>32).u32();
            });
            V final=shuffle(prefix,min(r.u32(31),(count-x[1]-1).u32()));
            V channels=choose(present,(label>>48).u32(),0);
            x[3]=c.last(live,tick,x[3]);
            x[4]=x[4]+(final&63).u64();
            x[5]=x[5]+(final>>6).u64();
            x[6]=x[6]+c.sum(path[1]).u64();
            x[7]=x[7]+c.sum(channels).u64();
            x[8]=x[8]+c.sum(taps*channels).u64();
            x[9]=x[9]+c.sum(choose(temporal,pop(mask)*4*(1+taps),0)).u64();
            x[10]=x[10]+c.sum(choose(temporal,pop(starts),0)).u64();
        }
        V end=x[1]+32>=count;
        x[2]=x[2]+choose(x[1]+16<count,r.u64(2),1);
        x[0]=x[0]+end.u64();x[1]=choose(end,0,x[1]+32);
        return x;
    });
    if constexpr(Phase!=1) r.when(lane==0,[&]{
        for(unsigned k=0;k<7;++k) c.write(6+k,totals[4+k]);
    });
}

// The first point of the support owns its entire coefficient. Its
// end is the first point beyond that support. Their masks combine by
// OR. A warp reserves only bytes reached by these masks.
template<int Phase> void contrast(Region& r) {
    Clock<Phase> c(r);
    V slab=c.slab,lane=c.lane,z=r.u64(0),nil=r.u32(0);
    V bound=c.read(2),filter=c.read(3)>>3,first=c.read(5),points=(c.read(4)>>3)+2*first;
    V n=c.read(6),direct=c.read(7),measures=c.read(13)>>3,results=c.read(14)>>3;
    auto out=r.loop(std::array{z,z,z,z},[&](auto x){return x[0]<n;},[&](auto x){
        V i=x[0]+lane.u64(),valid=i<n;
        V head=r.where(valid,z,[&]{return slab.load(points+2*i);});
        V fresh=(head>>48).u32();
        V prefix=c.inclusive(fresh,c.column+(x[0]>>4),valid);
        if constexpr(Phase!=1) {
            V j=x[1]+(prefix-fresh).u64();
            auto next=r.loop(std::array{nil,head.u32(),x[2],x[3]},
                [&](auto y){return unite((y[0]<fresh).u32())!=0;},[&](auto y){
                    auto info=r.where(y[0]<fresh,std::array{nil,nil,nil},[&]{
                        V t=y[1],f=filter+4*t.u64(),limit=(slab.load(f+1)>>32).u32();
                        auto support=r.loop(std::array{i,nil},[&](auto b){
                            V tick=slab.load(points+2*min(b[0],n-1)).u32();
                            return (b[0]<n)&(tick<limit);
                        },[&](auto b){
                            V mask=slab.load(points+2*b[0]+1).u32()&65535;
                            return std::array{b[0]+1,b[1]|mask};
                        });
                        V count=support[0]-i,mask=support[1],slot=j+y[0].u64();
                        V m=measures+4*slot,a=results+2*slot;
                        slab.store(m,(first+i)|(count<<32));
                        slab.store(m+1,slab.load(f));
                        slab.store(m+2,((c.row+15)<<19)|mask.u64());
                        slab.store(m+3,a<<3);
                        slab.store(a+1,t.u64());
                        V size=sizeof(tiles::RankHeader)+slab.load(f+3).u32()*pop(mask);
                        return std::array{size,count.u32(),slab.load(f+2).u32()};
                    });
                    V rank=exclusive(info[0]),sum=shuffle(rank+info[0],r.u32(31));
                    r.when(y[0]<fresh,[&]{
                        slab.store(results+2*(j+y[0].u64()),y[2]+rank.u64());
                    });
                    return std::array{y[0]+1,info[2],y[2]+sum.u64(),y[3]+c.sum(info[1]).u64()};
                });
            V total=shuffle(prefix,min(r.u32(31),(n-x[0]-1).u32()));
            x[1]=x[1]+total.u64();x[2]=next[2];x[3]=next[3];
        }
        x[0]=x[0]+32;return x;
    });
    if constexpr(Phase!=1) {
        r.loop(std::array{lane.u64()},[&](auto x){return x[0]<direct;},[&](auto x){
            V i=points+2*(bound-1-x[0]),a=results+2*(out[1]+x[0]);
            slab.store(a,slab.load(i+1)>>16);
            slab.store(a+1,slab.load(i).u32().u64());
            return std::array{x[0]+32};
        });
        r.when(lane==0,[&]{c.write(15,out[2]);c.write(16,out[3]*64);});
    }
}
} // namespace cca::air
