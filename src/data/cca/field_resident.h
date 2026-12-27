// Rank queries on interval summaries feed independent integer lifts.
#pragma once
#include "field_time.h"

namespace cca::field::program {
inline Quad unpack(U32 p) {
    return {U8(p),U8(p>>8),U8(p>>16),U8(p>>24)};
}
inline Quad opponent(Quad q) {
    Quad out{};
    int v[]={q[0],q[1],q[2],q[3]};
    for(unsigned i=0;i<4;++i) out[i]=int16_t(opponent_product(v,i));
    return out;
}
inline Quad delta(Quad now,const Quad& prior) {
    for(int c=0;c<4;++c) now[c]-=prior[c];
    return now;
}
inline U64 endpoint(const Timeline& line,U64 time) {
    auto [before,after]=line.pair(time);
    return (U64(after)<<32)|before;
}
inline U64 mean8(U64 x,U64 y) {return (x&y)+(((x^y)&0xfefefefefefefefeULL)>>1);}
struct LiftInput {
    LiftInput* next;
    std::span<LiftRun> runs;
};
using Sample=Point;
struct Signal {
    Arena pages,inputs;
    LiftInput* groups;
    std::span<Sample> rows[root_slot+1];
    std::span<Low> lows;
    Size runs;
    Metrics tally;
};

// Pairwise floor means on four separate unsigned octets.
inline U32 mean4(U32 l,U32 r) {return (l&r)+(((l^r)&0xfefefefeu)>>1);}
struct Cell {
    Timeline a,b,c,d,next;
    U32 used,span;
    U64 active() const {return a.mask|b.mask|c.mask|d.mask;}
    void start(Arena& a) {
        next={0,mean4(mean4(this->a.initial,c.initial),mean4(b.initial,d.initial)),
                a.array<U32>(std::popcount(active()))};
        used=0;
    }
    void stage(U64 t,LiftSite& site) {
        auto tl=endpoint(a,t),tr=endpoint(b,t),bl=endpoint(c,t),br=endpoint(d,t);
        site={{tl,tr,bl,br}};
        // The low band is consumed immediately by the enclosing square.
        // It has no data dependency on the spatial detail commands.
        auto low=mean8(mean8(tl,bl),mean8(tr,br));
        if(U32(low)!=U32(low>>32)) {
            next.mask|=t;
            next.value[used++]=U32(low>>32);
        }
    }
};

inline void lift_changed_sites(Worker& w,Signal& output,const Geometry& g,Owner owner,
                               Panel& interval,Interval prefix,U32 seed,bool initial) {
    auto mark=w.temporary.mark();
    output.pages.enter(w.output);
    output.inputs.enter(w.output);
    output.tally.painted=interval.painted;
    output.tally.restored=interval.restored;
    auto& slab=w.team->pages();
    auto& tmp=w.temporary;
    Plane field,next;
    interval.expand(tmp,field,prefix,seed);
    auto* src=&field;
    auto* dst=&next;
    for(U32 k=0;k<owner.levels();++k) {
        dst->reset();
        const auto extent=g.axis[owner.depth-k];
        const auto width=std::min(side>>k,extent.x-(owner.left()>>k));
        const auto height=std::min(side>>k,extent.y-(owner.top()>>k));
        for(U32 j=0;j<height;j+=2) {
            const U32 below=j+(j+1<height),y=j/2;
            const auto sites=src->active[j]|src->active[below];
            if(!sites) continue;
            // A boundary at k can distinguish neighbouring pairs at
            // k-1, k or k+1. Between these cuts all four operands agree.
            const U32 edges=src->edges(j)|src->edges(below);
            const U32 cuts=(edges|(edges<<1)|(edges>>1))&0x55555555u;
            const U32 pairs=(sites|(sites>>1))&cuts;
            dst->reserve(tmp,y,pairs);
            Cell cell[16];
            U16 lanes[64]{};
            U64 mask=0;
            U32 candidates=0,representatives=0;
            for(auto m=pairs;m;m&=m-1) {
                const U32 i=std::countr_zero(m),right=i+(i+1<width),x=i/2;
                auto& q=cell[x];
                const U32 next=cuts&-((m&-m)<<1);
                const auto end=std::countr_zero(next)/2;
                q.span=(1u<<end)-(1u<<x);
                q.a=src->read(i,j,seed);q.b=src->read(right,j,seed);
                q.c=src->read(i,below,seed);q.d=src->read(right,below,seed);
                q.start(tmp);
                for(U64 p=q.active();p;p&=p-1) lanes[std::countr_zero(p)]|=U16(1u<<x);
                mask|=q.active();
                const auto ticks=std::popcount(q.active());
                candidates+=ticks*std::popcount(q.span);
                representatives+=ticks;
            }
            output.tally.lifted+=candidates;
            output.tally.representatives+=representatives;
            // Only active time rows own output. Inside each row the
            // tensor engines choose occupied runs by warp-local rank.
            if(mask) {
                const U32 ticks=std::popcount(mask);
                auto* data=output.inputs.array<LiftSite>(representatives);
                auto* desc=output.inputs.array<LiftRun>(ticks);
                output.runs+=ticks;
                output.groups=output.inputs.make<LiftInput>(output.groups,std::span{desc,ticks});
                auto* mem=output.pages.get(3*(ticks*sizeof(Sample)+representatives*sizeof(Quad)),alignof(Sample));
                auto* labels=::new(mem) Sample[3*ticks];
                auto* values=::new(labels+3*ticks) Quad[3*representatives];
                for(U32 b=0;b<3;++b)
                    output.rows[row_number(k,y,b)]={labels+b*ticks,ticks};
                U32 j=0,index=0;
                for(U64 bits=mask;bits;bits&=bits-1,++j) {
                    const auto i=std::countr_zero(bits);
                    const auto first=index;
                    U32 columns=0;
                    for(U32 m=lanes[i];m;m&=m-1) {
                        auto& c=cell[std::countr_zero(m)];
                        columns|=c.span;
                        c.stage(bits&-bits,data[index++]);
                    }
                    auto target=byte_offset(slab,labels+j);
                    auto skip=(byte_offset(slab,values+3*first)-target)/sizeof(Quad);
                    desc[j]={byte_offset(slab,data+first),first,lanes[i],U16(columns),target,
                             interval.events[i].tick,U16(ticks),U16(skip)};
                }
            }
            for(auto m=pairs;m;m&=m-1) {
                auto x=std::countr_zero(m)/2;
                auto& q=cell[x].next;
                if(q.mask || q.initial!=seed) dst->put(y,cell[x].span,q);
            }
        }
        std::swap(src,dst);
    }
    const auto low=src->read(0,0,seed);
    if(owner.depth>steps) {
        auto* out=output.pages.array<Low>(std::popcount(low.mask));
        const U32 pos=(owner.y%side)*side+owner.x%side;
        U32 n=0;
        for(auto m=low.mask;m;m&=m-1) {
            out[n]={interval.events[std::countr_zero(m)].tick,pos,low.value[n]};
            ++n;
        }
        output.lows={out,n};
    } else {
        const U32 selected=std::popcount(low.mask)+initial;
        auto* tail=output.pages.array<Sample>(selected);
        auto* values=output.pages.array<Quad>(selected);
        U32 size=0;
        auto terminal=[&](U32 t,Quad v) {
            if(!std::bit_cast<U64>(v)) return;
            U16 live=0;
            for(auto c:v) live+=c!=0;
            values[size]=v;
            tail[size]={t,1,live,(byte_offset(slab,values+size)<<16)|1};
            ++size;
        };
        if(initial) {
            U32 first=low.initial;
            if(!interval.events.front().tick && (low.mask&1)) first=low.value[0];
            terminal(0,opponent(delta(unpack(first),unpack(0xff808080u))));
        }
        for(auto m=low.mask;m;m&=m-1) {
            const auto tick=interval.events[std::countr_zero(m)].tick;
            if(!tick) continue;
            const auto [before,after]=low.pair(m&-m);
            terminal(tick,opponent(delta(unpack(after),unpack(before))));
        }
        output.rows[root_slot]={tail,size};
    }
    tmp.restore(mark);
}
} // namespace cca::field::program
