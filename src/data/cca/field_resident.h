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
// Two endpoints by four channels in one SIMD register. Signed halving
// reproduces the integer lift, including floor rounding of odd differences.
using PixelPair=U8 __attribute__((vector_size(8)));
using Channels=int16_t __attribute__((vector_size(16)));
inline Channels endpoints(const Timeline& line,U64 time) {
    const auto [before,after]=line.pair(time);
    auto x=std::bit_cast<PixelPair>(std::array<U32,2>{before,after});
    return __builtin_convertvector(x,Channels);
}
inline Quad change(Channels v) {
    auto prior=__builtin_shufflevector(v,v,0,1,2,3);
    auto current=__builtin_shufflevector(v,v,4,5,6,7);
    return std::bit_cast<Quad>(current-prior);
}
struct Sample {
    Quad* values;
    U32 tick;
    U16 mask,channels;
    U32 size() const {return std::popcount(mask);}
};
struct Signal {
    Arena pages;
    std::span<Sample> rows[root_slot+1];
    std::span<Low> lows;
    Size present;
    Metrics tally;
    template<class F> void each(F visit) {
        for(auto row:rows) for(auto& sample:row) visit(sample);
    }
};
// The candidate count comes from the occupied input mask. Only occupied
// output values and their row headers touch storage. The published prefix
// of each row is already the strided input of the basis change.
struct Samples {
    Sample* rows;
    Quad* values;
    U32 entries=0,sites=0;
    void put(U32 time,U32 span,Quad q) {
        if(!std::bit_cast<U64>(q)) return;
        if(!entries || rows[entries-1].tick!=time)
            rows[entries++]={values+sites,time,0,0};
        auto& dst=rows[entries-1];
        dst.mask|=U16(span);
        // Count while the change is in registers. Its zero pattern in
        // the opponent basis is independent of the chosen device.
        U32 live=0;
        for(auto v:opponent(q)) live+=v!=0;
        const auto n=std::popcount(span);
        dst.channels+=live*n;
        std::fill_n(values+sites,n,q);
        sites+=n;
    }
    void publish(Signal& output,U32 slot) const {
        output.rows[slot]={rows,entries};
        output.present+=sites;
    }
    template<Size N> static void bind(Arena& pages,Samples (&out)[N],U32 ticks,U32 candidates) {
        if(!candidates) {
            for(auto& v:out) v={};
            return;
        }
        const auto quad_bytes=Size(candidates)*N*sizeof(Quad);
        auto* mem=pages.get(quad_bytes+N*ticks*sizeof(Sample),alignof(Sample));
        auto* values=::new(mem) Quad[N*candidates];
        auto* rows=::new(values+N*candidates) Sample[N*ticks];
        for(Size i=0;i<N;++i) out[i]={rows+ticks*i,values+candidates*i};
    }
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
    void lift(U64 t,U32 tick,Samples* rows) {
        const auto tl=endpoints(a,t),tr=endpoints(b,t),bl=endpoints(c,t),br=endpoints(d,t);
        const auto left=(tl+bl)>>1,right=(tr+br)>>1;
        const auto u=tl-bl,v=tr-br;
        rows[0].put(tick,span,change(left-right));
        rows[1].put(tick,span,change((u+v)>>1));
        rows[2].put(tick,span,change(u-v));
        const auto mean=__builtin_convertvector((left+right)>>1,PixelPair);
        const auto low=std::bit_cast<std::array<U32,2>>(mean);
        if(low[0]!=low[1]) {
            next.mask|=t;
            next.value[used++]=low[1];
        }
    }
};

inline void lift_changed_sites(Worker& w,Signal& output,const Geometry& g,Owner owner,
                               Panel& interval,Interval prefix,U32 seed,bool initial) {
    auto mark=w.temporary.mark();
    output.pages.enter(w.output);
    output.tally.painted=interval.painted;
    output.tally.restored=interval.restored;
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
            U32 candidates=0;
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
                output.tally.representatives+=ticks;
            }
            Samples rows[3];
            Samples::bind(output.pages,rows,std::popcount(mask),candidates);
            output.tally.lifted+=candidates;
            // The set bits are independent evaluations of the same
            // difference, packed in local rank. No earlier evaluation
            // is needed to obtain a pixel or its prior value.
            for(U64 bits=mask;bits;bits&=bits-1) {
                const auto i=std::countr_zero(bits);
                auto tick=interval.events[i].tick;
                for(U32 m=lanes[i];m;m&=m-1) {
                    auto x=std::countr_zero(m);
                    cell[x].lift(bits&-bits,tick,rows);
                }
            }
            for(auto m=pairs;m;m&=m-1) {
                auto x=std::countr_zero(m)/2;
                auto& q=cell[x].next;
                if(q.mask || q.initial!=seed) dst->put(y,cell[x].span,q);
            }
            for(U32 b=0;b<3;++b) rows[b].publish(output,row_number(k,y,b));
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
        Samples tail[1];
        const U32 selected=std::popcount(low.mask)+initial;
        Samples::bind(output.pages,tail,selected,selected);
        auto& terminal=tail[0];
        if(initial) {
            U32 first=low.initial;
            if(!interval.events.front().tick && (low.mask&1)) first=low.value[0];
            terminal.put(0,1,delta(unpack(first),unpack(0xff808080u)));
        }
        for(auto m=low.mask;m;m&=m-1) {
            const auto tick=interval.events[std::countr_zero(m)].tick;
            if(!tick) continue;
            const auto [before,after]=low.pair(m&-m);
            terminal.put(tick,1,delta(unpack(after),unpack(before)));
        }
        terminal.publish(output,root_slot);
    }
    tmp.restore(mark);
}
} // namespace cca::field::program
