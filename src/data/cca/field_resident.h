// Rank queries on interval summaries feed independent integer lifts.
#pragma once
#include "field_time.h"

namespace cca::field::program {
inline Quad unpack(U32 p) {
    return {U8(p),U8(p>>8),U8(p>>16),U8(p>>24)};
}
inline U32 pack(const Quad& p) {
    return U32(p[0])|(U32(p[1])<<8)|(U32(p[2])<<16)|(U32(p[3])<<24);
}
inline Quad opponent(Quad q) {
    Quad out{};
    for(unsigned i=0;i<4;++i) for(unsigned j=0;j<4;++j)
        out[i]+=opponent_matrix[4*i+j]*q[j];
    return out;
}
inline Quad delta(Quad now,const Quad& prior) {
    for(int c=0;c<4;++c) now[c]-=prior[c];
    return now;
}
struct Bands {
    Quad low,x,y,xy;
    static Bands analyze(U32 a,U32 b,U32 c,U32 d) {
        const auto tl=unpack(a),tr=unpack(b),bl=unpack(c),br=unpack(d);
        Bands out;
        for(int i=0;i<4;++i) {
            const int left=(tl[i]+bl[i])>>1,right=(tr[i]+br[i])>>1;
            const int l=tl[i]-bl[i],r=tr[i]-br[i];
            out.low[i]=(left+right)>>1;
            out.x[i]=left-right;
            out.y[i]=(l+r)>>1;
            out.xy[i]=l-r;
        }
        return out;
    }
};

struct Sample {
    Quad* values;
    U32 tick;
    U16 mask,channels;
    U32 size() const {return std::popcount(mask);}
    void count() {
        U32 n=0;
        for(U32 i=0;i<size();++i) for(auto c:values[i]) n+=c!=0;
        channels=U16(n);
    }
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
struct Local {
    // The initial low can precede all 64 observed changes in a panel.
    U16 mask[65];
    U32 times[65];
    U32 entries=0,sites=0;
    Quad values[16*64+1];
    void put(U32 time,U32 x,Quad q) {
        if(!(q[0]|q[1]|q[2]|q[3])) return;
        if(!entries || times[entries-1]!=time) {
            mask[entries]=0;
            times[entries++]=time;
        }
        mask[entries-1]|=U16(1u<<x);
        values[sites++]=q;
    }
    void write(Signal& output,U32 slot) const {
        if(!entries) return;
        auto* data=output.pages.array<Quad>(sites);
        std::memcpy(data,values,sites*sizeof(Quad));
        auto* span=output.pages.array<Sample>(entries);
        output.rows[slot]={span,entries};
        output.present+=sites;
        for(U32 j=0;j<entries;++j) {
            span[j]={data,times[j],mask[j],0};
            data+=std::popcount(mask[j]);
        }
    }
};

// Pairwise floor means on four separate unsigned octets.
inline U32 mean4(U32 l,U32 r) {return (l&r)+(((l^r)&0xfefefefeu)>>1);}
struct Cell {
    Timeline a,b,c,d,next;
    U32 used;
    U64 active() const {return a.mask|b.mask|c.mask|d.mask;}
    void start(Arena& a) {
        next={0,mean4(mean4(this->a.initial,c.initial),mean4(b.initial,d.initial)),
                a.array<U32>(std::popcount(active()))};
        used=0;
    }
    void lift(U64 t,U32 x,U32 tick,Local* rows) {
        const auto [a0,a1]=a.pair(t);
        const auto [b0,b1]=b.pair(t);
        const auto [c0,c1]=c.pair(t);
        const auto [d0,d1]=d.pair(t);
        const auto before=Bands::analyze(a0,b0,c0,d0);
        const auto after=Bands::analyze(a1,b1,c1,d1);
        rows[0].put(tick,x,delta(after.x,before.x));
        rows[1].put(tick,x,delta(after.y,before.y));
        rows[2].put(tick,x,delta(after.xy,before.xy));
        if(after.low!=before.low) {
            next.mask|=t;
            next.value[used++]=pack(after.low);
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
            const U32 pairs=(sites|(sites>>1))&0x55555555u;
            Cell cell[16];
            U16 lanes[64]{};
            U64 mask=0;
            for(auto m=pairs;m;m&=m-1) {
                const U32 i=std::countr_zero(m),right=i+(i+1<width),x=i/2;
                auto& q=cell[x];
                q.a=src->read(i,j,seed);q.b=src->read(right,j,seed);
                q.c=src->read(i,below,seed);q.d=src->read(right,below,seed);
                q.start(tmp);
                for(U64 p=q.active();p;p&=p-1) lanes[std::countr_zero(p)]|=U16(1u<<x);
                mask|=q.active();
            }
            Local rows[3];
            // The set bits are independent evaluations of the same
            // difference, packed in local rank. No earlier evaluation
            // is needed to obtain a pixel or its prior value.
            for(U64 bits=mask;bits;bits&=bits-1) {
                const auto i=std::countr_zero(bits);
                auto tick=interval.events[i].tick;
                output.tally.lifted+=std::popcount(lanes[i]);
                for(U32 m=lanes[i];m;m&=m-1) {
                    auto x=std::countr_zero(m);
                    cell[x].lift(bits&-bits,x,tick,rows);
                }
            }
            for(auto m=pairs;m;m&=m-1) {
                auto x=std::countr_zero(m)/2;
                auto& q=cell[x].next;
                if(q.mask || q.initial!=seed) dst->set(tmp,x,y,q);
            }
            for(U32 b=0;b<3;++b) rows[b].write(output,row_number(k,y,b));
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
        Local terminal;
        if(initial) {
            U32 first=low.initial;
            if(!interval.events.front().tick && (low.mask&1)) first=low.value[0];
            terminal.put(0,0,delta(unpack(first),unpack(0xff808080u)));
        }
        for(auto m=low.mask;m;m&=m-1) {
            const auto tick=interval.events[std::countr_zero(m)].tick;
            if(!tick) continue;
            const auto [before,after]=low.pair(m&-m);
            terminal.put(tick,0,delta(unpack(after),unpack(before)));
        }
        terminal.write(output,root_slot);
    }
    tmp.restore(mark);
}
} // namespace cca::field::program
