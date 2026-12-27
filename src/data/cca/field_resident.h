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
inline U64 mean8(U64 x,U64 y) {
#if defined(__aarch64__)
    return vget_lane_u64(vreinterpret_u64_u8(vhadd_u8(vcreate_u8(x),vcreate_u8(y))),0);
#else
    return (x&y)+(((x^y)&0xfefefefefefefefeULL)>>1);
#endif
}
// A row has one support. Its output is either final digits or an
// operand of the temporal contraction. Only the latter owns quad space.
struct LiftInput {
    struct Row {
        U64 offset;
        U32 tick;
        U16 starts,columns;
        Size digit_bytes() const {return 3*(sizeof(Sites)+12*std::popcount(columns));}
    };
    LiftInput* next;
    std::span<Row> runs;
    Point* labels;
    Quad* values;
};
using Sample=Point;
struct Signal {
    Arena pages,inputs;
    LiftInput* groups;
    std::span<Sample> rows[root_slot+1];
    std::span<Low> lows;
    Size runs,digits;
    Metrics tally;
};

// The four endpoint queries share the same instant. The destination
// slice of each cell follows from the rank of its occupied ticks.
struct Cell {
    Plane::Pair top,bottom;
    Timeline next;
    U64 mask;
    U32 used,span;
    void start(Plane::Pair u,Plane::Pair v) {
        top=u;bottom=v;
        mask=u.l->mask|u.r->mask|v.l->mask|v.r->mask;
    }
    void bind(U32* storage) {
        next={0,storage};used=0;
        if(!mask) storage[0]=U32(mean8(mean8(top.l->initial(),bottom.l->initial()),
                                       mean8(top.r->initial(),bottom.r->initial())));
    }
    bool stage(U64 t,LiftSite& site) {
        auto tl=endpoint(*top.l,t),tr=endpoint(*top.r,t);
        auto bl=endpoint(*bottom.l,t),br=endpoint(*bottom.r,t);
        // At both endpoints H sends a constant square entirely into
        // its low band. The inherited change survives this omission.
        const bool detail=((tl^tr)|(bl^br)|(tl^bl))!=0;
        const auto low=detail?mean8(mean8(tl,bl),mean8(tr,br)):tl;
        if(!(mask&(t-1))) next.data[0]=U32(low);
        if(U32(low)!=U32(low>>32)) next.put(t,U32(low>>32),used);
        if(detail) site={{tl,tr,bl,br}};
        return detail;
    }
};

inline void lift_changed_sites(Worker& w,Signal& output,const Geometry& g,Owner owner,
                               Panel& interval,Interval prefix,U32 seed,bool initial,bool direct) {
    auto mark=w.temporary.mark();
    output.pages.enter(w.output);
    output.inputs.enter(w.output);
    output.tally.painted=interval.painted;
    output.tally.restored=interval.restored;
    auto& slab=w.team->pages();
    auto& tmp=w.temporary;
    const Timeline empty{0,&seed};
    Plane field,next;
    interval.expand(tmp,field,prefix,seed);
    interval.release_inputs(w);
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
            if(!pairs) continue;
            Cell cell[16];
            U16 lanes[64]{};
            U64 mask=0;
            U32 candidates=0,representatives=0;
            for(auto m=pairs;m;m&=m-1) {
                const U32 i=std::countr_zero(m),x=i/2;
                auto& q=cell[x];
                const U32 next=cuts&-((m&-m)<<1);
                const auto end=std::countr_zero(next)/2;
                q.span=(1u<<end)-(1u<<x);
                q.start(src->pair(i,j,width,&empty),src->pair(i,below,width,&empty));
                for(U64 p=q.mask;p;p&=p-1) lanes[std::countr_zero(p)]|=U16(1u<<x);
                mask|=q.mask;
                const auto ticks=std::popcount(q.mask);
                candidates+=ticks*std::popcount(q.span);
                representatives+=ticks;
            }
            auto* low=dst->reserve(tmp,y,pairs,representatives);
            for(auto m=pairs;m;m&=m-1) {
                auto& q=cell[std::countr_zero(m)/2];
                q.bind(low);low+=1+std::popcount(q.mask);
            }
            output.tally.lifted+=candidates;
            // Only active time rows own output. Inside each row the
            // tensor engines choose occupied runs by warp-local rank.
            if(mask) {
                const U32 ticks=std::popcount(mask);
                const Size bytes=sizeof(LiftInput)+ticks*sizeof(LiftInput::Row)+representatives*sizeof(LiftSite);
                auto mark=output.inputs.mark();
                auto* input=::new(output.inputs.get(bytes,alignof(LiftInput))) LiftInput;
                auto* desc=::new(input+1) LiftInput::Row[ticks];
                auto* data=::new(desc+ticks) LiftSite[representatives];
                U32 j=0,index=0,signals=0;
                for(U64 bits=mask;bits;bits&=bits-1) {
                    const auto i=std::countr_zero(bits);
                    const auto first=index;
                    U32 columns=0,starts=0;
                    for(U32 m=lanes[i];m;m&=m-1) {
                        auto& c=cell[std::countr_zero(m)];
                        if(!c.stage(bits&-bits,data[index])) continue;
                        ++index;
                        columns|=c.span;
                        starts|=m&-m;
                    }
                    if(!starts) continue;
                    auto tick=interval.events[i].tick;
                    auto& r=desc[j++];
                    r={byte_offset(slab,data+first),tick,U16(starts),U16(columns)};
                    if(direct && g.isolated(tick)) output.digits+=r.digit_bytes();
                    else signals+=index-first;
                }
                if(j) {
                    // Trim the unused suffix while this group still owns
                    // the page cursor. No occupied endpoint moves.
                    auto end=output.inputs.mark();
                    end.pos-=(representatives-index)*sizeof(LiftSite);
                    output.inputs.restore(end);
                    auto* mem=output.pages.get(3*(j*sizeof(Sample)+signals*sizeof(Quad)),alignof(Sample));
                    auto* labels=::new(mem) Sample[3*j];
                    auto* values=signals?::new(labels+3*j) Quad[3*signals]:nullptr;
                    output.tally.representatives+=index;
                    output.runs+=j;
                    *input={output.groups,{desc,j},labels,values};
                    output.groups=input;
                    for(U32 b=0;b<3;++b)
                        output.rows[row_number(k,y,b)]={labels+b*j,j};
                } else output.inputs.restore(mark);
            }
            for(auto m=pairs;m;m&=m-1) {
                auto x=std::countr_zero(m)/2;
                auto& q=cell[x].next;
                if(q.mask || q.initial()!=seed) dst->put(y,cell[x].span,q);
            }
        }
        std::swap(src,dst);
    }
    const auto& low=*src->pair(0,0,1,&empty).l;
    if(owner.depth>steps) {
        auto* out=output.pages.array<Low>(std::popcount(low.mask));
        const U32 pos=(owner.y%side)*side+owner.x%side;
        U32 n=0;
        for(auto m=low.mask;m;m&=m-1) {
            out[n]={interval.events[std::countr_zero(m)].tick,pos,low.data[n+1]};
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
            U32 first=low.initial();
            if(!interval.events.front().tick && (low.mask&1)) first=low.data[1];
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
