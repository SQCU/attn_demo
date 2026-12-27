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
    using Row=SiteRun;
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

// One row has a fixed input set and one instant. Rank on a time
// mask reads the pair of display values. Rank on the detail ballot
// stores one pair of endpoints for each nonconstant square.
inline void support_row(const Pages& slab,mesh_tile view,mesh_tile) {
    auto a=*row<tiles::Support>(slab,view,0);
    auto* cell=reinterpret_cast<const Corners*>(slab.data()+a.cells);
    auto& desc=*reinterpret_cast<SiteRun*>(slab.data()+a.output);
    auto* out=reinterpret_cast<LiftSite*>(slab.data()+desc.offset);
    const auto t=a.instant;
    U32 starts=0,columns=0;
    for(auto m=a.active;m;m&=m-1) {
        const auto bit=m&-m;
        const auto& c=cell[std::popcount(a.starts&(bit-1))];
        std::array<U64,4> values;
        for(unsigned j=0;j<4;++j) {
            const auto mask=c.mask[j];
            auto* pixels=reinterpret_cast<const U32*>(slab.data()+c.values[j]);
            auto pos=std::popcount(mask&(t-1));
            values[j]=pixels[pos]|(U64(pixels[pos+bool(mask&t)])<<32);
        }
        const auto [low,detail]=tiles::square(values,mean8);
        auto* p=reinterpret_cast<U32*>(slab.data()+c.low);
        const auto i=std::popcount(c.active()&(t-1));
        if(!i) p[0]=U32(low);
        p[i+1]=U32(low>>32);
        if(!detail) continue;
        starts|=bit;columns|=U32(c.columns);
        for(unsigned j=0;j<4;++j) out->pair[j]=values[j];
        ++out;
    }
    desc.starts=U16(starts);desc.columns=U16(columns);
}

// The scan retains its entering patch until the last scale has published.
// Two page cursors alternate between the incoming and outgoing low bands.
// A third owns the current index views and is recycled after each map.
template<class Done> struct Spatial {
    Signal& output;
    const Geometry& g;
    Owner owner;
    Panel& interval;
    U32 seed;
    bool initial;
    Done done;
    RowPool* pool;
    Plane plane[2];
    Arena pages[2],table;
    struct Group {
        U32 y,starts,count;
        U64 instants;
        Corners* cells;
        LiftInput* inputs;
    };
    Group* groups;
    U32 k=0,ng=0;

    void start(Worker& w,RowPool& display,Interval prefix) {
        output.pages.enter(w.output);
        output.inputs.enter(w.output);
        output.tally.painted=interval.painted;
        output.tally.restored=interval.restored;
        pages[0].enter(w.output);
        interval.expand(w,display,pages[0],plane[0],prefix,seed,[this](Worker& q) {
            interval.release_inputs(q);
            scale(q);
        });
    }
    void scale(Worker& w) {
        if(k==owner.levels()) {finish(w);return;}
        auto& slab=w.team->pages();
        auto& src=plane[k&1];
        auto& dst=plane[1-(k&1)];
        auto& store=pages[1-(k&1)];
        output.inputs.enter(w.output);
        store.enter(w.output);store.rewind();
        table.enter(w.output);table.rewind();
        dst.reset();
        const Timeline empty{0,byte_offset(slab,&seed)};
        const auto extent=g.axis[owner.depth-k];
        const auto width=std::min(side>>k,extent.x-(owner.left()>>k));
        const auto height=std::min(side>>k,extent.y-(owner.top()>>k));
        groups=table.array<Group>((height+1)/2);
        ng=0;
        Size slots=0,work=0;
        for(U32 j=0;j<height;j+=2) {
            const U32 below=j+(j+1<height),y=j/2;
            const auto sites=src.active[j]|src.active[below];
            if(!sites) continue;
            const U32 edges=src.edges(j)|src.edges(below);
            const U32 cuts=(edges|(edges<<1)|(edges>>1))&0x55555555u;
            const U32 pairs=(sites|(sites>>1))&cuts;
            if(!pairs) continue;
            auto& group=groups[ng++];
            const U32 n=std::popcount(pairs);
            auto* cells=table.array<Corners>(n);
            U32 reps=0,starts=0,i=0;
            U64 mask=0;
            for(auto m=pairs;m;m&=m-1) {
                const U32 col=std::countr_zero(m),x=col/2;
                const U32 tail=cuts&-((m&-m)<<1);
                const U32 end=std::countr_zero(tail)/2;
                const auto a=src.pair(col,j,width,&empty);
                const auto b=src.pair(col,below,width,&empty);
                const Timeline* lines[]={a.l,a.r,b.l,b.r};
                auto& c=cells[i++];
                c.columns=(1u<<end)-(1u<<x);
                for(unsigned z=0;z<4;++z) {
                    c.mask[z]=lines[z]->mask;
                    c.values[z]=lines[z]->offset;
                }
                auto active=c.active();
                if(!active) c.low=mean8(mean8(a.l->initial(slab),b.l->initial(slab)),
                                        mean8(a.r->initial(slab),b.r->initial(slab)));
                auto ticks=std::popcount(active);
                output.tally.lifted+=ticks*std::popcount(c.columns);
                reps+=ticks;
                mask|=active;
                starts|=1u<<x;
            }
            group={y,starts,n,mask,cells,nullptr};
            auto* low=dst.reserve(store,y,pairs,reps);
            for(auto& c:std::span(cells,n)) {
                if(!c.active()) *low=U32(c.low);
                c.low=byte_offset(slab,low);
                low+=1+std::popcount(c.active());
            }
            slots+=std::popcount(mask);
            work+=reps;
        }
        auto publish=[this](Worker& r){consume(r);};
        if(!slots) {pool[k].submit(w,table,{},0,0,0,publish);return;}
        auto* rows=table.array<tiles::Support>(slots);
        Size index=0;
        for(auto& group:std::span(groups,ng)) {
            if(!group.instants) continue;
            U16 lanes[64]{};
            U32 reps=0,j=0;
            for(auto m=group.starts;m;m&=m-1) {
                const auto bits=group.cells[j++].active();
                reps+=std::popcount(bits);
                for(auto t=bits;t;t&=t-1) lanes[std::countr_zero(t)]|=U16(m&-m);
            }
            const auto n=Size(std::popcount(group.instants));
            const Size bytes=sizeof(LiftInput)+n*sizeof(SiteRun)+reps*sizeof(LiftSite);
            auto* mem=output.inputs.get(bytes,alignof(LiftInput));
            group.inputs=::new(mem) LiftInput;
            auto* desc=::new(group.inputs+1) SiteRun[n];
            auto* data=::new(desc+n) LiftSite[reps];
            group.inputs->runs={desc,n};
            const auto cells=byte_offset(slab,group.cells);
            for(auto m=group.instants;m;m&=m-1) {
                const U32 t=std::countr_zero(m);
                rows[index++]={cells,m&-m,byte_offset(slab,desc),lanes[t],group.starts};
                *desc++={byte_offset(slab,data),interval.events[t].tick,0,0};
                data+=std::popcount(lanes[t]);
            }
        }
        auto x=borrow(slab,rows,slots,4,8,TILE_I64);
        auto bytes=slots*(sizeof(tiles::Support)+sizeof(SiteRun))+work*(sizeof(LiftSite)+4);
        pool[k].submit(w,table,x,work,bytes,64*work,publish);
    }

    void consume(Worker& w) {
        auto& slab=w.team->pages();
        auto& dst=plane[1-(k&1)];
        output.pages.enter(w.output);
        for(auto& group:std::span(groups,ng)) {
            for(auto& cell:std::span(group.cells,group.count)) {
                auto* p=reinterpret_cast<U32*>(slab.data()+cell.low);
                Timeline next{0,cell.low};
                U32 i=0,n=0;
                for(auto bits=cell.active();bits;bits&=bits-1) {
                    auto v=p[++i];
                    if(v!=p[n]) {next.mask|=bits&-bits;p[++n]=v;}
                }
                if(next.mask || next.initial(slab)!=seed) dst.put(group.y,U32(cell.columns),next);
            }
            auto* input=group.inputs;
            if(!input) continue;
            Size j=0,signals=0;
            for(auto r:input->runs) {
                if(!r.starts) continue;
                input->runs[j++]=r;
                const auto occupied=std::popcount(r.starts);
                output.tally.representatives+=occupied;
                if(g.isolated(r.tick)) output.digits+=r.digit_bytes();
                else signals+=occupied;
            }
            if(!j) continue;
            auto* mem=output.pages.get(3*(j*sizeof(Sample)+signals*sizeof(Quad)),alignof(Sample));
            auto* labels=::new(mem) Sample[3*j];
            auto* values=signals?::new(labels+3*j) Quad[3*signals]:nullptr;
            output.runs+=j;
            *input={output.groups,input->runs.first(j),labels,values};
            output.groups=input;
            for(U32 b=0;b<3;++b) output.rows[row_number(k,group.y,b)]={labels+b*j,j};
        }
        ++k;
        scale(w);
    }
    void finish(Worker& w) {
        output.pages.enter(w.output);
        auto& slab=w.team->pages();
        const Timeline empty{0,byte_offset(slab,&seed)};
        const auto& low=*plane[k&1].pair(0,0,1,&empty).l;
        if(owner.depth>steps) {
            auto* out=output.pages.array<Low>(std::popcount(low.mask));
            const U32 pos=(owner.y%side)*side+owner.x%side;
            U32 n=0;
            for(auto m=low.mask;m;m&=m-1) {
                out[n]={interval.events[std::countr_zero(m)].tick,pos,low.data(slab)[n+1]};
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
                U32 first=low.initial(slab);
                if(!interval.events.front().tick && (low.mask&1)) first=low.data(slab)[1];
                terminal(0,opponent(delta(unpack(first),unpack(0xff808080u))));
            }
            for(auto m=low.mask;m;m&=m-1) {
                const auto tick=interval.events[std::countr_zero(m)].tick;
                if(!tick) continue;
                const auto [before,after]=low.pair(slab,m&-m);
                terminal(tick,opponent(delta(unpack(after),unpack(before))));
            }
            output.rows[root_slot]={tail,size};
        }
        table.retire(w.output);
        for(auto& p:pages) p.retire(w.output);
        auto publish=done;
        publish(w);
    }
};

template<class Done>
inline void lift_changed_sites(Worker& w,Signal& output,const Geometry& g,Owner owner,
                               Panel& interval,Interval prefix,U32 seed,bool initial,RowPool& display,RowPool* pool,Done done) {
    interval.pages.enter(w.output);
    auto* input=interval.pages.make<Spatial<Done>>(output,g,owner,interval,seed,initial,done,pool);
    input->start(w,display,prefix);
}
} // namespace cca::field::program
