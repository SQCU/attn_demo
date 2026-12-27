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
    LiftCounts sizes;
};
using Sample=Point;
struct Signal {
    Arena pages,inputs;
    LiftInput* groups;
    std::span<Sample> rows[root_slot+1];
    LowBand low;
    Size runs,digits,groups_count;
    Metrics tally;
};

// A parent owns the disjoint destinations of its child low rows.
// Only the root projects deltas here. All other rows retain the
// time and value views produced by the last occupied spatial rank.
inline void low_band(const Pages& s,mesh_tile x,mesh_tile) {
    const auto& r=*row<LowBand>(s,x,0);
    const auto* values=reinterpret_cast<const U32*>(s.data()+r.values);
    auto time=[&](U32 i){return *reinterpret_cast<const U32*>(s.data()+r.ticks+i*r.stride);};
    U32 k=0,n=0;
    auto put=[&](U32 tick,U32 before,U32 after) {
        auto v=opponent(delta(unpack(after),unpack(before)));
        U16 live=0;
        for(auto c:v) live+=c!=0;
        if(!live) return;
        auto target=r.quads+n*sizeof(Quad);
        *reinterpret_cast<Quad*>(s.data()+target)=v;
        reinterpret_cast<Sample*>(s.data()+r.target)[n++]={tick,1,live,(target<<16)|1};
    };
    if(r.initial) put(0,neutral_bgra,values[!time(0) && (r.mask&1)]);
    for(auto m=r.mask;m;m&=m-1,++k) {
        const U32 t=time(std::countr_zero(m));
        if(!r.root) reinterpret_cast<Low*>(s.data()+r.target)[k]={t,r.site,values[k+1]};
        else if(t) put(t,values[k],values[k+1]);
    }
    if(r.root) *reinterpret_cast<Size*>(s.data()+r.receipt)=n;
}
template<class Done>
inline void low_bands(Worker& w,LowBand* rows,Size size,Size lanes,Done done) {
    if(!lanes) {done(w);return;}
    auto x=borrow(w.team->pages(),rows,size,sizeof(LowBand)/8,8,TILE_I64);
    RowPool::offer(w,Kernel::LowBand,low_band,x,lanes,size*sizeof(LowBand)+lanes*24,12*lanes,done);
}

// A pair of 32-column rows contracts into 16 support lanes. All ranks
// address their original timelines. The same operation publishes the
// next sparse low row and the detail inputs at their final locations.
inline void support_row(const Pages& slab,mesh_tile view,mesh_tile) {
    const auto& a=*row<tiles::Support>(slab,view,0);
    const auto* empty=reinterpret_cast<const U32*>(slab.data()+a.empty);
    auto* heads=reinterpret_cast<Timeline*>(slab.data()+a.heads);
    auto* low=reinterpret_cast<U32*>(slab.data()+a.values);
    auto* desc=reinterpret_cast<SiteRun*>(slab.data()+a.runs);
    auto* data=reinterpret_cast<LiftSite*>(slab.data()+a.sites);
    struct Column {
        U64 mask[4];
        const U32* src[4];
        U32* target;
        U32 span;
        U64 changed;
    } column[16];
    U16 visits[64]{};
    BandRow next{};
    LiftCounts sizes{};
    for(U32 m=a.pieces;m;m&=m-1) {
        const U32 pos=m&-m,col=std::countr_zero(m),x=col>>1;
        const U32 tail=a.cuts&-(pos<<1),end=std::countr_zero(tail)>>1;
        auto& c=column[x];
        c.span=(1u<<end)-(1u<<x);c.changed=0;
        U64 history=0;
        for(unsigned z=0;z<4;++z) {
            const U32 bit=pos<<((z&1) && col+1<a.width);
            const U32 present=z<2?a.active0:a.active1,heads=z<2?a.starts0:a.starts1;
            const auto* lines=reinterpret_cast<const Timeline*>(slab.data()+(z<2?a.line0:a.line1));
            if(present&bit) {
                const auto& line=lines[std::popcount(heads&((bit<<1)-1))-1];
                c.src[z]=line.data(slab);history|=c.mask[z]=line.mask;
            } else {c.src[z]=empty;c.mask[z]=0;}
        }
        c.target=low;
        *low=U32(mean8(mean8(*c.src[0],*c.src[2]),mean8(*c.src[1],*c.src[3])));
        const U32 count=std::popcount(history);
        low+=1+count;
        next.lifted+=count*std::popcount(c.span);
        for(auto t=history;t;t&=t-1) visits[std::countr_zero(t)]|=U16(1u<<x);
    }
    for(auto rem=a.instants;rem;rem&=rem-1) {
        const auto t=rem&-rem;
        const U32 tick=std::countr_zero(t);
        const auto* time=reinterpret_cast<const U32*>(slab.data()+a.ticks+a.stride*tick);
        SiteRun run{byte_offset(slab,data),*time,0,0};
        for(U32 m=visits[tick];m;m&=m-1) {
            auto& c=column[std::countr_zero(m)];
            std::array<U64,4> values;
            for(unsigned z=0;z<4;++z) {
                auto i=std::popcount(c.mask[z]&(t-1));
                const auto* p=c.src[z]+i;
                values[z]=*p|(U64(p[bool(c.mask[z]&t)])<<32);
            }
            const auto [v,detail]=tiles::square(values,mean8);
            if(U32(v)!=U32(v>>32)) {
                c.changed|=t;
                c.target[std::popcount(c.changed)]=U32(v>>32);
            }
            if(!detail) continue;
            run.starts|=U16(m&-m);run.columns|=U16(c.span);
            for(unsigned z=0;z<4;++z) data->pair[z]=values[z];
            ++data;
        }
        if(run.starts) {
            auto width=std::popcount(run.starts);
            sizes.sites+=width;
            if(a.independent&t) {
                sizes.direct|=U64(1)<<sizes.count;
                sizes.digit_units+=1+std::popcount(run.columns);
            } else sizes.temporal+=width;
            ++sizes.count;
            *desc++=run;
        }
    }
    for(U32 m=a.pieces;m;m&=m-1) {
        const U32 x=std::countr_zero(m)>>1;
        const auto& c=column[x];
        if(!c.changed && *c.target==*empty) continue;
        *heads++={c.changed,byte_offset(slab,c.target)};
        next.starts|=1u<<x;next.active|=c.span;next.instants|=c.changed;
        next.footprint+=std::popcount(c.changed)*std::popcount(c.span);
    }
    if(a.instants) *reinterpret_cast<LiftCounts*>(slab.data()+a.runs-sizeof(LiftCounts))=sizes;
    *reinterpret_cast<BandRow*>(slab.data()+a.receipt)=next;
}

template<class Done> struct Spatial {
    Signal& output;
    const Geometry& g;
    Owner owner;
    Panel& interval;
    U32 seed;
    bool initial;
    Done done;
    Plane plane[2];
    Arena pages[2],table;
    struct Group {
        U32 y;
        LiftInput* inputs;
    };
    Group* groups;
    U32 k=0,ng=0;

    void start(Worker& w,Interval prefix) {
        output.pages.enter(w.output);
        output.inputs.enter(w.output);
        output.tally.painted=interval.painted;
        output.tally.restored=interval.restored;
        pages[0].enter(w.output);
        interval.expand(w,pages[0],plane[0],prefix,seed,[this](Worker& q) {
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
        output.pages.enter(w.output);
        store.enter(w.output);store.rewind();
        table.enter(w.output);table.rewind();
        dst.reset();
        const auto extent=g.axis[owner.depth-k];
        const U32 width=std::min(side>>k,extent.x-(owner.left()>>k));
        const U32 height=std::min(side>>k,extent.y-(owner.top()>>k));
        groups=table.array<Group>((height+1)/2);
        auto* rows=table.array<tiles::Support>((height+1)/2);
        ng=0;
        Size slots=0,work=0;
        for(U32 j=0;j<height;j+=2) {
            const U32 below=j+(j+1<height),y=j/2;
            const auto& a=src.band[j];
            const auto& b=src.band[below];
            const U32 sites=a.active|b.active;
            if(!sites) continue;
            const U32 edges=a.edges()|b.edges();
            const U32 cuts=(edges|(edges<<1)|(edges>>1))&0x55555555u;
            const U32 pieces=(sites|(sites>>1))&cuts;
            const U64 instants=a.instants|b.instants;
            const U32 n=std::popcount(instants),p=std::popcount(pieces);
            // Each changing pair uses at least one changed parent column.
            // The tighter of these bounds reserves the disjoint output.
            // No unused lane is initialized, visited or emitted.
            const U32 capacity=std::min(n*p,a.footprint+(j!=below?b.footprint:0));
            // The last low is consumed once, directly by the parent.
            auto& destination=k+1==owner.levels() && owner.depth>steps?output.pages:store;
            auto* low=dst.reserve(destination,y,pieces,capacity);
            LiftInput* input=nullptr;
            U64 runs=0,values=0;
            if(n) {
                auto bytes=sizeof(LiftInput)+n*sizeof(SiteRun)+capacity*sizeof(LiftSite);
                auto* mem=output.inputs.get(bytes,alignof(LiftInput));
                input=::new(mem) LiftInput;
                auto* desc=::new(input+1) SiteRun[n];
                auto* data=::new(desc+n) LiftSite[capacity];
                input->runs={desc,n};
                runs=byte_offset(slab,desc);
                values=byte_offset(slab,data);
            }
            rows[ng]={a.active,a.starts,b.active,b.starts,
                a.active?byte_offset(slab,src.rows[j]):0,b.active?byte_offset(slab,src.rows[below]):0,
                pieces,cuts,width,sizeof(Claim),byte_offset(slab,&seed),instants,
                byte_offset(slab,interval.events.data()),runs,values,byte_offset(slab,dst.rows[y]),
                byte_offset(slab,low),byte_offset(slab,&dst.band[y]),interval.independent};
            groups[ng++]={y,input};
            slots+=n;work+=p+capacity;
        }
        auto publish=[this](Worker& r){consume(r);};
        if(!ng) {publish(w);return;}
        auto x=borrow(slab,rows,ng,sizeof(tiles::Support)/8,8,TILE_I64);
        auto bytes=ng*sizeof(tiles::Support)+slots*sizeof(SiteRun)+work*(sizeof(LiftSite)+4);
        RowPool::offer(w,Kernel::Support,support_row,x,work,bytes,64*work,publish);
    }

    void consume(Worker& w) {
        auto& dst=plane[1-(k&1)];
        output.pages.enter(w.output);
        for(auto& group:std::span(groups,ng)) {
            output.tally.lifted+=dst.band[group.y].lifted;
            auto* input=group.inputs;
            if(!input) continue;
            const auto counts=input->sizes;
            const Size j=counts.count,signals=counts.temporal;
            output.tally.representatives+=counts.sites;
            output.digits+=digit_unit*counts.digit_units;
            if(!j) continue;
            auto* mem=output.pages.get(3*(j*sizeof(Sample)+signals*sizeof(Quad)),alignof(Sample));
            auto* labels=::new(mem) Sample[3*j];
            if(signals) ::new(labels+3*j) Quad[3*signals];
            output.runs+=j;++output.groups_count;
            *input={output.groups,input->runs.first(j),labels,counts};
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
        const auto& src=plane[k&1];
        const auto& low=src.band[0].active?src.rows[0][0]:empty;
        const U32 site=(owner.y%side)*side+owner.x%side;
        auto& m=output.low;
        m={low.mask,low.offset,byte_offset(slab,interval.events.data()),0,0,0,site,sizeof(Claim),0,0};
        if(owner.depth>steps) {release(w);return;}
        m.root=1;m.initial=initial;
        const Size n=std::popcount(low.mask)+initial;
        if(!n) {release(w);return;}
        auto* tail=output.pages.array<Sample>(n);
        table.enter(w.output);
        auto* count=table.make<Size>(Size(0));
        m.target=byte_offset(slab,tail);
        m.quads=byte_offset(slab,output.pages.array<Quad>(n));
        m.receipt=byte_offset(slab,count);
        low_bands(w,&m,1,n,[this,tail,count](Worker& q){
            output.rows[root_slot]={tail,*count};
            release(q);
        });
    }
    void release(Worker& w) {
        table.retire(w.output);
        for(auto& p:pages) p.retire(w.output);
        auto publish=done;
        publish(w);
    }
};

template<class Done>
inline void lift_changed_sites(Worker& w,Signal& output,const Geometry& g,Owner owner,
                               Panel& interval,Interval prefix,U32 seed,bool initial,Done done) {
    interval.pages.enter(w.output);
    auto* input=interval.pages.make<Spatial<Done>>(output,g,owner,interval,seed,initial,done);
    input->start(w,prefix);
}
} // namespace cca::field::program
