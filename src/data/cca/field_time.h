// Endomorphisms on sparse displayed and carried patches. The same
// temporal product applies to descriptors and promoted low assignments.
#pragma once
#include "field_indexed.h"
#include "../tile_order.h"

namespace cca::field::program {
struct Low {U32 tick,site,colour;};
struct Claim {
    U32 tick,rows;
    Paint* paint;
    U64 index;
    Size low_bytes;
    Size live_bytes() const {
        if(!paint) return sizeof(Claim)+low_bytes;
        auto clear=paint->source->dispose==2;
        auto cells=clear?side*side:paint->counts.sites;
        return sizeof(Claim)+sizeof(U32)*cells;
    }
};
struct Claims {
    Claim* data;
    Size size;
    // Only ranks of present facts participate. An index is never
    // allocated for every owner-clock pair.
    static void indexed(Worker& w,Arena& a,Paint* list,U32 clocks,To<Claims> out) {
        Size n=0;
        for(auto* p=list;p;p=p->neighbour) ++n;
        auto* x=a.array<Claim>(std::max(Size(1),2*n));
        Size j=0;
        for(auto* p=list;p;p=p->neighbour) x[j++]={p->source->tick,p->counts.rows,p,byte_offset(*a.backing(),p->offsets),0};
        Order::by_key(w,a,x,n,std::bit_width(clocks-1),[=](Worker& q,Claim* ordered) {
            // A temporary display followed by a gap needs one carry.
            Size end=2*n;
            U32 next=clocks;
            for(Size i=n;i;) {
                const auto claim=ordered[--i];
                auto mode=claim.paint->source->dispose;
                if((mode==2 || mode==3) && claim.tick+1<next)
                    x[--end]={claim.tick+1,0,nullptr,0,0};
                x[--end]=claim;
                next=claim.tick;
            }
            out(q,{x+end,2*n-end});
        });
    }
    static void inherited(Worker& w,Arena& a,Low* lows,Size n,To<Claims> ready) {
        // Sorted low records form one run per (tick,y). The row mask
        // fixes the address in the same index as a source claim. Values
        // remain on the producer's pages until projection completes.
        auto& slab=w.team->pages();
        Size ticks=0,lines=0;
        for(Size i=0;i<n;++i) {
            const auto head=!i || lows[i].tick!=lows[i-1].tick;
            ticks+=head;
            lines+=head || lows[i].site/side!=lows[i-1].site/side;
        }
        auto* x=a.array<Claim>(ticks);
        auto* index=a.array<U64>(lines);
        auto* words=a.array<U32>(n+lines*2);
        auto* maps=a.array<RowProjection>(lines);
        Size j=0,k=0;
        for(Size i=0;i<n;) {
            const U32 tick=lows[i].tick;
            Size first=i;
            auto* rows=index+k;
            U32 mask=0;
            do {
                const auto y=lows[i].site/side;
                const Size start=i++;
                while(i<n && lows[i].tick==tick && lows[i].site/side==y) ++i;
                const auto count=U32(i-start);
                maps[k++]={byte_offset(slab,lows+start),byte_offset(slab,words),count,0};
                mask|=1u<<y;
                words+=2+count;
            } while(i<n && lows[i].tick==tick);
            auto* end=index+k;
            // Low records arrive in descending spatial rank.
            for(auto m=mask;m;m&=m-1) *rows++=maps[--end-index].destination;
            x[j++]={tick,mask,nullptr,byte_offset(slab,end),sizeof(Low)*(i-first)};
        }
        project_rows<true>(w,maps,lines,n,[=](Worker& q){ready(q,{x,j});});
    }
};

struct Patch {
    struct Row {
        U32 mask,starts;
        U32* colour;
        U32 edges() const {return starts|((mask<<1)&~mask);}
        U32 read(U32 bit,U32 seed) const {
            return mask&bit?colour[std::popcount(starts&(bit|(bit-1)))-1]:seed;
        }
    };
    Row row[side];
    static Patch* overlay(Arena& a,Patch* earlier,Patch* later) {
        if(!later || earlier==later) return earlier;
        if(!earlier) return later;
        auto* result=a.array<Patch>(1);
        for(U32 y=0;y<side;++y) {
            const auto l=earlier->row[y],r=later->row[y];
            if(!r.mask) {result->row[y]=l;continue;}
            if(!(l.mask&~r.mask)) {result->row[y]=r;continue;}
            const U32 m=l.mask|r.mask;
            // A later assignment occludes all interior cuts in the
            // earlier run. At its end the earlier run can resume.
            const U32 starts=r.starts|((l.starts|(r.mask<<1))&l.mask&~r.mask);
            auto* dest=a.array<U32>(std::popcount(starts));
            result->row[y]={m,starts,dest};
            for(auto bits=starts;bits;bits&=bits-1) {
                auto b=bits&-bits;
                *dest++=(r.mask&b?r:l).read(b,0);
            }
        }
        return result;
    }
};
struct Interval {
    Patch *shown=nullptr,*carry=nullptr;
    bool present=false;
};
inline Interval compose_interval(Worker&,Arena& a,Interval left,Interval right) {
    if(!left.present) return right;
    if(!right.present) return left;
    auto* show=Patch::overlay(a,left.carry,right.shown);
    auto* pass=right.shown==right.carry?show:Patch::overlay(a,left.carry,right.carry);
    return {show,pass,true};
}

struct Timeline {
    U64 mask;
    // The inherited value is rank zero. Later entries exist only at
    // active ranks. The two endpoints differ by a single membership bit.
    U64 offset;
    U32* data(const Pages& slab) const {return reinterpret_cast<U32*>(slab.data()+offset);}
    U32 initial(const Pages& slab) const {return *data(slab);}
    std::pair<U32,U32> pair(const Pages& slab,U64 bit) const {
        const auto i=std::popcount(mask&(bit-1));
        const auto* p=data(slab);
        return {p[i],p[i+bool(mask&bit)]};
    }
};
// A run is an assertion about identical operands, established by the
// producer's start/end events. Membership never depends on equality of
// projected coefficients. One timeline serves every column in the run.
struct Plane {
    BandRow band[side];
    Timeline* rows[side];
    void reset() {std::fill_n(band,side,BandRow{});}
    U32* reserve(Arena& a,U32 y,U32 pieces,U32 changes) {
        const U32 n=std::popcount(pieces);
        auto* mem=a.get(n*sizeof(Timeline)+(n+changes)*sizeof(U32),alignof(Timeline));
        auto* line=::new(mem) Timeline[n];
        rows[y]=line;
        return ::new(line+n) U32[n+changes];
    }
};

// A panel contains at most the number of bits in a register. Its local
// scan is a bit predecessor operation. There is no time recurrence.
struct Panel {
    // The two 32-bit rows are already the complete spatial assertions
    // of one time step. A query extracts a column in time only for an
    // occupied representative. There is no dense scan over the row.
    using Step=StepBits;
    struct Strip {
        Step* step;
        U64* runs;
        StripMask mask;
        TimeBits* temporal=nullptr;
    };
    struct Site {
        U64 draw,clear;
        const U64* runs;
        const Byte* base;
        U32 through;
        U32 literal(U64 bit) const {
            const auto* p=reinterpret_cast<const U32*>(base+runs[std::countr_zero(bit)]);
            return p[std::popcount(p[0]&through)];
        }
    };
    Arena pages;
    std::span<const Claim> events;
    Strip* row[side];
    U32 background[64];
    U64 keep=0,restore=0;
    U64 painted=0,restored=0;

    // Bind time records by rank. An unoccupied strip has no Step,
    // no offsets and no temporal incidence, even inside a large square.
    static void bind_strip(const Pages& slab,mesh_tile view,mesh_tile) {
        const auto& a=*tiles::row<StripMap>(slab,view,0);
        auto* base=slab.data();
        auto* epochs=reinterpret_cast<const Epoch*>(base+a.events);
        auto* steps=reinterpret_cast<Step*>(base+a.steps);
        auto* runs=reinterpret_cast<U64*>(base+a.runs);
        U32 active=0,cuts=0;
        for(U32 i=0;i<a.count;++i) {
            const auto e=epochs[i];
            const U32 clear=e.discard&a.bit?e.clear:0;
            U32 draw=0;
            if(e.rows&a.bit) {
                const auto* offsets=reinterpret_cast<const U64*>(base+e.index);
                auto off=offsets[std::popcount(e.rows&(a.bit-1))];
                const auto* row=reinterpret_cast<const U32*>(base+off);
                draw=row[0];cuts|=row[1];
                runs[i]=off+4;
            }
            active|=clear|draw;
            cuts|=((draw<<1)&~draw)|(clear^(clear<<1));
            steps[i]={draw,clear};
        }
        *reinterpret_cast<StripMask*>(base+a.summary)={active,cuts};
    }
    template<class Done> void bind(Worker& w,Owner owner,U32 bg,Done done) {
        auto& slab=w.team->pages();
        auto* epochs=pages.array<Epoch>(events.size());
        U32 occupied=0;
        for(Size t=0;t<events.size();++t) {
            const auto& e=events[t];
            const auto bit=U64(1)<<t;
            auto& epoch=epochs[t];
            epoch={e.index,e.rows,0,0,0};
            if(auto* p=e.paint) {
                auto* f=p->source;
                painted+=p->counts.sites;
                if(f->dispose==2) {
                    U32 lo=std::max(owner.top(),f->y)-owner.top();
                    U32 hi=std::min(owner.top()+side,f->bottom)-owner.top();
                    U32 l=std::max(owner.left(),f->x)-owner.left();
                    U32 r=std::min(owner.left()+side,f->right)-owner.left();
                    background[t]=f->outside(bg);
                    epoch.discard=U32((U64(1)<<hi)-(U64(1)<<lo));
                    epoch.clear=U32((U64(1)<<r)-(U64(1)<<l));
                    restored+=(hi-lo)*(r-l);
                } else if(f->dispose==3) {restore|=bit;restored+=p->counts.sites;}
                else keep|=bit;
            } else keep|=bit;
            occupied|=epoch.rows|epoch.discard;
        }
        std::fill_n(row,side,nullptr);
        if(!occupied) {done(w);return;}
        const Size n=std::popcount(occupied),lanes=n*events.size();
        auto* mem=pages.get(n*sizeof(Strip)+lanes*(sizeof(Step)+sizeof(U64)),alignof(Strip));
        auto* stripe=::new(mem) Strip[n];
        auto* steps=::new(stripe+n) Step[lanes];
        auto* runs=::new(steps+lanes) U64[lanes];
        auto* maps=pages.array<StripMap>(n);
        Size k=0;
        for(auto m=occupied;m;m&=m-1) {
            auto y=std::countr_zero(m);
            row[y]=stripe;
            *stripe={steps,runs,{}};
            maps[k++]={byte_offset(slab,epochs),byte_offset(slab,steps),byte_offset(slab,runs),
                       byte_offset(slab,&stripe->mask),m&-m,U32(events.size())};
            ++stripe;steps+=events.size();runs+=events.size();
        }
        auto x=borrow(slab,maps,n,sizeof(StripMap)/8,8,TILE_I64);
        RowPool::offer(w,Kernel::Bind,bind_strip,x,lanes,
            n*(sizeof(StripMap)+8)+lanes*(sizeof(Epoch)+16+sizeof(Step)+sizeof(U64)),12*lanes,done);
    }
    // Each set bit names one change in one column. The physical output
    // contains only representatives. Refinements of an inherited run
    // recover the same column by predecessor rank at either input cut.
    static void transpose(const Pages& slab,mesh_tile view,mesh_tile) {
        auto a=*tiles::row<Incidence>(slab,view,0);
        auto* domain=reinterpret_cast<const Step*>(slab.data()+a.step);
        auto* out=reinterpret_cast<TimeBits*>(slab.data()+a.output);
        U32 next=0;
        for(auto m=a.starts;m;m&=m-1) {
            const auto i=std::countr_zero(m);
            out[next++]={(domain[0].draw>>i)&1u,(domain[0].clear>>i)&1u};
        }
        for(U32 j=1;j<a.count;++j) {
            const auto b=U64(1)<<j;
            for(auto m=domain[j].draw&a.starts;m;m&=m-1)
                out[std::popcount(a.starts&((m&-m)-1))].draw|=b;
            for(auto m=domain[j].clear&a.starts;m;m&=m-1)
                out[std::popcount(a.starts&((m&-m)-1))].clear|=b;
        }
    }
    struct Columns {
        const Strip* strip;
        const Byte* base;
        U32 changes=0;
        Columns(const Panel& panel,U32 y,U32 pieces):strip(panel.row[y]),base(panel.pages.backing()->data()) {
            if(!strip) return;
            const auto n=panel.events.size();
            for(Size j=0;j<n;++j) {
                const auto [a,b]=strip->step[j];
                changes+=std::popcount(a&pieces);
                if(j+1<n) changes+=std::popcount(pieces&(b|((panel.restore>>j)&1?a:0)));
            }
        }
        Site site(U32 x) const {
            const U32 through=UINT32_MAX>>(31-x);
            if(!strip || !((strip->mask.occupied>>x)&1)) return {0,0,nullptr,base,through};
            const auto a=strip->step[0];
            auto m=strip->temporal?
                strip->temporal[std::popcount(strip->mask.boundary&strip->mask.occupied&through)-1]:
                TimeBits{(a.draw>>x)&1u,(a.clear>>x)&1u};
            return {m.draw,m.clear,strip->runs,base,through};
        }
    };
    static U64 top(U64 m) {return std::bit_floor(m);}
    U32 assignment(const Site& p,U64 bit) const {
        return p.clear&bit?background[std::countr_zero(bit)]:p.literal(bit);
    }
    U64 assignments(const Site& p) const {return (p.draw&keep)|p.clear;}
    void release_inputs(Worker& w) const {
        for(auto& e:events) if(e.paint) {
            auto* s=e.paint->owner;
            w.arrived(s->readers,[s](Worker& r){s->pages.retire(r.output);});
        }
    }
    template<class Send> void summarize(Worker& w,RowPool& pool,Owner owner,U32 bg,bool successor,Send send) {
        pages.enter(w.output);
        bind(w,owner,bg,[this,&pool,successor,send](Worker& q){
            pages.enter(q.output);
            project(q,pool,successor,send);
        });
    }
    template<class Send> void project(Worker& w,RowPool& pool,bool successor,Send send) {
        auto ready=[this,successor,send](Worker& r) {
            pages.enter(r.output);
            send(r,conclude(successor));
        };
        U32 n=0;
        if(events.size()>1) for(auto* p:row) n+=p && p->mask.occupied;
        // One time step already *is* the temporal address bit. It has no
        // inner dimension to contract or additional incidence data to own.
        if(!n) {pool.submit(w,pages,{},0,0,0,ready);return;}
        auto& slab=w.team->pages();
        auto* tasks=pages.array<Incidence>(n);
        Size work=0,i=0;
        const auto width=ceil_div(events.size(),8);
        for(auto* p:row) if(p && p->mask.occupied) {
            const auto starts=p->mask.boundary&p->mask.occupied;
            const auto k=std::popcount(starts);
            p->temporal=pages.array<TimeBits>(k);
            tasks[i++]={byte_offset(slab,p->step),byte_offset(slab,p->temporal),starts,U16(events.size()),U16(work*width)};
            work+=k;
        }
        const auto x=borrow(slab,tasks,n,3,8,TILE_I64);
        const Size bytes=n*(sizeof(Incidence)+events.size()*sizeof(Step))+work*sizeof(TimeBits);
        const auto lanes=work*events.size();
        pool.submit(w,pages,x,lanes,bytes,4*lanes,ready,work*width);
    }
    Interval conclude(bool successor) {
        // The last panel has no outgoing prefix. Its own incoming
        // prefix and local display events still participate in the lift.
        if(!successor) return {};
        auto* end=pages.make<Patch>();
        const auto final=U64(1)<<(events.size()-1);
        // Whether the two conclusions may share one row follows from
        // the mode, never from a comparison of payload bytes.
        const bool keeps=(keep&final)!=0;
        auto* visible=keeps?end:pages.make<Patch>();
        for(U32 y=0;y<side;++y) if(row[y]) {
            U32 shown[side],carried[side],s=0,c=0,sm=0,cm=0,ss=0,cs=0;
            const U32 cuts=row[y]->mask.boundary;
            const Columns columns(*this,y,cuts&row[y]->mask.occupied);
            for(auto m=cuts&row[y]->mask.occupied;m;m&=m-1) {
                const U32 b=m&-m,next=cuts&-(b<<1);
                const U32 span=(next&-next)-b;
                auto p=columns.site(std::countr_zero(m));
                auto last=top(assignments(p));
                if(last) {carried[c++]=assignment(p,last);cm|=span;cs|=b;}
                if(keeps) continue;
                if(p.draw&final) {shown[s++]=p.literal(final);sm|=span;ss|=b;}
                else if(auto prev=top(assignments(p)&(final-1))) {
                    shown[s++]=assignment(p,prev);sm|=span;ss|=b;
                }
            }
            auto save=[&](Patch* q,U32 mask,U32 starts,U32 n,U32* src) {
                if(!n) return;
                auto* dst=pages.array<U32>(n);
                std::copy_n(src,n,dst);q->row[y]={mask,starts,dst};
            };
            save(end,cm,cs,c,carried);
            if(!keeps) save(visible,sm,ss,s,shown);
        }
        return {visible,end,true};
    }
    static void emit_row(const Pages& slab,mesh_tile view,mesh_tile) {
        const auto& a=*tiles::row<TimelineMap>(slab,view,0);
        auto* base=slab.data();
        auto u32=[&](U64 off){return reinterpret_cast<U32*>(base+off);};
        auto* lines=reinterpret_cast<Timeline*>(base+a.heads);
        const Patch::Row shown{a.shown,a.visible,u32(a.initial)},pass{a.pass,a.carried,u32(a.carry)};
        const auto valid=UINT64_MAX>>(64-a.count);
        const auto* bg=u32(a.background);
        U64 offset=a.values;
        U32 active=0,starts=0,footprint=0;
        U64 instants=0;
        for(U32 m=a.pieces;m;m&=m-1) {
            const U32 pos=m&-m,through=pos|(pos-1);
            TimeBits bits{};
            if(pos&a.occupied) {
                if(a.count>1) {
                    const auto* times=reinterpret_cast<const TimeBits*>(base+a.times);
                    bits=times[std::popcount(a.boundary&through)-1];
                } else {
                    const auto x=std::countr_zero(pos);
                    bits={(u32(a.times)[0]>>x)&1u,(u32(a.times)[1]>>x)&1u};
                }
            }
            const Site s{bits.draw,bits.clear,reinterpret_cast<const U64*>(base+a.runs),base,through};
            const U32 initial=shown.read(pos,a.seed),carry=pass.read(pos,a.seed);
            const U64 candidates=change_times(s.draw,s.clear,a.restore,U64(initial!=carry),U64(valid));
            auto* values=u32(offset);
            values[0]=initial;
            U64 mask=0;
            U32 adjacent=initial;
            for(U64 live=candidates;live;live&=live-1) {
                const auto t=live&-live;
                const auto prev=top(((s.draw&a.keep)|s.clear)&(t-1));
                const U32 b=(s.draw&t)?s.literal(t):!prev?carry:
                      (s.clear&prev)?bg[std::countr_zero(prev)]:s.literal(prev);
                if(adjacent!=b) {mask|=t;values[std::popcount(mask)]=b;}
                adjacent=b;
            }
            if(mask || initial!=a.seed) {
                const U32 next=a.cuts&-(pos<<1);
                lines[std::popcount(starts)]={mask,offset};
                const U32 span=(next&-next)-pos;
                active|=span;starts|=pos;instants|=mask;
                footprint+=std::popcount(span)*std::popcount(mask);
            }
            offset+=(1+std::popcount(candidates))*sizeof(U32);
        }
        *reinterpret_cast<BandRow*>(base+a.receipt)={active,starts,instants,footprint,0};
    }
    template<class Done>
    void expand(Worker& w,RowPool& pool,Arena& scratch,Plane& plane,Interval prefix,U32 seed,Done done) const {
        auto& slab=w.team->pages();
        auto offset=[&](const void* p){return p?byte_offset(slab,p):U64(0);};
        plane.reset();
        U32 rows=0;
        for(U32 y=0;y<side;++y)
            rows+=bool((row[y] && row[y]->mask.occupied) || (prefix.shown && prefix.shown->row[y].mask)
                     || (prefix.carry && prefix.carry->row[y].mask));
        if(!rows) {pool.submit(w,scratch,{},0,0,0,done);return;}
        auto* maps=scratch.array<TimelineMap>(rows);
        Size work=0,n=0;
        for(U32 y=0;y<side;++y) {
            auto shown=prefix.shown?prefix.shown->row[y]:Patch::Row{};
            auto pass=prefix.carry?prefix.carry->row[y]:Patch::Row{};
            const auto* strip=row[y];
            const U32 active=strip?strip->mask.occupied:0;
            const U32 inherited=shown.mask|pass.mask;
            const U32 edges=strip?strip->mask.boundary:0;
            const U32 cuts=edges|shown.edges()|pass.edges();
            const U32 pieces=(active|inherited)&cuts;
            if(!pieces) continue;
            const Columns columns(*this,y,pieces);
            const U32 changes=std::popcount(inherited&pieces)+columns.changes;
            auto* values=plane.reserve(scratch,y,pieces,changes);
            work+=std::popcount(pieces)+changes;
            maps[n++]={active,edges&active,pieces,cuts,
                strip?(strip->temporal?offset(strip->temporal):offset(strip->step)):0,
                strip?offset(strip->runs):0,offset(background),keep,restore,seed,U32(events.size()),
                shown.mask,shown.starts,offset(shown.colour),pass.mask,pass.starts,offset(pass.colour),
                offset(plane.rows[y]),offset(values),offset(&plane.band[y])};
        }
        auto x=borrow(slab,maps,n,sizeof(TimelineMap)/8,8,TILE_I64);
        pool.submit(w,scratch,x,work,n*sizeof(TimelineMap)+work*20,work*24,done);
    }
};

inline std::span<Panel> partition_by_live_bytes(Arena& a,Claims input) {
    // The bit register and working-set budget determine physical splits.
    // A full or oversized claim is always consumed. No release is cut.
    const Size budget=hardware().l1/2;
    auto visit=[&](auto yield) {
        Size n=0;
        for(Size i=0;i<input.size;) {
            Size first=i,bytes=input.data[i++].live_bytes();
            while(i<input.size && i-first<64 && bytes+input.data[i].live_bytes()<=budget)
                bytes+=input.data[i++].live_bytes();
            yield(n++,std::span<const Claim>(input.data+first,i-first));
        }
        return n;
    };
    const auto n=visit([](Size,auto){});
    auto* p=a.array<Panel>(n);
    visit([&](Size j,auto events){p[j].events=events;});
    return {p,n};
}
} // namespace cca::field::program
