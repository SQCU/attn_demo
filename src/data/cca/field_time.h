// Endomorphisms on sparse displayed and carried patches. The same
// temporal product applies to descriptors and promoted low assignments.
#pragma once
#include "field_indexed.h"
#include "../tile_record.h"
#include "../tile_order.h"

namespace cca::field::program {
using Low=LowPoint;
struct Claim {
    U32 tick,rows;
    Paint* paint;
    U64 index;
    U32 low_bytes,dispose;
    Size live_bytes() const {
        if(!paint) return sizeof(Claim)+low_bytes;
        auto clear=dispose==2;
        auto cells=clear?side*side:paint->counts.sites;
        return sizeof(Claim)+sizeof(U32)*cells;
    }
};
struct Claims {
    Claim* data;
    Size size;
    static void project_carries(const Pages& s,mesh_tile x,mesh_tile,Range rows) {
        const auto& a=*tiles::row<CarryMap>(s,x,0);
        auto* source=reinterpret_cast<Claim*>(s.data()+a.input);
        auto* target=reinterpret_cast<Claim*>(s.data()+(a.output&~U64(1)));
        auto* offsets=reinterpret_cast<Size*>(s.data()+a.offsets);
        for(Size j=rows.lo;j<rows.hi;++j) {
            Size lo=j*32,hi=std::min<Size>(a.count,lo+32);
            Size rank=a.output && a.count>32?offsets[j]:0;
            for(Size i=lo;i<hi;++i) {
                const auto& claim=source[i];
                auto next=i+1<a.count?source[i+1].tick:a.clocks;
                auto inserted=insert_carry(claim.dispose,claim.tick,next);
                if(a.output) {
                    target[i+rank]=claim;
                    if(inserted) target[i+rank+1]={claim.tick+1,0,nullptr,0,0,0};
                }
                rank+=inserted;
            }
            if(!a.output || a.count<=32) offsets[j]=rank;
        }
    }
    // Only ranks of present facts participate. Temporary assignments
    // create one carry in a genuine gap, regardless of the gap's length.
    static void indexed(Worker& w,Arena& a,Arena& retained,Paint* list,U32 clocks,To<Claims> out) {
        Size n=0,possible=0;
        for(auto* p=list;p;p=p->neighbour) {
            ++n;
            possible+=insert_carry(p->source->dispose,p->source->tick,clocks);
        }
        possible=std::min(possible,clocks-n);
        const U32 bits=std::bit_width(clocks-1);
        // A radix pass exchanges two views. Retain exactly the final
        // one when disposal leaves the stream unchanged.
        const bool odd=n>1 && (ceil_div(bits,DigitRun::depth)&1);
        auto* x=(possible || odd?a:retained).array<Claim>(n);
        Size j=0;
        for(auto* p=list;p;p=p->neighbour)
            x[j++]={p->source->tick,p->counts.rows,p,byte_offset(*a.backing(),p->offsets),0,p->source->dispose};
        Order::by_key(w,a,x,n,bits,[=,&a,&retained](Worker& q,Claim* ordered) {
            if(!possible) {out(q,{ordered,n});return;}
            a.enter(q.output);
            const auto& s=q.team->pages();
            const Size groups=ceil_div(n,32);
            auto* offsets=a.array<Size>(groups+1);
            auto* m=a.make<CarryMap>(byte_offset(s,ordered),U64(0),byte_offset(s,offsets),U32(n),clocks);
            auto view=borrow(s,m,1,sizeof(*m)/8,8,TILE_I64);
            view.stride_r=0;view.rows=Slot32(groups);
            auto place=[=,&retained](Worker& u,Size gaps) {
                retained.enter(u.output);
                auto* claims=retained.array<Claim>(n+gaps);
                m->output=byte_offset(u.team->pages(),claims)|1;
                RowPool::offer(u,Kernel::Carry,project_carries,view,n,
                    (2*n+gaps)*sizeof(Claim)+8*groups,8*n,[=](Worker& t){
                        out(t,{claims,n+(groups==1?offsets[0]:gaps)});
                    });
            };
            if(groups==1) {place(q,possible);return;}
            RowPool::offer(q,Kernel::Carry,project_carries,view,n,8*n+8*groups,6*n,
                [=](Worker& t){tiles::ranks(t,groups,offsets,place);});
        },odd && !possible?&retained:nullptr);
    }
    // Row and clock starts come from the same stable rank query used
    // for coefficient records. Each clock owns at most 32 spatial rows.
    static void bind(const Pages& p,mesh_tile x,mesh_tile,Range rows) {
        const auto& m=*tiles::row<ClaimRows>(p,x,0);
        auto address=[&](U64 off){return p.data()+off;};
        auto* lows=reinterpret_cast<const Low*>(address(m.points));
        auto* first=reinterpret_cast<const Size*>(address(m.lines));
        auto* time=reinterpret_cast<const Size*>(address(m.time));
        auto* index=reinterpret_cast<U64*>(address(m.index));
        auto* targets=reinterpret_cast<RowProjection*>(address(m.maps));
        auto* claims=reinterpret_cast<Claim*>(address(m.claims));
        for(Size i=rows.lo;i<rows.hi;++i) {
            const Size lo=time[i],hi=time[i+1];
            U32 mask=0;
            for(Size k=lo;k<hi;++k) {
                const Size j=first[k];
                targets[k]={m.points+j*sizeof(Low),m.words+4*(j+2*k),U32(first[k+1]-j),0};
                mask|=1u<<(lows[j].site>>5);
            }
            for(Size k=lo;k<hi;++k) {
                U32 y=lows[first[k]].site>>5;
                index[lo+std::popcount(mask&((1u<<y)-1))]=targets[k].destination;
            }
            claims[i]={lows[first[lo]].tick,mask,nullptr,m.index+8*lo,U32(sizeof(Low)*(first[hi]-first[lo])),0};
        }
    }
    static void inherited(Worker& w,Arena& a,Arena& retained,Low* lows,Size n,To<Claims> ready) {
        if(!n) {ready(w,{});return;}
        Records::boundaries(w,a,lows,n,nullptr,[=,&a,&retained](Worker& q,Size* first,Size lines){
            a.enter(q.output);
            Records::boundaries(q,a,lows,lines,first,[=,&a,&retained](Worker& r,Size* time,Size ticks) {
                a.enter(r.output);
                const auto& s=r.team->pages();
                retained.enter(r.output);
                auto* claims=retained.array<Claim>(ticks);
                auto* maps=a.array<RowProjection>(lines);
                auto* m=a.make<ClaimRows>(byte_offset(s,lows),byte_offset(s,first),byte_offset(s,time),
                    byte_offset(s,claims),byte_offset(s,a.array<U64>(lines)),
                    byte_offset(s,a.array<U32>(n+lines*2)),byte_offset(s,maps));
                auto x=borrow(s,m,1,sizeof(*m)/8,8,TILE_I64);
                x.rows=Slot32(ticks);x.stride_r=0;
                RowPool::offer(r,Kernel::ClaimRows,bind,x,lines,lines*(sizeof(RowProjection)+28)+48*ticks,
                    12*lines,[=](Worker& u){
                        project_rows<true>(u,maps,lines,n,[=](Worker& v){ready(v,{claims,ticks});});
                    });
            });
        });
    }
};

struct Patch {
    using Row=PatchRow;
    Row row[side];
    static void overlay(const Pages& slab,mesh_tile view,mesh_tile) {
        const auto& a=*tiles::row<BlendMap>(slab,view,0);
        auto* base=slab.data();
        auto load=[&](U64 x)->Row& {return *reinterpret_cast<Row*>(base+x);};
        const auto l=load(a.earlier),r=load(a.later);
        auto& out=load(a.result);
        // A later assignment occludes all interior cuts in the
        // earlier run. At its end the earlier run can resume.
        out.mask=l.mask|r.mask;
        out.starts=r.starts|((l.starts|(r.mask<<1))&l.mask&~r.mask);
        auto* dest=reinterpret_cast<U32*>(base+out.colour);
        for(auto m=out.starts;m;m&=m-1) {
            const auto b=m&-m;
            *dest++=(r.mask&b?r:l).read(base,b,0);
        }
    }
};
struct Interval {
    Patch *shown=nullptr,*carry=nullptr;
    bool present=false;
};
struct ComposeInterval {
    template<class Publish>
    void operator()(Worker& w,Arena& a,Interval left,Interval right,Publish publish) const {
        if(!left.present || !right.present) {publish(w,left.present?left:right);return;}
        auto* prior=left.carry;
        if(!prior) {publish(w,right);return;}
        auto& slab=w.team->pages();
        auto offset=[&](auto* p){return byte_offset(slab,p);};
        Size n=0,work=0;
        auto* maps=a.array<BlendMap>(right.shown==right.carry?side:2*side);
        auto merge=[&](Patch* patch) {
            if(!patch || patch==prior) return prior;
            auto* out=a.array<Patch>(1);
            for(U32 y=0;y<side;++y) {
                auto &l=prior->row[y],&r=patch->row[y],&d=out->row[y];
                if(!r.mask) {d=l;continue;}
                if(!(l.mask&~r.mask)) {d=r;continue;}
                const auto capacity=std::popcount(l.starts|r.starts|((r.mask<<1)&l.mask));
                d.colour=offset(a.array<U32>(capacity));
                maps[n++]={offset(&l),offset(&r),offset(&d)};
                work+=capacity;
            }
            return out;
        };
        auto* show=merge(right.shown);
        auto* pass=right.shown==right.carry?show:merge(right.carry);
        auto send=[=](Worker& q){publish(q,Interval{show,pass,true});};
        if(!n) {send(w);return;}
        auto x=borrow(slab,maps,n,sizeof(BlendMap)/8,8,TILE_I64);
        RowPool::offer(w,Kernel::Overlay,Patch::overlay,x,work,n*(sizeof(BlendMap)+48)+work*8,work*10,send);
    }
};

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
    U64 keep=0,restore=0,independent=0;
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
    template<class Done> void bind(Worker& w,Owner owner,const Geometry& g,U32 bg,Done done) {
        auto& slab=w.team->pages();
        auto* epochs=pages.array<Epoch>(events.size());
        U32 occupied=0;
        for(Size t=0;t<events.size();++t) {
            const auto& e=events[t];
            const auto bit=U64(1)<<t;
            if(g.isolated(e.tick)) independent|=bit;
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
            maps[k]={byte_offset(slab,epochs),byte_offset(slab,steps),byte_offset(slab,runs),
                       byte_offset(slab,&stripe->mask),m&-m,Slot16(events.size()),Slot16(k)};
            ++k;++stripe;steps+=events.size();runs+=events.size();
        }
        auto x=borrow(slab,maps,n,sizeof(StripMap)/8,8,TILE_I64);
        RowPool::offer(w,Kernel::Bind,bind_strip,x,lanes,
            n*(sizeof(StripMap)+8)+lanes*(sizeof(Epoch)+16+sizeof(Step)+sizeof(U64)),12*lanes,done,nullptr,2*events.size());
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
    U32 changes(U32 y,U32 pieces) const {
        auto* s=row[y];
        if(!s) return 0;
        U32 amount=0;
        for(Size j=0;j<events.size();++j) {
            const auto [a,b]=s->step[j];
            amount+=std::popcount(a&pieces);
            if(j+1<events.size()) amount+=std::popcount(pieces&(b|((restore>>j)&1?a:0)));
        }
        return amount;
    }
    static U64 top(U64 m) {return std::bit_floor(m);}
    void release_inputs(Worker& w) const {
        for(auto& e:events) if(e.paint) {
            auto* s=e.paint->owner;
            w.arrived(s->readers,[s](Worker& r){s->pages.retire(r.output);});
        }
    }
    template<class Send> void summarize(Worker& w,Owner owner,const Geometry& g,U32 bg,bool successor,Send send) {
        pages.enter(w.output);
        bind(w,owner,g,bg,[this,successor,send](Worker& q){
            pages.enter(q.output);
            project(q,successor,send);
        });
    }
    template<class Send> void project(Worker& w,bool successor,Send send) {
        auto ready=[this,successor,send](Worker& r) {
            pages.enter(r.output);
            conclude(r,successor,send);
        };
        U32 n=0;
        if(events.size()>1) for(auto* p:row) n+=p && p->mask.occupied;
        // One time step already *is* the temporal address bit. It has no
        // inner dimension to contract or additional incidence data to own.
        if(!n) {ready(w);return;}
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
        RowPool::offer(w,Kernel::Incidence,transpose,x,lanes,bytes,4*lanes,ready,nullptr,work*width);
    }
    static Site event_site(const TimeView& a,const Byte* base,U32 pos) {
        const U32 through=pos|(pos-1);
        TimeBits bits{};
        if(pos&a.occupied) {
            if(a.count>1) {
                const auto* times=reinterpret_cast<const TimeBits*>(base+a.times);
                bits=times[std::popcount(a.boundary&through)-1];
            } else {
                const auto x=std::countr_zero(pos);
                const auto& step=*reinterpret_cast<const Step*>(base+a.times);
                bits={(step.draw>>x)&1u,(step.clear>>x)&1u};
            }
        }
        return {bits.draw,bits.clear,reinterpret_cast<const U64*>(base+a.runs),base,through};
    }
    static void endpoint(const Pages& slab,mesh_tile view,mesh_tile) {
        const auto& item=*tiles::row<EndpointMap>(slab,view,0);
        const auto& a=item.view;
        auto* base=slab.data();
        const auto* bg=reinterpret_cast<const U32*>(base+a.background);
        const auto final=U64(1)<<(a.count-1);
        auto write=[&](U64 off,U32 pos,U32 span,U32 value) {
            auto& o=*reinterpret_cast<PatchRow*>(base+off);
            reinterpret_cast<U32*>(base+o.colour)[std::popcount(o.starts)]=value;
            o.mask|=span;o.starts|=pos;
        };
        for(auto m=a.pieces;m;m&=m-1) {
            const U32 b=m&-m,next=a.cuts&-(b<<1),span=(next&-next)-b;
            auto s=event_site(a,base,b);
            auto assigned=(s.draw&a.keep)|s.clear;
            auto value=[&](U64 bit) {return s.clear&bit?bg[std::countr_zero(bit)]:s.literal(bit);};
            if(auto last=top(assigned)) write(item.carry,b,span,value(last));
            if(!item.shown) continue;
            if(s.draw&final) write(item.shown,b,span,s.literal(final));
            else if(auto prev=top(assigned&(final-1))) write(item.shown,b,span,value(prev));
        }
    }
    template<class Send> void conclude(Worker& w,bool successor,Send send) {
        // An exclusive prefix has no consumer of the terminal patch.
        if(!successor) {send(w,Interval{});return;}
        auto& slab=w.team->pages();
        auto offset=[&](auto* p){return byte_offset(slab,p);};
        auto* end=pages.make<Patch>();
        const bool keeps=(keep>>(events.size()-1))&1;
        auto* visible=keeps?end:pages.make<Patch>();
        auto* maps=pages.array<EndpointMap>(side);
        Size n=0,work=0;
        for(U32 y=0;y<side;++y) if(auto* s=row[y]) {
            const auto occupied=s->mask.occupied,cuts=s->mask.boundary,pieces=occupied&cuts;
            if(!pieces) continue;
            const auto k=std::popcount(pieces);
            end->row[y].colour=offset(pages.array<U32>(k));
            if(!keeps) visible->row[y].colour=offset(pages.array<U32>(k));
            maps[n++]={{occupied,pieces,pieces,cuts,s->temporal?offset(s->temporal):offset(s->step),
                offset(s->runs),offset(background),keep,restore,0,U32(events.size())},
                offset(&end->row[y]),keeps?0:offset(&visible->row[y])};
            work+=k;
        }
        auto done=[=](Worker& q){send(q,Interval{visible,end,true});};
        if(!n) {done(w);return;}
        auto x=borrow(slab,maps,n,sizeof(EndpointMap)/8,8,TILE_I64);
        RowPool::offer(w,Kernel::Endpoint,endpoint,x,work,sizeof(EndpointMap)*n+40*work,work*20,done);
    }
    static void emit_row(const Pages& slab,mesh_tile view,mesh_tile) {
        const auto& a=*tiles::row<TimelineMap>(slab,view,0);
        auto* base=slab.data();
        auto u32=[&](U64 off){return reinterpret_cast<U32*>(base+off);};
        auto* lines=reinterpret_cast<Timeline*>(base+a.heads);
        const Patch::Row shown{a.shown,a.visible,a.initial},pass{a.pass,a.carried,a.carry};
        const auto valid=UINT64_MAX>>(64-a.count);
        const auto* bg=u32(a.background);
        U64 offset=a.values;
        U32 active=0,starts=0,footprint=0;
        U64 instants=0;
        for(U32 m=a.pieces;m;m&=m-1) {
            const U32 pos=m&-m;
            const auto s=event_site(a,base,pos);
            const U32 initial=shown.read(base,pos,a.seed),carry=pass.read(base,pos,a.seed);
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
    void expand(Worker& w,Arena& scratch,Plane& plane,Interval prefix,U32 seed,Done done) const {
        auto& slab=w.team->pages();
        auto offset=[&](const void* p){return p?byte_offset(slab,p):U64(0);};
        plane.reset();
        U32 rows=0;
        for(U32 y=0;y<side;++y)
            rows+=bool((row[y] && row[y]->mask.occupied) || (prefix.shown && prefix.shown->row[y].mask)
                     || (prefix.carry && prefix.carry->row[y].mask));
        if(!rows) {done(w);return;}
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
            const U32 changes=std::popcount(inherited&pieces)+this->changes(y,pieces);
            auto* values=plane.reserve(scratch,y,pieces,changes);
            work+=std::popcount(pieces)+changes;
            maps[n++]={{active,edges&active,pieces,cuts,
                strip?(strip->temporal?offset(strip->temporal):offset(strip->step)):0,
                strip?offset(strip->runs):0,offset(background),keep,restore,seed,U32(events.size())},
                shown.mask,shown.starts,shown.colour,pass.mask,pass.starts,pass.colour,
                offset(plane.rows[y]),offset(values),offset(&plane.band[y])};
        }
        auto x=borrow(slab,maps,n,sizeof(TimelineMap)/8,8,TILE_I64);
        RowPool::offer(w,Kernel::Timeline,emit_row,x,work,n*sizeof(TimelineMap)+work*20,work*24,done);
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
