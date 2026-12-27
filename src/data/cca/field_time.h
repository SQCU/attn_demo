// Endomorphisms on sparse displayed and carried patches. The same
// temporal product applies to descriptors and promoted low assignments.
#pragma once
#include "field_indexed.h"
#include "../tile_cohort.h"

namespace cca::field::program {
struct Low {U32 tick,site,colour;};
struct Claim {
    U32 tick;
    Paint* paint;
    std::span<const Low> promoted;
    Size live_bytes() const {
        if(!paint) return sizeof(Claim)+promoted.size_bytes();
        auto clear=paint->source->dispose==2;
        auto cells=clear?side*side:paint->octets;
        return sizeof(Claim)+sizeof(U32)*cells;
    }
};
struct Claims {
    Claim* data;
    Size size;
    // Only ranks of present facts participate. An index is never
    // allocated for every owner-clock pair.
    template<class T> static void order(Arena& a,T* src,Size n) {
        U32 bits=0;
        for(Size i=1;i<n;++i) bits|=src[0].tick^src[i].tick;
        if(!bits) return;
        const auto before=a.mark();
        T* tmp=a.array<T>(n);
        auto* from=src;
        for(unsigned sh=0;sh<32;sh+=8) {
            if(!((bits>>sh)&255)) continue;
            Size pos[256]{};
            for(Size i=0;i<n;++i) ++pos[(from[i].tick>>sh)&255];
            Size used=0;
            for(auto& b:pos) {Size old=b;b=used;used+=old;}
            T* to=from==src?tmp:src;
            for(Size i=0;i<n;++i) to[pos[(from[i].tick>>sh)&255]++]=from[i];
            from=to;
        }
        if(from!=src) std::copy_n(from,n,src);
        a.restore(before);
    }
    static Claims indexed(Arena& a,Paint* list,U32 clocks) {
        Size n=0;
        for(auto* p=list;p;p=p->neighbour) ++n;
        auto* x=a.array<Claim>(std::max(Size(1),2*n));
        Size j=0;
        for(auto* p=list;p;p=p->neighbour) x[j++]={p->source->tick,p,{}};
        order(a,x,n);
        // An unpainted clock immediately after a temporary display is
        // the first observation of its carry. Longer gaps are inherited.
        Size end=2*n;
        U32 next=clocks;
        while(j) {
            const auto claim=x[--j];
            auto mode=claim.paint->source->dispose;
            if((mode==2 || mode==3) && claim.tick+1<next)
                x[--end]={claim.tick+1,nullptr,{}};
            x[--end]=claim;
            next=claim.tick;
        }
        return {x+end,2*n-end};
    }
    static Claims inherited(Arena& a,Low* lows,Size n) {
        order(a,lows,n);
        auto* x=a.array<Claim>(n);
        Size j=0;
        for(Size i=0;i<n;) {
            auto first=i++;
            while(i<n && lows[i].tick==lows[first].tick) ++i;
            x[j++]={lows[first].tick,nullptr,{lows+first,i-first}};
        }
        return {x,j};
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
    U32 active[side],starts[side];
    Timeline* rows[side];
    void reset() {
        std::fill_n(active,side,0);
        std::fill_n(starts,side,0);
    }
    U32 edges(U32 y) const {
        return starts[y]|((active[y]<<1)&~active[y]);
    }
    // Adjacent columns share a rank. The right column increments it
    // exactly when it introduces a new run. Only addresses move.
    struct Pair {const Timeline *l,*r;};
    Pair pair(U32 i,U32 y,U32 width,const Timeline* empty) const {
        const U32 a=1u<<i,b=a<<(i+1<width);
        const U32 j=std::popcount(starts[y]&(a|(a-1)));
        const U32 k=j+U32(b!=a && (starts[y]&b));
        return {active[y]&a?rows[y]+(j-1):empty,
                active[y]&b?rows[y]+(k-1):empty};
    }
    U32* reserve(Arena& a,U32 y,U32 pieces,U32 changes) {
        const U32 n=std::popcount(pieces);
        auto* mem=a.get(n*sizeof(Timeline)+(n+changes)*sizeof(U32),alignof(Timeline));
        auto* line=::new(mem) Timeline[n];
        rows[y]=line;
        return ::new(line+n) U32[n+changes];
    }
    void put(U32 y,U32 span,Timeline v) {
        rows[y][std::popcount(starts[y])]=v;
        starts[y]|=span&-span;
        active[y]|=span;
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
        U32 occupied,boundary;
        TimeBits* temporal=nullptr;
        void attach(const Pages& slab,Size t,U32 mask,const U32* words) {
            occupied|=mask;
            boundary|=words[0]|((mask<<1)&~mask);
            step[t].draw=mask;
            runs[t]=byte_offset(slab,words);
        }
        U32 span(U32 i,U32 n) {
            const U32 end=(1u<<((i+n)&31))*U32(i+n!=side);
            const U32 mask=end-(1u<<i);
            occupied|=mask;
            boundary|=end|(1u<<i);
            return mask;
        }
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

    void bind(Owner owner) {
        U32 occupied=0;
        for(auto& e:events) {
            if(auto* p=e.paint) {
                occupied|=p->occupied;
                if(p->source->dispose!=2) continue;
                auto* f=p->source;
                U32 lo=std::max(owner.top(),f->y)-owner.top();
                U32 hi=std::min(owner.top()+side,f->bottom)-owner.top();
                occupied|=U32((U64(1)<<hi)-(U64(1)<<lo));
            } else for(auto low:e.promoted) occupied|=1u<<(low.site/side);
        }
        std::fill_n(row,side,nullptr);
        if(!occupied) return;
        const auto n=std::popcount(occupied);
        const auto lanes=n*events.size();
        auto* mem=pages.get(n*sizeof(Strip)+lanes*(sizeof(Step)+sizeof(U64)),alignof(Strip));
        auto* stripe=::new(mem) Strip[n];
        auto* steps=::new(stripe+n) Step[lanes]{};
        auto* runs=::new(steps+lanes) U64[lanes];
        for(auto m=occupied;m;m&=m-1) {
            auto y=std::countr_zero(m);
            row[y]=stripe;
            *stripe++={steps,runs,0,0};
            steps+=events.size();runs+=events.size();
        }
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
            if(!strip || !((strip->occupied>>x)&1)) return {0,0,nullptr,base,through};
            const auto a=strip->step[0];
            auto m=strip->temporal?
                strip->temporal[std::popcount(strip->boundary&strip->occupied&through)-1]:
                TimeBits{(a.draw>>x)&1u,(a.clear>>x)&1u};
            return {m.draw,m.clear,strip->runs,base,through};
        }
    };
    static U64 top(U64 m) {return std::bit_floor(m);}
    U32 assignment(const Site& p,U64 bit) const {
        return p.clear&bit?background[std::countr_zero(bit)]:p.literal(bit);
    }
    U64 assignments(const Site& p) const {return (p.draw&keep)|p.clear;}
    void attach(Size t,const Claim& e) {
        if(auto* p=e.paint) {
            painted+=p->octets;
            if(restore&(U64(1)<<t)) restored+=p->octets;
            for(auto* b=p->first;b;b=b->next) row[b->y]->attach(*pages.backing(),t,b->draw,b->words());
            return;
        }
        // Promotions arrive in reverse spatial rank. A promoted cell
        // already names its exact one-column domain.
        const auto a=e.promoted;
        for(Size i=a.size();i;) {
            auto y=a[i-1].site/side;
            Size end=i;
            U32 mask=0;
            do {mask|=U32(1)<<(a[--i].site%side);} while(i && a[i-1].site/side==y);
            auto* words=pages.array<U32>(end-i+1);
            words[0]=mask;
            for(auto j=end;j>i;--j) words[1+end-j]=a[j-1].colour;
            row[y]->attach(*pages.backing(),t,mask,words);
        }
    }
    void release_inputs(Worker& w) const {
        for(auto& e:events) if(e.paint) {
            auto* s=e.paint->owner;
            w.arrived(s->readers,[s](Worker& r){s->pages.retire(r.output);});
        }
    }
    template<class Send> void summarize(Worker& w,RowPool& pool,Owner owner,U32 bg,bool successor,Send send) {
        pages.enter(w.output);
        bind(owner);
        for(Size t=0;t<events.size();++t) {
            const auto& e=events[t];
            const auto bit=U64(1)<<t;
            const auto* f=e.paint?e.paint->source:nullptr;
            if(f && f->dispose==2) {
                auto l=std::max(owner.left(),f->x)-owner.left();
                auto r=std::min(owner.left()+side,f->right)-owner.left();
                background[t]=f->outside(bg);
                for(auto y=std::max(owner.top(),f->y);y<std::min(owner.top()+side,f->bottom);++y) {
                    auto& strip=*row[y-owner.top()];
                    strip.step[t].clear|=strip.span(l,r-l);
                    restored+=r-l;
                }
            } else if(f && f->dispose==3) restore|=bit;
            else keep|=bit;
            attach(t,e);
        }
        auto ready=[this,successor,send](Worker& r) {
            pages.enter(r.output);
            send(r,conclude(successor));
        };
        U32 n=0;
        if(events.size()>1) for(auto* p:row) n+=p && p->occupied;
        // One time step already *is* the temporal address bit. It has no
        // inner dimension to contract or additional incidence data to own.
        if(!n) {pool.submit(w,pages,{},0,0,0,ready);return;}
        auto& slab=w.team->pages();
        auto* tasks=pages.array<Incidence>(n);
        Size work=0,i=0;
        for(auto* p:row) if(p && p->occupied) {
            const auto starts=p->boundary&p->occupied;
            const auto k=std::popcount(starts);
            p->temporal=pages.array<TimeBits>(k);
            tasks[i++]={byte_offset(slab,p->step),byte_offset(slab,p->temporal),starts,U32(events.size())};
            work+=k;
        }
        const auto x=borrow(slab,tasks,n,3,8,TILE_I64);
        const Size bytes=n*(sizeof(Incidence)+events.size()*sizeof(Step))+work*sizeof(TimeBits);
        work*=events.size();
        pool.submit(w,pages,x,work,bytes,4*work,ready);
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
            const U32 cuts=row[y]->boundary;
            const Columns columns(*this,y,cuts&row[y]->occupied);
            for(auto m=cuts&row[y]->occupied;m;m&=m-1) {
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
        U32 active=0,starts=0;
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
                active|=(next&-next)-pos;starts|=pos;
            }
            offset+=(1+std::popcount(candidates))*sizeof(U32);
        }
        *u32(a.active)=active;
        *u32(a.starts)=starts;
    }
    template<class Done>
    void expand(Worker& w,RowPool& pool,Arena& scratch,Plane& plane,Interval prefix,U32 seed,Done done) const {
        auto& slab=w.team->pages();
        auto offset=[&](const void* p){return p?byte_offset(slab,p):U64(0);};
        plane.reset();
        U32 rows=0;
        for(U32 y=0;y<side;++y)
            rows+=bool((row[y] && row[y]->occupied) || (prefix.shown && prefix.shown->row[y].mask)
                     || (prefix.carry && prefix.carry->row[y].mask));
        if(!rows) {pool.submit(w,scratch,{},0,0,0,done);return;}
        auto* maps=scratch.array<TimelineMap>(rows);
        Size work=0,n=0;
        for(U32 y=0;y<side;++y) {
            auto shown=prefix.shown?prefix.shown->row[y]:Patch::Row{};
            auto pass=prefix.carry?prefix.carry->row[y]:Patch::Row{};
            const auto* strip=row[y];
            const U32 active=strip?strip->occupied:0;
            const U32 inherited=shown.mask|pass.mask;
            const U32 edges=strip?strip->boundary:0;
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
                offset(plane.rows[y]),offset(values),offset(&plane.active[y]),offset(&plane.starts[y])};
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
