// Endomorphisms on sparse displayed and carried patches. The same
// temporal product applies to descriptors and promoted low assignments.
#pragma once
#include "field_indexed.h"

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
        U32 mask;
        U32* colour;
        U32 read(U32 bit,U32 seed) const {
            return mask&bit?colour[std::popcount(mask&(bit-1))]:seed;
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
            auto* dest=a.array<U32>(std::popcount(m));
            result->row[y]={m,dest};
            for(auto bits=m;bits;bits&=bits-1) {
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
    U32 initial;
    U32* value;
    // This is a rank query, independent of the order of evaluation.
    std::pair<U32,U32> pair(U64 bit) const {
        const auto i=std::popcount(mask&(bit-1));
        U32 prior=i?value[i-1]:initial;
        return {prior,(mask&bit)?value[i]:prior};
    }
};
struct Plane {
    U32 active[side];
    Timeline* rows[side];
    void reset() {std::fill_n(active,side,0);}
    Timeline read(U32 x,U32 y,U32 seed) const {
        return active[y]&(1u<<x)?rows[y][x]:Timeline{0,seed,nullptr};
    }
    void set(Arena& a,U32 x,U32 y,Timeline v) {
        if(!active[y]) rows[y]=a.array<Timeline>(side);
        active[y]|=1u<<x;
        rows[y][x]=v;
    }
};

// A panel contains at most the number of bits in a register. Its local
// scan is a bit predecessor operation. There is no time recurrence.
struct Panel {
    struct Site {
        U64 draw,clear;
        U32* colour;
        U32 literal(U64 bit) const {return colour[std::popcount(draw&(bit-1))];}
    };
    Arena pages;
    std::span<const Claim> events;
    Site* row[side];
    U32 active[side];
    U32 background[64];
    U64 keep=0,restore=0;
    U64 painted=0,restored=0;

    Site& touch(U32 x,U32 y) {
        auto& m=active[y];
        if(!m) row[y]=pages.array<Site>(side);
        if(!(m&(1u<<x))) {row[y][x]={};m|=1u<<x;}
        return row[y][x];
    }
    static U64 top(U64 m) {return std::bit_floor(m);}
    U32 assignment(const Site& p,U64 bit) const {
        return p.clear&bit?background[std::countr_zero(bit)]:p.literal(bit);
    }
    U64 assignments(const Site& p) const {return (p.draw&keep)|p.clear;}
    U32 display(const Site& p,U64 bit,U32 carry) const {
        if(p.draw&bit) return p.literal(bit);
        const U64 prev=top(assignments(p)&(bit-1));
        return prev?assignment(p,prev):carry;
    }
    template<class Draw> static void draws(const Claim& e,Draw send) {
        if(const auto* p=e.paint) {
            for(auto* b=p->first;b;b=b->next) {
                if(b->next) prefetch(b->next);
                for(U32 i=0;i<b->used;++i) {
                    auto z=b->data[i];
                    send(z&31,(z>>10)&31,1+((z>>5)&31),p->source->colors[z>>15]);
                }
            }
        } else for(auto low:e.promoted) send(low.site%side,low.site/side,1,low.colour);
    }
    Interval summarize(Worker& w,Owner owner,U32 bg) {
        pages.enter(w.output);
        std::fill_n(active,side,0);
        // All time bits may be assigned in any order. Plane storage
        // contains only touched sites and values under present paint.
        for(Size t=0;t<events.size();++t) {
            const auto& e=events[t];
            const auto bit=U64(1)<<t;
            const auto* f=e.paint?e.paint->source:nullptr;
            if(f && f->dispose==2) {
                auto l=std::max(owner.left(),f->x)-owner.left();
                auto r=std::min(owner.left()+side,f->right)-owner.left();
                background[t]=f->outside(bg);
                for(auto y=std::max(owner.top(),f->y);y<std::min(owner.top()+side,f->bottom);++y) {
                    for(auto x=l;x<r;++x) touch(x,y-owner.top()).clear|=bit;
                    restored+=r-l;
                }
            } else if(f && f->dispose==3) restore|=bit;
            else keep|=bit;
            draws(e,[&](U32 i,U32 y,U32 n,U32) {
                if(f) painted+=n;
                if(restore&bit) restored+=n;
                for(auto x=i;x<i+n;++x) touch(x,y).draw|=bit;
            });
        }
        for(U32 y=0;y<side;++y) for(auto m=active[y];m;m&=m-1) {
            auto& p=row[y][std::countr_zero(m)];
            p.colour=pages.array<U32>(std::popcount(p.draw));
        }
        for(Size t=0;t<events.size();++t) {
            auto& e=events[t];
            const auto bit=U64(1)<<t;
            draws(e,[&](U32 i,U32 y,U32 n,U32 colour) {
                for(auto x=i;x<i+n;++x) {
                    auto& p=row[y][x];
                    p.colour[std::popcount(p.draw&(bit-1))]=colour;
                }
            });
            if(e.paint) {
                auto* s=e.paint->owner;
                w.arrived(s->readers,[s](Worker& r){s->pages.retire(r.output);});
            }
        }
        auto* end=pages.make<Patch>();
        const auto final=U64(1)<<(events.size()-1);
        // Whether the two conclusions may share one row follows from
        // the mode, never from a comparison of payload bytes.
        const bool keeps=(keep&final)!=0;
        auto* visible=keeps?end:pages.make<Patch>();
        for(U32 y=0;y<side;++y) if(active[y]) {
            U32 shown[side],carried[side],s=0,c=0,sm=0,cm=0;
            for(auto m=active[y];m;m&=m-1) {
                auto& p=row[y][std::countr_zero(m)];
                auto last=top(assignments(p));
                if(last) {carried[c++]=assignment(p,last);cm|=m&-m;}
                if(keeps) continue;
                if(p.draw&final) {shown[s++]=p.literal(final);sm|=m&-m;}
                else if(auto prev=top(assignments(p)&(final-1))) {
                    shown[s++]=assignment(p,prev);sm|=m&-m;
                }
            }
            auto save=[&](Patch* q,U32 mask,U32 n,U32* src) {
                if(!n) return;
                auto* dst=pages.array<U32>(n);
                std::copy_n(src,n,dst);q->row[y]={mask,dst};
            };
            save(end,cm,c,carried);
            if(!keeps) save(visible,sm,s,shown);
        }
        return {visible,end,true};
    }
    void expand(Arena& scratch,Plane& plane,Interval prefix,U32 seed) const {
        plane.reset();
        const auto valid=UINT64_MAX>>(64-events.size());
        for(U32 y=0;y<side;++y) {
            auto shown=prefix.shown?prefix.shown->row[y]:Patch::Row{};
            auto pass=prefix.carry?prefix.carry->row[y]:Patch::Row{};
            for(U32 m=active[y]|shown.mask|pass.mask;m;m&=m-1) {
                U32 x=std::countr_zero(m),pos=1u<<x;
                auto s=active[y]&pos?row[y][x]:Site{};
                const U32 initial=shown.read(pos,seed),carry=pass.read(pos,seed);
                U64 candidates=(s.draw|((s.clear|(s.draw&restore))<<1)|U64(initial!=carry))&valid;
                Timeline line{0,initial,scratch.array<U32>(std::popcount(candidates))};
                U32 n=0;
                for(U64 live=candidates;live;live&=live-1) {
                    const auto t=live&-live;
                    const auto a=t==1?initial:display(s,t>>1,carry);
                    const auto b=display(s,t,carry);
                    if(a!=b) {line.mask|=t;line.value[n++]=b;}
                }
                if(line.mask || initial!=seed) plane.set(scratch,x,y,line);
            }
        }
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
