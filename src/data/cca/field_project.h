// One candidate interval owns a position in the declared spatial rank.
// Both engines store the same compact result in the producing page.
#pragma once
#include "field_flow.h"

namespace cca::field::program {
struct RankWord:tiles::Sites {
    U8 more[4];
    const U8* payload() const {return reinterpret_cast<const U8*>(this+1);}
    template<class F> inline void channels(F emit) const {
        auto* p=payload();
        for(U32 c=0;c<4;++c) {
            auto m=mask[c];
            if(!m) continue;
            const auto n=Size(std::popcount(m));
            emit(c,m,Bytes{p,n},Bytes{p+n,more[c]});
            p+=n+more[c];
        }
    }
};
struct Result {
    const Byte* bytes;
    U32 tick;
    const RankWord& word() const {return *reinterpret_cast<const RankWord*>(bytes);}
};
struct Neighbourhood;
struct Projected;
struct RankRow {
    Rank interval;
    Neighbourhood* neighbours;
    Projected* owner;
    std::span<Result> results;
    std::span<Result> observed;
};
struct Projected {
    RankRow* row[root_slot+1];
    Arena pages,labels;
    Size fragments;
    Readers users;
    void init() {
        users={fragments,this,[](void* ctx,Worker& w) {
            auto* p=static_cast<Projected*>(ctx);
            p->pages.retire(w.output);
        }};
    }
};

struct Digits:tiles::Sites {
    U8 size[4],extra[4];
    U8 digit[4][16],carry[4][160];
    void begin() {
        std::memset(mask,0,sizeof(mask));
        std::memset(size,0,sizeof(size));
        std::memset(extra,0,sizeof(extra));
    }
    inline void add(U32 x,U32 c,I64 value) {
        if(!value) return;
        const U64 z=((U64(value)<<1)^U64(value>>63))-1;
        mask[c]|=U16(1u<<x);
        digit[c][size[c]++]=U8(std::min<U64>(z,255));
        if(z>=255) extra[c]=U8(number(carry[c]+extra[c],z-255)-carry[c]);
    }

    const Byte* compact(Arena& a) const {
        Size n=0;
        for(U32 c=0;c<4;++c) n+=size[c]+extra[c];
        if(!n) return nullptr;
        return pack(static_cast<Byte*>(a.get(sizeof(RankWord)+n,alignof(RankWord))));
    }
    const Byte* pack(Byte* dst) const {
        if(!(mask[0]|mask[1]|mask[2]|mask[3])) return nullptr;
        auto* out=::new(dst) RankWord;
        auto* p=reinterpret_cast<U8*>(out+1);
        for(U32 c=0;c<4;++c) {
            out->mask[c]=mask[c];out->more[c]=extra[c];
            if(size[c]) {copy_bytes(p,digit[c],size[c]);p+=size[c];}
            if(extra[c]) {copy_bytes(p,carry[c],extra[c]);p+=extra[c];}
        }
        return reinterpret_cast<const Byte*>(out);
    }
    static const Byte* direct(Arena& a,const Pages& slab,const Sample& input) {
        Digits d;
        d.begin();
        auto* v=reinterpret_cast<const Quad*>(slab.data()+(input.source>>16));
        for(U32 m=input.mask();m;m&=m-1) {
            const auto& value=v[input.rank(m&-m)];
            for(U32 c=0;c<4;++c) d.add(std::countr_zero(m),c,value[c]);
        }
        return d.compact(a);
    }
};

// The domain of a row is an interval in the time-sorted, occupied input.
// Every non-diagonal coefficient reads exactly the same points as its
// descendants where their supports overlap. Only the filter changes.
struct Projector {
    Measurement* rows=nullptr;
    Point* points=nullptr;
    Size nr=0,np=0,work=0,capacity=0,packed=0;
    mesh_tile x{},y{};

    void begin(Worker& w,const Geometry& g,std::span<Square*> input,Arena& table) {
        Size targets=0,sources=0;
        for(auto* square:input) {
            auto& out=*square->dest;
            // The lift and contraction may run on different workers.
            // Retain the occupied pages, move the refill cursor to the
            // worker that now owns the remainder of the interval.
            out.pages.enter(w.output);
            out.labels.enter(w.output);
            for(U32 i=0;i<=root_slot;++i) if(auto* rank=out.row[i]) {
                const Geometry::Analysis* last=nullptr;
                Size count=0,direct=0;
                for(auto& sig:square->signals) for(auto& p:sig.rows[i]) {
                    if(!p.mask()) continue;
                    square->tally.changes+=p.channels;
                    if(g.isolated(p.tick)) {++direct;continue;}
                    ++sources;packed+=std::popcount(p.starts);
                    const auto taps=g.incoming[p.tick].size();
                    square->tally.products+=p.channels*taps;
                    work+=4*p.size()*(taps+1);
                    const auto& f=g.analysis[p.tick];
                    count+=Geometry::additional(last,f);
                    last=&f;
                }
                targets+=count;
                square->tally.device.identity_rows+=direct;
                rank->results={out.labels.array<Result>(count+direct),count+direct};
            }
        }
        if(!targets) return;
        // The two disjoint views contain P rows and S sources. No
        // per-edge weights, expanded sparse matrix or ordering pass.
        auto& slab=w.team->pages();
        const auto n=align(sources*sizeof(Point),64)+align(targets*sizeof(Measurement),64);
        auto buf=borrow(slab,table.get(n,64),n,1,1,TILE_U8,target_slab);
        auto [a,rem]=carve(buf,targets,4,8,TILE_I64);
        auto [b,last]=carve(rem,sources,2,8,TILE_I64);
        x=a;y=b;
        rows=row<Measurement>(slab,x,0);
        points=row<Point>(slab,y,0);
    }

    struct Column {
        Projector& op;
        const Geometry& g;
        const Pages& slab;
        Arena& storage;
        Result* out;
        void emit(U32 t,Size first,Size end,U32 mask) {
            // This is the rectangular domain before applying the masks.
            // Only points counted in work participate in the contraction.
            op.capacity+=64*(end-first);
            const auto& f=g.analysis[t];
            // Bias the table origin in element units before adding the
            // observed clock. Only a final in-bounds address is dereferenced.
            const auto at=byte_offset(slab,f.weight)/sizeof(I64)-f.begin;
            auto capacity=sizeof(RankWord)+f.bytes*std::popcount(mask);
            out->bytes=static_cast<Byte*>(storage.get(capacity,alignof(RankWord)));
            out->tick=t;
            op.rows[op.nr++]={U32(first),U32(end-first),at,
                (byte_offset(slab,out->bytes)<<16)|mask,byte_offset(slab,&out->bytes)};
            ++out;
        }
        // All ticks in [first,end) are strictly interior to (lo,hi).
        // Left and right are independent. Their masks are disjoint in
        // time, and union gives the occupied spatial lanes of the pivot.
        U32 contrasts(U32 lo,U32 hi,Size first,Size end) {
            if(first==end) return 0;
            const U32 mid=lo+(hi-lo)/2;
            auto* data=op.points;
            auto* split=std::lower_bound(data+first,data+end,mid,
                [](const Point& p,U32 k){return p.tick<k;});
            const Size at=split-data;
            const bool own=at!=end && split->tick==mid;
            U32 mask=own?U16(split->source):0;
            mask|=contrasts(lo,mid,first,at);
            mask|=contrasts(mid,hi,at+own,end);
            emit(mid,first,end,mask);
            return mask;
        }
        void apply(Size first,Size end) {
            if(first==end) return;
            const bool own=op.points[first].tick==1;
            U32 mask=own?U16(op.points[first].source):0;
            mask|=contrasts(1,g.n,first+own,end);
            emit(1,first,end,mask);
        }
    };

    void collect(Worker& w,const Geometry& g,Square& square,bool observe) {
        auto& slab=w.team->pages();
        auto& out=*square.dest;
        for(U32 i=0;i<=root_slot;++i) {
            auto* rank=out.row[i];
            if(!rank || rank->results.empty()) continue;
            const auto first=np;
            if(observe) {
                Size n=0;
                for(auto& sig:square.signals) for(const auto& p:sig.rows[i]) n+=p.mask()!=0;
                rank->observed={w.output.array<Result>(n),n};
            }
            auto* next=rank->results.data();
            auto* raw=rank->observed.data();
            for(auto& sig:square.signals) for(const auto& p:sig.rows[i]) {
                if(!p.mask()) continue;
                if(g.isolated(p.tick)) {
                    const auto* data=p.starts?Digits::direct(observe?w.output:out.pages,slab,p):
                                     slab.data()+(p.source>>16);
                    *next++={data,p.tick};
                    if(observe) *raw++={data,p.tick};
                } else {
                    if(observe) *raw++={Digits::direct(w.output,slab,p),p.tick};
                    points[np++]=p;
                }
            }
            Column{*this,g,slab,out.pages,next}.apply(first,np);
        }
    }
    // Exact integer lowering over the same two interval views for a host
    // target or a coefficient bound exceeding the signed AIR accumulator.
    static void contract(Worker& w,mesh_tile a,mesh_tile b) {
        auto& slab=w.team->pages();
        const auto m=*row<Measurement>(slab,a,0);
        const auto* points=row<Point>(slab,b,0);
        const auto* weights=reinterpret_cast<const I64*>(slab.data());
        auto value=[&](Point e,U32 bit)->const Quad& {
            auto* p=reinterpret_cast<const Quad*>(slab.data()+(e.source>>16));
            return p[e.rank(bit)];
        };
        Digits digits;
        digits.begin();
        for(U32 bits=U16(m.output);bits;bits&=bits-1) {
            const U32 bit=bits&-bits;
            __int128 sum[4]={};
            for(auto e:std::span(points+m.start,m.count)) if(e.source&bit) {
                const auto& v=value(e,bit);
                for(unsigned c=0;c<4;++c) sum[c]+=__int128(weights[m.weights+e.tick])*v[c];
            }
            for(unsigned c=0;c<4;++c) {
                digits.add(std::countr_zero(bit),c,I64((sum[c]+(__int128(1)<<31))>>32));
            }
        }
        auto** slot=reinterpret_cast<const Byte**>(slab.data()+m.result);
        *slot=digits.pack(reinterpret_cast<Byte*>(slab.data()+(m.output>>16)));
    }
};
} // namespace cca::field::program
