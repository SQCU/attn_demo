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
    static const Byte* direct(Arena& a,const Sample& input) {
        Digits d;
        d.begin();
        auto* v=input.values;
        for(U32 m=input.mask;m;m&=m-1,++v)
            for(U32 c=0;c<4;++c) d.add(std::countr_zero(m),c,(*v)[c]);
        return d.compact(a);
    }
};

// One sparse matrix for a set of independent spatial owners. The lanes
// of both the identity and the weighted columns refer to the original
// occupied bytes. Reordering a row never copies a channel value.
struct Projector {
    struct Term {U32 tick; U16 mask; const Sample* sample; I64 weight;};
    Measurement* rows=nullptr;
    Incidence* edges=nullptr;
    Size nr=0,ne=0,work=0;
    mesh_tile x{},y{};

    static U64 location(const Pages& p,const Sample& s) {
        return (byte_offset(p,s.values)<<16)|s.mask;
    }
    static void count(const Geometry& g,Square& a,Size& rows,Size& terms) {
        for(auto& signal:a.signals) signal.each([&](Sample& s){
            s.count();
            a.tally.changes+=s.channels;
            const Size n=g.incoming[s.tick].size();
            rows+=n;
            terms+=n;
            a.tally.products+=s.channels*n;
        });
    }
    void begin(Worker& w,const Geometry& g,std::span<Square*> input,Arena& table) {
        Size signals=0,taps=0;
        for(auto* s:input) count(g,*s,signals,taps);
        auto& slab=w.team->pages();
        // A contraction row needs at least one non-diagonal term.
        // Pure diagonal observations are already complete.
        auto bytes=align(taps*sizeof(Incidence),64)+align(signals*sizeof(Measurement),64);
        if(!bytes) return;
        auto* mem=table.get(bytes,64);
        auto buf=borrow(slab,mem,bytes,1,1,TILE_U8,target_slab);
        auto [a,rem]=carve(buf,signals,4,8,TILE_I64);
        auto [b,last]=carve(rem,taps,2,8,TILE_I64);
        x=a;y=b;
        rows=row<Measurement>(slab,x,0);
        edges=row<Incidence>(slab,y,0);
    }
    void collect(Worker& w,const Geometry& g,Square& square,bool observe) {
        auto& slab=w.team->pages();
        auto& out=*square.dest;
        out.pages.enter(w.output);out.labels.enter(w.output);
        auto& tmp=w.temporary;
        for(U32 ordinal=0;ordinal<=root_slot;++ordinal) {
            auto* rank=out.row[ordinal];
            if(!rank) continue;
            Size n=0,k=0;
            for(auto& signal:square.signals) for(auto& s:signal.rows[ordinal]) {
                ++n;k+=g.incoming[s.tick].size();
            }
            if(!n) continue;
            auto mark=tmp.mark();
            auto* term=tmp.array<Term>(k+n);
            if(observe) rank->observed={w.output.array<Result>(n),n};
            Size next=0,observed=0;
            for(auto& signal:square.signals) for(auto& s:signal.rows[ordinal]) {
                if(observe) rank->observed[observed++]={Digits::direct(w.output,s),s.tick};
                term[next++]={s.tick?g.position[s.tick]+1:0,s.mask,&s,0};
                for(auto e:g.incoming[s.tick])
                    term[next++]={e.target+1,s.mask,&s,e.weight};
            }
            Claims::order(tmp,term,next);
            Size targets=1;
            for(Size i=1;i<next;++i) targets+=term[i].tick!=term[i-1].tick;
            auto* dest=out.labels.array<Result>(targets);
            rank->results={dest,targets};
            for(Size i=0;i<next;) {
                const auto p=term[i].tick;
                const auto start=ne;
                U32 mask=0;
                const Sample* own=nullptr;
                do {
                    const auto& e=term[i++];
                    mask|=e.mask;
                    if(e.weight) {
                        edges[ne++]={e.weight,location(slab,*e.sample)};
                        work+=4*e.sample->size();
                    } else own=e.sample;
                } while(i<next && term[i].tick==p);
                dest->tick=p?g.pivot[p-1].tick:0;
                if(ne==start) dest->bytes=Digits::direct(out.pages,*own);
                else {
                    // Only touched sites need space for a digit and
                    // at most five base-128 bytes per signed channel.
                    const auto cap=sizeof(RankWord)+(g.wide?44:24)*std::popcount(mask);
                    dest->bytes=static_cast<const Byte*>(out.pages.get(cap,alignof(RankWord)));
                    rows[nr++]={U32(start),U32(ne-start),own?location(slab,*own):0,
                        (byte_offset(slab,dest->bytes)<<16)|mask,byte_offset(slab,&dest->bytes)};
                }
                ++dest;
            }
            tmp.restore(mark);
        }
    }
    // Exact integer lowering over the same two CSR views for a host
    // target or a coefficient bound exceeding the signed AIR accumulator.
    static void contract(Worker& w,mesh_tile a,mesh_tile b) {
        auto& slab=w.team->pages();
        const auto m=*row<Measurement>(slab,a,0);
        const auto* links=row<Incidence>(slab,b,0);
        auto value=[&](U64 at,U32 bit)->const Quad& {
            auto* p=reinterpret_cast<const Quad*>(slab.data()+(at>>16));
            return p[std::popcount(U32(at)&(bit-1))];
        };
        Digits digits;
        digits.begin();
        for(U32 bits=U16(m.output);bits;bits&=bits-1) {
            const U32 bit=bits&-bits;
            __int128 sum[4]={};
            for(auto e:std::span(links+m.start,m.count)) if(e.source&bit) {
                const auto& v=value(e.source,bit);
                for(unsigned c=0;c<4;++c) sum[c]+=__int128(e.weight)*v[c];
            }
            for(unsigned c=0;c<4;++c) {
                auto p=m.own&bit?value(m.own,bit)[c]:0;
                digits.add(std::countr_zero(bit),c,I64((sum[c]+(__int128(1)<<31))>>32)+p);
            }
        }
        auto** slot=reinterpret_cast<const Byte**>(slab.data()+m.result);
        *slot=digits.pack(reinterpret_cast<Byte*>(slab.data()+(m.output>>16)));
    }
};
} // namespace cca::field::program
