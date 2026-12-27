// One candidate interval owns a position in the declared spatial rank.
// Both engines store the same compact result in the producing page.
#pragma once
#include "field_flow.h"

namespace cca::field::program {
struct RankWord:tiles::RankHeader {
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
    std::span<ResultCell> results;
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

// Each nonempty support is a contiguous range of the observed ticks.
// Its first tick owns the coefficient. All three runners use the same
// sparse spans, parent links, weights and ranked destinations.
struct Projector {
    struct Part {Square* owner;RankRow* rank;};
    Measurement* rows=nullptr;
    Point* points=nullptr;
    ClockRow* clocks=nullptr;
    Part* part=nullptr;
    Size nc=0,nr=0,np=0;
    mesh_tile x{},y{};

    static void fold(const Pages& slab,mesh_tile view,mesh_tile) {
        auto& a=*row<ClockRow>(slab,view,0);
        const auto* src=reinterpret_cast<const SampleRun*>(slab.data()+a.runs);
        const auto* filters=reinterpret_cast<const FilterSpan*>(slab.data()+a.filters);
        auto* points=reinterpret_cast<Point*>(slab.data()+a.points)+a.first;
        U32 previous=no_clock;
        Size ns=0,nd=0,nr=0,changes=0,terms=0,ops=0,packed=0;
        for(auto run:std::span(src,a.parts)) {
            const auto* from=reinterpret_cast<const Point*>(slab.data()+run.points);
            for(auto p:std::span(from,run.count)) {
                if(!p.mask()) continue;
                changes+=p.channels;
                if(!p.starts) {
                    p.channels=0;
                    points[a.bound-1-nd++]=p;
                    continue;
                }
                auto taps=filters[p.tick].taps;
                terms+=taps*p.channels;
                ops+=4*p.size()*(1+taps);
                packed+=std::popcount(p.starts);
                U16 fresh=0;
                for(U32 t=p.tick;t!=no_clock;t=filters[t].parent) {
                    if(previous!=no_clock && previous>=filters[t].begin) break;
                    ++fresh;
                }
                p.channels=fresh;
                nr+=fresh;
                previous=p.tick;
                points[ns++]=p;
            }
        }
        a.sources=ns;a.direct=nd;a.targets=nr;
        a.changes=changes;a.products=terms;a.operations=ops;a.quads=packed;
    }
    static void contrast(const Pages& slab,mesh_tile view,mesh_tile) {
        auto& a=*row<ClockRow>(slab,view,0);
        const auto* filters=reinterpret_cast<const FilterSpan*>(slab.data()+a.filters);
        auto* p=reinterpret_cast<const Point*>(slab.data()+a.points)+a.first;
        auto* rows=reinterpret_cast<Measurement*>(slab.data()+a.measures);
        auto* results=reinterpret_cast<ResultCell*>(slab.data()+a.results);
        const Size origin=byte_offset(slab,&a.storage);
        Size size=0,capacity=0,next=0;
        for(Size i=0;i<a.sources;++i) {
            auto tick=p[i].tick;
            for(U32 k=0;k<p[i].channels;++k) {
                const auto& f=filters[tick];
                U16 mask=0;
                auto stop=i;
                while(stop<a.sources && p[stop].tick<f.end) mask|=p[stop++].mask();
                capacity+=64*(stop-i);
                results[next]={size,tick,0};
                rows[next]={U32(a.first+i),U32(stop-i),f.weights,(origin<<16)|mask,
                            byte_offset(slab,results+next)};
                size+=sizeof(RankWord)+f.bytes*std::popcount(mask);
                ++next;
                tick=f.parent;
            }
        }
        for(Size i=0;i<a.direct;++i) {
            auto v=p[a.bound-1-i];
            results[next++]={v.source>>16,v.tick,0};
        }
        a.storage=size;a.capacity=capacity;
    }

    // Optional external projection observations retain their original
    // rank words past publication. They do not feed the spelling program.
    static void observe_row(Worker& w,Square& square,U32 i,Size count,RankRow& rank) {
        auto& slab=w.team->pages();
        auto* first=w.output.array<Result>(count);
        Size j=0;
        for(auto& sig:square.signals) for(const auto& p:sig.rows[i]) if(p.mask()) {
            auto* data=p.starts?Digits::direct(w.output,slab,p):slab.data()+(p.source>>16);
            first[j++]={data,p.tick};
        }
        rank.observed={first,j};
    }

    template<class Done>
    void begin(Worker& w,const Geometry& g,std::span<Square*> input,Arena& table,
               bool observe,Done done) {
        const auto& slab=w.team->pages();
        Size intervals=0,parts=0,samples=0;
        for(auto* s:input) {
            auto& out=*s->dest;
            for(U32 i=0;i<=root_slot;++i) if(out.row[i]) {
                auto prior=parts;
                for(const auto& sig:s->signals) {
                    parts+=!sig.rows[i].empty();
                    samples+=sig.rows[i].size();
                }
                intervals+=parts!=prior;
            }
        }
        if(!intervals) {done(w);return;}
        clocks=table.array<ClockRow>(intervals);
        part=table.array<Part>(intervals);
        auto* runs=table.array<SampleRun>(parts);
        points=table.array<Point>(samples);
        y=borrow(slab,points,samples,2,8,TILE_I64);
        const auto filters=byte_offset(slab,g.supports);
        Size offset=0,columns=0;
        for(auto* s:input) {
            auto& out=*s->dest;
            for(U32 i=0;i<=root_slot;++i) if(auto* rank=out.row[i]) {
                auto* first=runs;
                const auto base=columns,lo=offset;
                for(auto& sig:s->signals) if(auto span=sig.rows[i];!span.empty()) {
                    *runs++={byte_offset(slab,span.data()),span.size()};
                    offset+=span.size();
                    columns+=ceil_div(span.size(),16);
                }
                if(first==runs) continue;
                if(observe) observe_row(w,*s,i,offset-lo,*rank);
                auto& a=clocks[nc];
                a.runs=byte_offset(slab,first);a.parts=runs-first;a.bound=offset-lo;
                a.filters=filters;a.points=y.byte_off;a.first=lo;a.column=base;
                part[nc++]={s,rank};
            }
        }
        auto view=borrow(slab,clocks,nc,sizeof(ClockRow)/8,8,TILE_I64);
        const auto bytes=sizeof(ClockRow)*nc+sizeof(SampleRun)*parts+2*sizeof(Point)*samples;
        RowPool::offer(w,Kernel::FoldClock,fold,view,samples,bytes,20*samples,
            [this,&table,view,done](Worker& q){assign(q,table,view,done);},nullptr,columns);
    }

    template<class Done> void assign(Worker& w,Arena& table,mesh_tile view,Done done) {
        const auto& slab=w.team->pages();
        Size columns=0,units=0;
        for(Size i=0;i<nc;++i) {
            auto& a=clocks[i];
            auto [square,rank]=part[i];
            auto& out=*square->dest;
            out.labels.enter(w.output);
            square->tally.changes+=a.changes;
            square->tally.products+=a.products;
            square->tally.device.identity_rows+=a.direct;
            const auto n=a.targets+a.direct;
            rank->results={out.labels.array<ResultCell>(n),n};
            a.results=n?byte_offset(slab,rank->results.data()):0;
            a.column=columns;columns+=ceil_div(a.sources,16);
            nr+=a.targets;np+=a.sources;
            units+=n;
        }
        if(!units) {done(w);return;}
        table.enter(w.output);
        rows=table.array<Measurement>(nr);
        if(nr) x=borrow(slab,rows,nr,4,8,TILE_I64);
        Size first=0;
        for(auto& a:std::span(clocks,nc)) {
            a.measures=x.byte_off+first*sizeof(Measurement);
            first+=a.targets;
        }
        auto bytes=nc*sizeof(ClockRow)+nr*sizeof(Measurement)+units*sizeof(ResultCell)+np*sizeof(Point);
        RowPool::offer(w,Kernel::Contrast,contrast,view,units,bytes,units*12,
            [this,done](Worker& q) {
                const auto& slab=q.team->pages();
                Size first=0;
                for(Size i=0;i<nc;++i) {
                    auto& a=clocks[i];
                    a.column=first-a.first;
                    first+=a.sources;
                    if(a.storage) {
                        auto& pages=part[i].owner->dest->pages;
                        pages.enter(q.output);
                        a.storage=byte_offset(slab,pages.get(a.storage,alignof(RankWord)));
                    }
                    // The count columns have no remaining local readers.
                    // Reuse them as exact endpoints for ragged subviews.
                    if(i) {
                        const auto& prev=clocks[i-1];
                        a.targets+=prev.targets;a.operations+=prev.operations;
                        a.products+=prev.products;a.quads+=prev.quads;
                        a.capacity+=prev.capacity;
                    }
                }
                done(q);
            },nullptr,columns);
    }
    // The exact integer product over the same pair of interval views.
    static void contract(const Pages& slab,mesh_tile a,mesh_tile b) {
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
        auto* slot=reinterpret_cast<ResultCell*>(slab.data()+m.result);
        auto base=*reinterpret_cast<Size*>(slab.data()+(m.output>>16));
        auto offset=base+slot->address;
        slot->address=digits.pack(slab.data()+offset)?offset:0;
    }
};
} // namespace cca::field::program
