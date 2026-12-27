// One candidate interval owns a position in the declared spatial rank.
// Both engines store the same compact result in the producing page.
#pragma once
#include "field_flow.h"

namespace cca::field::program {
struct RankWord {
    U16 mask[4];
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
    Readers* external;
    void init() {
        users={fragments,this,[](void* ctx,Worker& w) {
            auto* p=static_cast<Projected*>(ctx);
            p->pages.retire(w.output);
            if(p->external) p->external->drop(w);
        }};
    }
};

struct Digits {
    U16 mask[4];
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

#if defined(__aarch64__)
    // Four independent lanes per site. RSHRN implements floor((x +
    // 2^31)/2^32) even for negative inputs. The bound on this tile
    // makes the rounded values smaller than 2^22 including the pivot.
    inline void rounded(double (&sum)[16][4],const Sample* own) {
        alignas(64) U32 code[16*4];
        const auto* q=own?own->values:nullptr;
        U32 raw=own?own->mask:0;
        for(U32 x=0;x<16;++x) {
            auto lo=vcvtq_s64_f64(vld1q_f64(sum[x]));
            auto hi=vcvtq_s64_f64(vld1q_f64(sum[x]+2));
            auto v=vrshrn_high_n_s64(vrshrn_n_s64(lo,32),hi,32);
            if(raw&(1u<<x)) v=vaddw_s16(v,vld1_s16((q++)->data()));
            const auto zz=veorq_s32(vshlq_n_s32(v,1),vshrq_n_s32(v,31));
            vst1q_u32(code+4*x,vreinterpretq_u32_s32(zz));
        }
        // Deinterleave in registers. The predicate for a present -1
        // is taken before subtracting one from its unsigned code.
        auto a=vld4q_u32(code),b=vld4q_u32(code+16);
        auto d=vld4q_u32(code+32),e=vld4q_u32(code+48);
        const auto zero=vdupq_n_u16(0),one=vdupq_n_u16(1);
        for(U32 c=0;c<4;++c) {
            auto lo=vqmovn_high_u32(vqmovn_u32(a.val[c]),b.val[c]);
            auto hi=vqmovn_high_u32(vqmovn_u32(d.val[c]),e.val[c]);
            auto active=vmovn_high_u16(vmovn_u16(vcgtq_u16(lo,zero)),vcgtq_u16(hi,zero));
            auto octets=vqmovn_high_u16(vqmovn_u16(vqsubq_u16(lo,one)),vqsubq_u16(hi,one));
            mask[c]=tiles::mask16(active);
            size[c]=std::popcount(mask[c]);
            tiles::compact16(digit[c],octets,mask[c]);
            auto* end=carry[c];
            auto high=tiles::mask16(vceqq_u8(octets,vdupq_n_u8(255)));
            for(U32 m=high;m;m&=m-1) end=number(end,code[4*std::countr_zero(m)+c]-256u);
            extra[c]=U8(end-carry[c]);
        }
    }
#endif
    const Byte* compact(Arena& a) const {
        Size n=0;
        for(U32 c=0;c<4;++c) n+=size[c]+extra[c];
        if(!n) return nullptr;
        auto* out=::new(a.get(sizeof(RankWord)+n,alignof(RankWord))) RankWord;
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

struct Projector {
    struct Input {const Sample* sample;U32 offset;};
    struct Tap {Tap* next;Input* input;const Link* link;};
    struct PivotSet {
        U32 index;
        PivotSet* collision;
        Tap* taps;
        Input* own[4];
        U16 active[4];
    };
    const Geometry& g;
    Worker& w;
    Square& square;
    Projected& out;
    bool observe;
    ProjectionSlot* slot;

    template<class Acc> void cpu(const PivotSet& group,Result*& end) const {
        // Four incident weights share the same input load. Empty
        // positions never read a coefficient from memory.
        alignas(64) Acc sum[4][16][4]{};
        for(auto* tap=group.taps;tap;tap=tap->next) {
            const auto& s=*tap->input->sample;
            const auto& e=*tap->link;
            const auto* v=s.values;
            for(U32 bits=s.mask;bits;bits&=bits-1,++v) {
                const auto x=std::countr_zero(bits);
#if defined(__aarch64__)
                if constexpr(std::is_same_v<Acc,double>) {
                    const auto q=vmovl_s16(vld1_s16(v->data()));
                    const auto lo=vcvtq_f64_s64(vmovl_s32(vget_low_s32(q)));
                    const auto hi=vcvtq_f64_s64(vmovl_high_s32(q));
                    for(auto m=e.mask;m;m&=m-1) {
                        const auto p=std::countr_zero(m);
                        auto* a=sum[p][x];
                        const double weight=e.weights[p];
                        vst1q_f64(a,vfmaq_n_f64(vld1q_f64(a),lo,weight));
                        vst1q_f64(a+2,vfmaq_n_f64(vld1q_f64(a+2),hi,weight));
                    }
                    continue;
                }
#endif
                for(auto m=e.mask;m;m&=m-1) {
                    const auto p=std::countr_zero(m);
                    for(U32 c=0;c<4;++c) sum[p][x][c]+=Acc(e.weights[p])*Acc((*v)[c]);
                }
            }
        }
        for(U32 p=0;p<g.visible(group.index);++p) {
            if(!group.active[p]) continue;
            auto* own=group.own[p]?group.own[p]->sample:nullptr;
            Digits d;
#if defined(__aarch64__)
            if constexpr(std::is_same_v<Acc,double>) d.rounded(sum[p],own);
            else
#endif
            {
                d.begin();
                const auto* q=own?own->values:nullptr;
                for(U32 bits=group.active[p];bits;bits&=bits-1) {
                    const auto x=std::countr_zero(bits);
                    const Quad v=own && (own->mask&(1u<<x))?*q++:Quad{};
                    for(U32 c=0;c<4;++c) {
                        const auto z=(__int128(sum[p][x][c])+(__int128(1)<<31))>>32;
                        d.add(x,c,I64(z)+v[c]);
                    }
                }
            }
            const auto t=g.pivot[4*group.index+p].tick;
            *end++={d.compact(out.pages),t};
        }
    }

    void metal(const PivotSet& group,Result*& end) const {
        for(U32 p=0;p<g.visible(group.index);++p) {
            const U32 active=group.active[p];
            if(!active) continue;
            auto first=U32(slot->terms);
            for(auto* tap=group.taps;tap;tap=tap->next) {
                const auto& e=*tap->link;
                if(!(e.mask&(1u<<p))) continue;
                auto* input=tap->input;
                slot->factors[slot->terms++]={e.weights[p],input->offset,input->sample->mask};
            }
            const auto* own=group.own[p];
            const U32 here=own?own->sample->mask:0;
            auto i=slot->outputs++;
            slot->row[i]={first,U32(slot->terms-first),own?own->offset:0,here|(active<<16)};
            *end={nullptr,g.pivot[4*group.index+p].tick};
            slot->target[i]=&end->bytes;
            ++end;
        }
    }

    void row(U32 ordinal,RankRow& rank) {
        auto saved=w.temporary.mark();
        auto& a=w.temporary;
        Size n=0;
        for(auto& s:square.signals) n+=s.rows[ordinal].size();
        if(!n) return;
        auto& m=square.tally;
        auto* inputs=a.array<Input>(n);
        // Index only activated pivot groups. Incoming edges are shared
        // with the inverse, including the triangular free coordinate.
        const auto limit=std::min<Size>(g.groups,n*(1+g.height));
        const auto buckets=std::bit_ceil(std::max<Size>(limit,1));
        auto** index=zeros<PivotSet*>(a,buckets);
        auto** live=a.array<PivotSet*>(limit);
        Size groups=0,cells=0,used=0,terms=0,lanes=0,products=0,results=0,sites=0;
        auto set=[&](U32 j)->PivotSet& {
            auto*& first=index[j&(buckets-1)];
            for(auto* p=first;p;p=p->collision) if(p->index==j) return *p;
            auto* p=a.make<PivotSet>();
            p->index=j;p->collision=first;first=p;
            live[groups++]=p;
            return *p;
        };
        const Sample* appearance=nullptr;
        if(observe) rank.observed={w.output.array<Result>(n),n};
        Size audit=0;
        for(auto& view:square.signals) for(auto& s:view.rows[ordinal]) {
            m.changes+=s.channels;
            if(observe) rank.observed[audit++]={Digits::direct(w.output,s),s.tick};
            if(!s.tick) {appearance=&s;continue;}
            const auto j=g.position[s.tick];
            auto* input=&inputs[used++];
            *input={&s,U32(cells)};
            cells+=s.size();
            auto& pivot=set(j/4);
            pivot.own[j%4]=input;pivot.active[j%4]|=s.mask;
            for(auto* edge=g.incoming[s.tick];edge;edge=edge->next) {
                auto& r=set(edge->group);
                r.taps=a.make<Tap>(r.taps,input,edge);
                for(auto bits=edge->mask;bits;bits&=bits-1)
                    r.active[std::countr_zero(bits)]|=s.mask;
                const auto k=std::popcount(edge->mask);
                products+=k*s.channels;terms+=k;lanes+=4*k*s.size();
            }
        }
        for(Size i=0;i<groups;++i) for(auto mask:live[i]->active) {
            results+=mask!=0;sites+=std::popcount(mask);
        }
        auto* dest=out.labels.array<Result>(results+bool(appearance));
        rank.results={dest,results+bool(appearance)};
        if(appearance) *dest++={Digits::direct(out.pages,*appearance),0};
        m.products+=products;
        const bool gpu=slot && terms && slot->room(cells,terms,results,sites);
        if(gpu) {
            for(Size i=0;i<used;++i) {
                auto& input=inputs[i];
                input.offset+=U32(slot->cells);
                std::memcpy(slot->values+input.offset,input.sample->values,input.sample->size()*sizeof(Quad));
            }
            slot->cells+=cells;
            for(Size i=0;i<groups;++i) metal(*live[i],dest);
            m.device.gpu_products+=products;m.device.gpu_lanes+=lanes;
        } else {
            for(Size i=0;i<groups;++i) {
                if(g.large) cpu<__int128>(*live[i],dest);
                else cpu<double>(*live[i],dest);
            }
            m.device.cpu_products+=products;
            if(!g.large) m.device.cpu_fma_lanes+=lanes;
        }
        a.restore(saved);
    }
    void apply() {
        out.pages.enter(w.output);out.labels.enter(w.output);
        for(U32 j=0;j<=root_slot;++j) if(auto* p=out.row[j]) row(j,*p);
        square.consumed(w);
    }
};
} // namespace cca::field::program
