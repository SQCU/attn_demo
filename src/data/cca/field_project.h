// Reduction of changes on an occupied spatial interval. The only time
// index materialized is the incidence relation of the chirplet supports.
#pragma once
#include "field_disclosure.h"
#include "../tile_device.h"
#include <array>
#include <cmath>
#include <numbers>

namespace cca::field::program {
template<class T> inline T* zeros(Arena& a,Size n) {
    auto* p=a.array<T>(n);
    std::fill_n(p,n,T{});
    return p;
}

struct Metrics {
    U64 painted,lifted,changes,products,packets,restored;
    tiles::RunStats device;
    Metrics& operator+=(const Metrics& m) {
        device+=m.device;
        painted+=m.painted;lifted+=m.lifted;changes+=m.changes;
        products+=m.products;packets+=m.packets;restored+=m.restored;
        return *this;
    }
};

// The supports of a row are dyadic time intervals. Their nonpivot
// weights act on successive differences. Each interval has one free
// coordinate with coefficient one. A group contracts four pivots.
struct Pivot {
    U32 tick,lo,hi,depth,rank;
};
struct Link {
    Link* next;
    U32 group,mask;
    I64 weights[4];
};
struct Axis {
    U32 x,y;
    U64 width;
};
// One declaration of the ordinal domain for both directions.
struct Section {
    Section* next;
    U64 base,limit;
    U32 d,first,count;
};
struct Domain {
    Section *head,*tail;
    U64 extent;
    Size inputs;
};
struct Geometry {
    U32 n,depth,height,groups;
    Axis* axis;
    U32* position;
    Pivot* pivot;
    Link** incoming;
    Domain* domain;
    Section** basis;
    U32 layer(U32 d,U32 tick) const {
        return tick?2*std::max(d,pivot[position[tick]].depth)+1:2*d;
    }
    U64 address(U32 d,U32 tick) const {
        if(!tick) return 0;
        const auto& p=pivot[position[tick]];
        return basis[p.depth*(depth+1)+d]->base+4*axis[d].width*p.rank;
    }
    Size layers,filter_words;
    bool large,wide_gpu;
    U32 tick(const Section& p,U32 j,U32 id) const {
        return id&1 ? pivot[p.first+j].tick : 0;
    }
    U32 visible(U32 g) const {return std::min<U32>(4,n-1-4*g);}
    static constexpr I64 unit=I64(1)<<32;

    // One table per distinct (interval length, smooth or contrast).
    // A depth has at most two lengths, even for ragged clocks.
    struct Kernel {Kernel* next;U32 length;bool contrast;I64* coefficient;};
    Kernel* sample(Arena& a,Kernel* known,U32 length,bool contrast) {
        for(auto* k=known;k;k=k->next)
            if(k->length==length && k->contrast==contrast) return k;
        auto* f=a.make<Kernel>(known,length,contrast,a.array<I64>(length));
        filter_words+=length-1-contrast;
        const U32 split=contrast?length/2:0;
        auto sinusoid=[&](U32 j) {
            const auto u=(j+.5)/length-.5;
            constexpr auto turn=2*std::numbers::pi;
            return std::pair{std::cos(turn*u*u),std::sin(turn*(u-u*u))};
        };
        double dc=0,ac=0,d=0,e=0;
        for(U32 j=0;j<length;++j) {
            const auto [g,h]=sinusoid(j);
            dc+=g;ac+=h;
            if(j>=split) {d+=g;e+=h;}
        }
        const double mean=ac/dc;
        const double norm=contrast?e-d*mean:dc;
        double integral=0;
        __int128 magnitude=0;
        for(U32 j=length;j-->1;) {
            const auto [g,h]=sinusoid(j);
            integral+=contrast?h-g*mean:g;
            auto& k=f->coefficient[j];
            k=j==split?0:std::llround(unit*(integral/norm));
            magnitude+=k<0?-__int128(k):__int128(k);
        }
        // Every add and product of integer-valued operands is exact
        // in binary64 when the sum of absolute products fits 53 bits.
        large|=magnitude*2040>(__int128(1)<<53);
        // Include the final half-unit bias and the pivot term in the
        // bound on the GPU's signed long accumulator and int result.
        wide_gpu|=magnitude*2040+__int128(unit)*2040+unit/2>INT64_MAX;
        return f;
    }
    void build(Arena& a,U32 width,U32 rows,U32 frames) {
        n=frames;depth=std::bit_width(std::max(width,rows)-1);
        groups=U32(ceil_div(n-1,4));
        axis=a.array<Axis>(depth+1);
        U64 old=0;
        for(U32 d=0;d<=depth;++d) {
            const U64 step=U64(1)<<(depth-d);
            U32 x=ceil_div(width,step),y=ceil_div(rows,step);
            const U64 size=U64(x)*y;
            axis[d]={x,y,size-old};
            old=size;
        }
        incoming=zeros<Link*>(a,n);
        position=a.array<U32>(n);
        pivot=a.array<Pivot>(n-1);
        height=n>2?std::bit_width(n-2):0;
        auto* counts=zeros<U32>(a,height+1);
        U32 used=0;
        auto insert=[&](U32 from,U32 until,U32 d) {
            const U32 at=d?from+(until-from)/2:from;
            position[at]=used;
            pivot[used++]={at,from,until,d,counts[d]++};
        };
        if(n>1) insert(1,n,0);
        if(n>2) insert(1,n,1);
        for(U32 i=1;i<used;++i) {
            auto [t,begin,end,d,r]=pivot[i];
            if(t-begin>=2) insert(begin,t,d+1);
            if(end-t>=2) insert(t,end,d+1);
        }
        Kernel* known=nullptr;
        for(U32 i=0;i<used;++i) {
            const auto [t,begin,end,d,r]=pivot[i];
            if(end-begin<=1+bool(d)) continue;
            auto* filter=sample(a,known,end-begin,d!=0);
            if(filter->next==known) known=filter;
            for(U32 j=begin+1;j<end;++j) if(auto k=filter->coefficient[j-begin]) {
                auto*& p=incoming[j];
                if(!p || p->group!=i/4) {
                    auto* q=a.make<Link>();
                    q->next=p;q->group=i/4;p=q;
                }
                p->weights[i%4]=k;p->mask|=1u<<(i%4);
            }
        }
        layers=2*(1+std::max(height,depth));
        domain=zeros<Domain>(a,layers);
        basis=zeros<Section*>(a,(height+1)*(depth+1));
        U32 begin=0;
        for(U32 j=0;j<=height+1;++j) {
            const U32 count=j?counts[j-1]:1;
            if(!count) continue;
            for(U32 d=0;d<=depth;++d) {
                U32 id=2*std::max(j?j-1:0,d)+bool(j);
                auto& row=domain[id];
                if(4*axis[d].width>(kMaxExtent-row.extent)/count)
                    throw std::length_error("HC01 support exceeds the ordinal alphabet");
                const auto base=row.extent;
                row.extent+=count*4*axis[d].width;
                auto* q=a.make<Section>(nullptr,base,row.extent,d,begin,count);
                if(j) basis[(j-1)*(depth+1)+d]=q;
                if(row.tail) row.tail->next=q;else row.head=q;
                row.tail=q;
                // j==1 is the first temporal depth. A larger depth
                // requires a new spatial shell only below the diagonal.
                row.inputs+=(j<=1 || d<j-1);
            }
            if(j) begin+=count;
        }
    }
};

using Quad=std::array<int16_t,4>;
struct Sample {
    Sample* next;
    U32 tick;
    U16 mask,channels;
    U32 offset;
    Quad* values() {return reinterpret_cast<Quad*>(this+1);}
    void count() {
        channels=0;
        const auto n=std::popcount(mask);
        for(int i=0;i<n;++i) for(auto v:values()[i]) channels+=v!=0;
    }
    const Quad* values() const {return reinterpret_cast<const Quad*>(this+1);}
};

struct Samples {
    Sample* head;
    Sample* reserve(Arena& a,U32 t,U16 mask) {
        const Size bytes=sizeof(Quad)*std::popcount(mask);
        head=::new(a.get(sizeof(Sample)+bytes,alignof(Sample))) Sample{head,t,mask,0,UINT32_MAX};
        return head;
    }
};
struct PacketList {
    Packet* first;
    Packet* last;
    void push(Packet* p) {
        if(last) last->next=p;else first=p;
        last=p;
    }
};
struct Stream {
    PacketList projected,observation;
};

// The rank mask comes from the signed coefficient, never the low digit.
// Its four strings are committed to one occupied rank interval together.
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
        const auto* q=own?own->values():nullptr;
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
    bool emit(Arena& a,PacketList& out,U64 base,U32 tick) const {
        Size bytes=0;
        for(U32 c=0;c<4;++c) bytes+=size[c]+extra[c];
        if(!bytes) return false;
        auto* p=::new(a.get(sizeof(Packet)+bytes,alignof(Packet))) Packet;
        p->base=base;p->tick=tick;p->next=nullptr;
        auto* dst=reinterpret_cast<U8*>(p+1);
        for(U32 c=0;c<4;++c) {
            p->mask[c]=mask[c];p->more[c]=extra[c];
            if(size[c]) {tiles::copy_bytes(dst,digit[c],size[c]);dst+=size[c];}
            if(extra[c]) {tiles::copy_bytes(dst,carry[c],extra[c]);dst+=extra[c];}
        }
        out.push(p);
        return true;
    }
};

struct Projector {
    struct Tap { Tap* next; Sample* change; Link* link; };
    struct Bundle {
        Tap* first;
        Sample* own[4];
        U16 changed,live[4];
        U32 next;
    };
    const Geometry& geometry;
    Worker& worker;
    Arena& strip;
    Metrics& metrics;
    Bundle* batch;
    U32 pending;
    bool observe;
    tiles::ProjectionSlot* slot;

    Projector(const Geometry& g,Worker& w,Arena& scratch,Metrics& m,bool raw,tiles::ProjectionSlot* dev)
        :geometry(g),worker(w),strip(scratch),metrics(m),batch(zeros<Bundle>(w.temporary,g.groups)),
         pending(0),observe(raw),slot(dev) {}
    Bundle& activate(U32 i,U16 bits) {
        auto& b=batch[i];
        if(!b.changed) {b.next=pending;pending=i+1;}
        b.changed|=bits;
        return b;
    }

    template<class Acc>
    void contract(Bundle& b,U32 group,U64 base,PacketList& out) {
        // Loop order is time fragment, then occupied spatial lanes.
        // Four adjacent colour lanes are independent at every multiply.
        alignas(64) Acc sums[4][16][4]{};
        for(auto* tap=b.first;tap;tap=tap->next) {
            if(tap->next) prefetch(tap->next->change);
            auto& s=*tap->change;
            auto& edge=*tap->link;
            for(auto bits=edge.mask;bits;bits&=bits-1) {
                const auto p=std::countr_zero(bits);
                b.live[p]|=s.mask;
                const Acc k=edge.weights[p];
                const auto* src=s.values();
                for(U32 live=s.mask;live;live&=live-1) {
                    auto* sum=sums[p][std::countr_zero(live)];
                    const Quad v=*src++;
                    for(int c=0;c<4;++c) sum[c]+=k*Acc(v[c]);
                }
            }
        }
        for(U32 p=0;p<geometry.visible(group);++p) {
            Digits digits;
            const auto* own=b.own[p];
            const U32 here=own?own->mask:0;
            const U32 active=b.live[p]|here;
            if(!active) continue;
#if defined(__aarch64__)
            if constexpr(std::is_same_v<Acc,double>) digits.rounded(sums[p],own);
            else
#endif
            {
              digits.begin();
              const auto* src=own?own->values():nullptr;
              for(U32 live=active;live;live&=live-1) {
                const auto x=std::countr_zero(live);
                const Quad v=here&(1u<<x)?*src++:Quad{};
                for(U32 c=0;c<4;++c) {
                    using Wide=std::conditional_t<std::is_same_v<Acc,double>,I64,__int128>;
                    const auto nearest=(Wide(sums[p][x][c])+(Wide(1)<<31))>>32;
                    digits.add(x,c,I64(nearest)+v[c]);
                }
              }
            }
            const auto t=geometry.pivot[4*group+p].tick;
            metrics.packets+=digits.emit(strip,out,base,t);
        }
    }

    // A row is indivisible between engines. Every marked input is
    // copied once per row, then shared between all incident pivots.
    void dispatch(Bundle& b,U32 group,U64 base,PacketList& out) {
        for(U32 p=0;p<geometry.visible(group);++p) {
            const auto* own=b.own[p];
            const U32 here=own?own->mask:0;
            U32 active=here;
            auto first=U32(slot->terms);
            for(auto* tap=b.first;tap;tap=tap->next) {
                const auto& edge=*tap->link;
                if(!(edge.mask&(1u<<p))) continue;
                const auto& s=*tap->change;
                slot->factors[slot->terms++]={edge.weights[p],s.offset,s.mask};
                active|=s.mask;
            }
            if(!active) continue;
            auto i=slot->outputs++;
            slot->row[i]={first,U32(slot->terms-first),own?own->offset:0,here|(active<<16)};
            slot->target[i]={&out,base,geometry.pivot[4*group+p].tick,active};
        }
    }
    static void receive(Arena& a,tiles::ProjectionSlot& gpu,Metrics& stats) {
        if(!gpu.success) throw std::runtime_error("Metal sparse_q32 failed");
        ++stats.device.gpu_calls;
        stats.device.gpu_ns+=gpu.nanos;
        for(Size i=0;i<gpu.outputs;++i) {
            const auto& t=gpu.target[i];
            Digits digits;
            digits.begin();
            for(U32 bits=t.active;bits;bits&=bits-1) {
                auto lane=std::countr_zero(bits);
                auto v=gpu.result[16*i+lane];
                for(int c=0;c<4;++c) digits.add(lane,c,v[c]);
            }
            stats.packets+=digits.emit(a,*static_cast<PacketList*>(t.stream),t.base,t.tick);
        }
    }

    void apply(const Samples& input,U64 base,Stream& out) {
        auto checkpoint=worker.temporary.mark();
        Size cells=0,terms=0,outputs=0,lanes=0,products=0;
        for(auto* s=input.head;s;s=s->next) {
            metrics.changes+=s->channels;
            if(!s->tick || observe) {
                Digits digits;
                digits.begin();
                const Quad* q=s->values();
                for(U32 live=s->mask;live;live&=live-1,++q)
                    for(U32 c=0;c<4;++c) digits.add(std::countr_zero(live),c,(*q)[c]);
                if(observe) digits.emit(worker.output,out.observation,base,s->tick);
                if(!s->tick) {
                    metrics.packets+=digits.emit(strip,out.projected,base,0);
                    continue;
                }
            }
            const auto sites=std::popcount(s->mask);
            cells+=sites;
            const auto j=geometry.position[s->tick];
            activate(j/4,s->mask).own[j%4]=s;
            for(auto* e=geometry.incoming[s->tick];e;e=e->next) {
                auto& b=activate(e->group,s->mask);
                b.first=worker.temporary.make<Tap>(b.first,s,e);
                const auto fan=std::popcount(e->mask);
                products+=fan*s->channels;
                terms+=fan;
                lanes+=fan*sites*4;
            }
        }
        metrics.products+=products;
        bool routed=slot && terms && slot->cells+cells<=slot->sites && slot->terms+terms<=slot->taps;
        if(routed) {
            for(U32 j=pending;j;j=batch[j-1].next) outputs+=geometry.visible(j-1);
            routed=slot->outputs+outputs<=slot->rows;
        }
        if(routed) {
            for(auto* s=input.head;s;s=s->next) if(s->tick) {
                const auto count=std::popcount(s->mask);
                s->offset=U32(slot->cells);
                std::memcpy(slot->values+s->offset,s->values(),count*sizeof(Quad));
                slot->cells+=count;
            }
            metrics.device.gpu_products+=products;
            metrics.device.gpu_lanes+=lanes;
        } else {
            metrics.device.cpu_products+=products;
            if(!geometry.large) metrics.device.cpu_fma_lanes+=lanes;
        }
        while(pending) {
            const U32 i=pending-1;
            auto& b=batch[i];
            if(routed) dispatch(b,i,base,out.projected);
            else if(geometry.large) contract<__int128>(b,i,base,out.projected);
            else contract<double>(b,i,base,out.projected);
            pending=b.next;b={};
        }
        worker.temporary.restore(checkpoint);
    }
};
} // namespace cca::field::program
