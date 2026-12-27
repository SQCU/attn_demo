// Reduction of changes on an occupied spatial interval. The only time
// index materialized is the incidence relation of the chirplet supports.
#pragma once
#include "field_disclosure.h"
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
    Metrics& operator+=(const Metrics& m) {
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
    Size layers,filter_words;
    bool large;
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
    const Quad* values() const {return reinterpret_cast<const Quad*>(this+1);}
};

struct Samples {
    Sample* head;
    void push(Arena& a,U32 t,U16 mask,const Quad* present,U16 channels) {
        if(!mask) return;
        const Size bytes=sizeof(Quad)*std::popcount(mask);
        auto* p=::new(a.get(sizeof(Sample)+bytes,alignof(Sample))) Sample{head,t,mask,channels};
        std::memcpy(p+1,present,bytes);
        head=p;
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
    bool emit(Arena& a,PacketList& out,U64 base,U32 tick) const {
        Size bytes=0;
        for(U32 c=0;c<4;++c) bytes+=size[c]+extra[c];
        if(!bytes) return false;
        auto* p=::new(a.get(sizeof(Packet)+bytes,alignof(Packet))) Packet;
        p->base=base;p->tick=tick;p->next=nullptr;
        auto* dst=reinterpret_cast<U8*>(p+1);
        for(U32 c=0;c<4;++c) {
            p->mask[c]=mask[c];p->more[c]=extra[c];
            if(size[c]) {std::memcpy(dst,digit[c],size[c]);dst+=size[c];}
            if(extra[c]) {std::memcpy(dst,carry[c],extra[c]);dst+=extra[c];}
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
        U16 changed;
        U32 next;
    };
    const Geometry& geometry;
    Worker& worker;
    Metrics& metrics;
    Bundle* batch;
    U32 pending;
    bool observe;

    Projector(const Geometry& g,Worker& w,Metrics& m,bool raw)
        :geometry(g),worker(w),metrics(m),batch(zeros<Bundle>(w.temporary,g.groups)),
         pending(0),observe(raw) {}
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
            digits.begin();
            const auto* own=b.own[p];
            const auto* src=own?own->values():nullptr;
            const U32 here=own?own->mask:0;
            for(U32 live=b.changed;live;live&=live-1) {
                const auto x=std::countr_zero(live);
                const Quad v=here&(1u<<x)?*src++:Quad{};
                for(U32 c=0;c<4;++c) {
                    using Wide=std::conditional_t<std::is_same_v<Acc,double>,I64,__int128>;
                    const auto nearest=(Wide(sums[p][x][c])+(Wide(1)<<31))>>32;
                    digits.add(x,c,I64(nearest)+v[c]);
                }
            }
            const auto t=geometry.pivot[4*group+p].tick;
            metrics.packets+=digits.emit(worker.output,out,base,t);
        }
    }

    void apply(const Samples& input,U64 base,Stream& out) {
        auto checkpoint=worker.temporary.mark();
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
                    metrics.packets+=digits.emit(worker.output,out.projected,base,0);
                    continue;
                }
            }
            const auto j=geometry.position[s->tick];
            activate(j/4,s->mask).own[j%4]=s;
            for(auto* e=geometry.incoming[s->tick];e;e=e->next) {
                auto& b=activate(e->group,s->mask);
                b.first=worker.temporary.make<Tap>(b.first,s,e);
                metrics.products+=std::popcount(e->mask)*s->channels;
            }
        }
        while(pending) {
            const U32 i=pending-1;
            auto& b=batch[i];
            if(geometry.large) contract<__int128>(b,i,base,out.projected);
            else contract<double>(b,i,base,out.projected);
            pending=b.next;b={};
        }
        worker.temporary.restore(checkpoint);
    }
};
} // namespace cca::field::program
