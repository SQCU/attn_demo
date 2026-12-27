// Reduction of changes on an occupied spatial interval. The only time
// index materialized is the incidence relation of the chirplet supports.
#pragma once
#include "../clodtok.h"
#include "../tile_device.h"
#include <array>
#include <cmath>
#include <numbers>

namespace cca::field::program {
using namespace tiles;
using Size=std::size_t;
using Bytes=tiles::Bytes;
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
    U32 d,first,count,slot;
};
struct Domain {
    Section *head,*tail;
    U64 extent;
    U32 slots;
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
                auto* q=a.make<Section>(nullptr,base,row.extent,d,begin,count,row.slots++);
                if(j) basis[(j-1)*(depth+1)+d]=q;
                if(row.tail) row.tail->next=q;else row.head=q;
                row.tail=q;
            }
            if(j) begin+=count;
        }
    }
};

using Quad=std::array<int16_t,4>;
constexpr U32 side=32,steps=5;
constexpr U32 root_slot=3*(side-1);
constexpr U32 first_row(U32 level) {return 3*(side-(side>>level));}
constexpr U32 row_number(U32 level,U32 y,U32 band) {
    return first_row(level)+(band?(side>>(level+1))+2*y+band-1:y);
}
struct Owner {
    U32 depth,x,y;
    U32 levels() const {return std::min(depth,steps);}
    U32 left() const {return x*side;}
    U32 top() const {return y*side;}
};
struct Rank {
    U32 depth;
    U64 base;
};
template<class F> inline void ranks(const Geometry& g,Owner owner,F send) {
    for(U32 k=0;k<owner.levels();++k) {
        U32 d=owner.depth-k;
        const auto hi=g.axis[d],lo=g.axis[d-1];
        U32 x=owner.left()>>(k+1),y=owner.top()>>(k+1);
        const U32 count=std::min(side>>(k+1),lo.y-y);
        for(U32 i=0;i<count;++i) {
            const U64 start=U64(lo.y)*(hi.x-lo.x)+U64(y+i)*hi.x+x;
            send(row_number(k,i,0),Rank{d,U64(y+i)*(hi.x-lo.x)+x});
            send(row_number(k,i,1),Rank{d,start});
            send(row_number(k,i,2),Rank{d,start+lo.x});
        }
    }
    if(owner.depth<=steps) send(root_slot,Rank{0,0});
}
} // namespace cca::field::program
