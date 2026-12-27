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
    U64 painted,lifted,representatives,changes,products,packets,restored;
    tiles::RunStats device;
    Metrics& operator+=(const Metrics& m) {
        device+=m.device;
        painted+=m.painted;lifted+=m.lifted;representatives+=m.representatives;changes+=m.changes;
        products+=m.products;packets+=m.packets;restored+=m.restored;
        return *this;
    }
};

// Contiguous source incidence. Forward and inverse read the same
// sparse columns. A pivot's unit diagonal is implicit.
struct Pivot {
    U32 tick,lo,hi,depth,rank;
};
struct Link {I64 weight;U32 target;};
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
    U32 n,depth,height;
    Axis* axis;
    U32* position;
    Pivot* pivot;
    std::span<Link>* incoming;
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
    bool wide;
    // One compiled filter per distinct support shape, shared across every
    // spatial position. Parent indices refer to the enclosing filter.
    // Tick zero is the independent image.
    struct Analysis {
        const I64* weight;
        U32 begin,depth,bytes,parent=no_clock;
    };
    Analysis* analysis;
    FilterSpan* supports;
    // An isolated unit diagonal has neither another input nor a reader
    // in the temporal product. The spatial lift is its final coefficient.
    bool isolated(U32 t) const {
        return analysis[t].weight==analysis[0].weight && incoming[t].empty();
    }
    U32 tick(const Section& p,U32 j,U32 id) const {
        return id&1 ? pivot[p.first+j].tick : 0;
    }
    static constexpr I64 unit=I64(1)<<32;

    // One table per distinct (interval length, smooth or contrast).
    // A depth has at most two lengths, even for ragged clocks.
    struct Kernel {Kernel* next;U32 length;bool contrast;I64* coefficient;U32 bytes;};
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
        // The diagonal is included exactly once in the forward sum. The
        // inverse adjacency excludes this coefficient.
        f->coefficient[split]=unit;
        const __int128 bound=(magnitude+unit)*2040+unit/2;
        wide|=bound>INT64_MAX;
        const U64 extra=2*U64(bound>>32)-256;
        f->bytes=4*U32(1+ceil_div(std::bit_width(extra),7));
        return f;
    }
    void build(Arena& a,U32 width,U32 rows,U32 frames) {
        n=frames;depth=std::bit_width(std::max(width,rows)-1);
        axis=a.array<Axis>(depth+1);
        U64 old=0;
        for(U32 d=0;d<=depth;++d) {
            const U64 step=U64(1)<<(depth-d);
            U32 x=ceil_div(width,step),y=ceil_div(rows,step);
            const U64 size=U64(x)*y;
            axis[d]={x,y,size-old};
            old=size;
        }
        incoming=zeros<std::span<Link>>(a,n);
        position=a.array<U32>(n);
        pivot=a.array<Pivot>(n-1);
        analysis=zeros<Analysis>(a,n);
        const auto* one=a.make<I64>(unit);
        analysis[0]={one,0,0,12};
        height=n>2?std::bit_width(n-2):0;
        auto* counts=zeros<U32>(a,height+1);
        U32 used=0;
        auto insert=[&](U32 from,U32 until,U32 d,U32 parent=no_clock) {
            const U32 at=d?from+(until-from)/2:from;
            position[at]=used;
            analysis[at]={one,at,d,12,parent};
            pivot[used++]={at,from,until,d,counts[d]++};
        };
        if(n>1) insert(1,n,0);
        if(n>2) insert(1,n,1,1);
        for(U32 i=1;i<used;++i) {
            auto [t,begin,end,d,r]=pivot[i];
            if(t-begin>=2) insert(begin,t,d+1,t);
            if(end-t>=2) insert(t,end,d+1,t);
        }
        Kernel* known=nullptr;
        auto** filters=zeros<Kernel*>(a,used);
        auto* degree=zeros<U32>(a,n);
        Size terms=0;
        for(U32 i=0;i<used;++i) {
            const auto [t,begin,end,d,r]=pivot[i];
            if(end-begin<=1+bool(d)) continue;
            auto* f=filters[i]=sample(a,known,end-begin,d!=0);
            if(f->next==known) known=f;
            analysis[t].weight=f->coefficient;analysis[t].begin=begin;analysis[t].bytes=f->bytes;
            for(U32 j=begin+1;j<end;++j) if(j!=t && f->coefficient[j-begin]) {++degree[j];++terms;}
        }
        auto* edge=a.array<Link>(terms);
        for(U32 i=0;i<n;++i) if(degree[i]) {
            incoming[i]={edge,degree[i]};
            edge+=degree[i];
        }
        for(U32 i=0;i<used;++i) if(auto* f=filters[i]) {
            const auto [t,begin,end,d,r]=pivot[i];
            for(U32 j=begin+1;j<end;++j) if(auto k=f->coefficient[j-begin];j!=t && k)
                incoming[j][--degree[j]]={k,i};
        }
        // Coefficients are indexed by source tick in a borrowed page.
        // The half-open source interval excludes boundary pivots. Only
        // the independent image and the first change include the left end.
        supports=a.array<FilterSpan>(n);
        for(U32 t=0;t<n;++t) {
            const auto& f=analysis[t];
            const auto* mark=t?pivot+position[t]:nullptr;
            const auto from=t?mark->lo+bool(f.depth):0u;
            supports[t]={byte_offset(*a.backing(),f.weight)/8-f.begin,from,t?mark->hi:1u,
                         f.parent,U32(incoming[t].size()),f.bytes,0};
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
