#pragma once
#include "tile_arrays.h"

namespace cca::tiles {
// Project occupied coefficients or group boundaries directly to their
// final ordinals. Source rows can occupy unrelated regions of the slab.
struct Records {
    RecordMap map;
    Slot32* bits;
    Size* offsets;
    Size groups;

    void open(Worker& w,Arena& a,Size n,const void* src,
              const RankSegment* parts=nullptr,const Slot32* position=nullptr) {
        const auto& slab=w.team->pages();
        groups=ceil_div(n,32);
        bits=a.array<Slot32>(groups);
        offsets=a.array<Size>(groups+1);
        map={byte_offset(slab,src),parts?byte_offset(slab,parts):0,
             position?byte_offset(slab,position):0,byte_offset(slab,bits),
             byte_offset(slab,offsets),0,n,parts?HeadKey::Present:HeadKey::Tick};
    }
    template<class Done>
    static void boundaries(Worker& w,Arena& a,const LowPoint* p,Size n,
                           const Size* lines,Done done) {
        auto* op=a.make<Records>();
        op->open(w,a,n,p);
        op->map.key=lines?HeadKey::LowTick:HeadKey::LowRow;
        if(lines) op->map.segments=byte_offset(w.team->pages(),lines);
        op->select<Size>(w,a,done);
    }
    template<bool Place> static void apply(const Pages& slab,mesh_tile view,mesh_tile,Range rows) {
        const auto& a=*row<RecordMap>(slab,view,0);
        auto ptr=[&](Size at){return slab.data()+at;};
        const auto* src=reinterpret_cast<const RankItem*>(ptr(a.source));
        auto key=[&](Size j) {
            if(a.key==HeadKey::Tick) return Slot64(src[j].tick);
            const bool tick=a.key==HeadKey::LowTick;
            if(tick) j=reinterpret_cast<const Size*>(ptr(a.segments))[j];
            const auto& p=reinterpret_cast<const LowPoint*>(ptr(a.source))[j];
            return (Slot64(p.tick)<<32)|(tick?0:p.site>>5);
        };
        const auto* runs=reinterpret_cast<const SpanIndex*>(ptr(a.source));
        const auto* parts=reinterpret_cast<const RankSegment*>(ptr(a.segments));
        const auto* position=reinterpret_cast<const Slot32*>(ptr(a.positions));
        auto* masks=reinterpret_cast<Slot32*>(ptr(a.masks));
        auto* offsets=reinterpret_cast<Size*>(ptr(a.bases));
        auto part=[&](Size i) {
            auto& r=runs[i>>6];
            return parts[r.base+Register::rank(r.ends,i&63)];
        };
        auto get=[&](Size i,RankSegment s) {
            return *reinterpret_cast<ResultCell*>(ptr((s.offset+2*i)*8));
        };
        for(Size j=rows.lo;j<rows.hi;++j) {
            const Size lo=32*j;
            if constexpr(!Place) {
                const auto n=std::min<Size>(32,a.count-lo);
                Slot32 mask=0;
                if(a.key!=HeadKey::Present) {
                    for(Size k=0;k<n;++k)
                        mask|=Slot32(lo+k==0 || key(lo+k)!=key(lo+k-1))<<k;
                } else {
                    for(Size k=0;k<n;++k)
                        mask|=Slot32(get(lo+k,part(lo+k)).address!=0)<<k;
                }
                masks[j]=mask;
                offsets[j]=std::popcount(mask);
            } else {
                Size at=offsets[j];
                for(auto m=masks[j];m;m&=m-1) {
                    const auto i=lo+std::countr_zero(m);
                    if(a.key!=HeadKey::Present) reinterpret_cast<Size*>(ptr(a.output))[at++]=i;
                    else {
                        const auto s=part(i);
                        const auto x=get(i,s);
                        const auto key=x.tick?position[x.tick]+1:0;
                        reinterpret_cast<RankItem*>(ptr(a.output))[at++]={key,0,s.base,x.address};
                    }
                }
            }
        }
    }

    template<bool Place,class Done>
    void stage(Worker& w,Done done) {
        auto x=borrow(w.team->pages(),&map,1,sizeof(map)/8,8,TILE_I64);
        x.rows=Slot32(groups);
        x.stride_r=0;
        const Size bytes=groups*12+map.count*(map.key!=HeadKey::Present?8:24)*(1+Place);
        RowPool::offer(w,Place?Kernel::Emit:Kernel::Mark,apply<Place>,x,
            map.count,bytes,8*map.count,done,nullptr,ceil_div(map.count,16));
    }
    template<class T,class Done>
    void select(Worker& w,Arena& a,Done done) {
        stage<false>(w,[this,&a,done](Worker& q) {
            ranks(q,groups,offsets,[this,&a,done](Worker& r,Size n) {
                a.enter(r.output);
                auto* data=a.array<T>(n+Size(map.key!=HeadKey::Present));
                if constexpr(std::is_same_v<T,Size>) data[n]=map.count;
                if(!n) {done(r,data,n);return;}
                map.output=byte_offset(r.team->pages(),data);
                stage<true>(r,[=](Worker& lane){done(lane,data,n);});
            });
        });
    }
};
} // namespace cca::tiles
