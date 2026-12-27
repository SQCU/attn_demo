#pragma once
#include "tile_arrays.h"

namespace cca::tiles {
struct MaskProjection {
    MaskColumn* first;
    Size count=0,lanes=0;
    static ClaimPair load(const Byte* raw,const Pages& pages,const MaskColumn& c,Size i) {
        auto* src=raw+c.input;
        switch(c.source()) {
        case ClaimSource::Ordinals:return {reinterpret_cast<const Slot64*>(src)[i],1};
        case ClaimSource::Measured:return {c.base+64*i,reinterpret_cast<const Presence*>(src)[i].mask};
        case ClaimSource::Words:return {c.base+64*i,reinterpret_cast<const Slot64*>(src)[i]};
        case ClaimSource::Pairs:return reinterpret_cast<const ClaimPair*>(src)[i];
        case ClaimSource::Channel: {
            const auto& x=reinterpret_cast<const RankItem*>(src)[i];
            const auto* word=reinterpret_cast<const RankHeader*>(pages.data()+x.word);
            return {c.base+x.base,word->mask[c.channel()]};
        }
        }
        __builtin_unreachable();
    }
    static void project(const Byte* raw,const Pages& pages,MaskColumn& c) {
        auto* dst=reinterpret_cast<Slot64*>(pages.data()+c.destination);
        auto fragment=[&](Slot64 key,Slot64 bits) {
            if(!bits) return;
            if(c.shift()) {
                auto child=key>>(c.shift()-6);
                key=child>>6;
                bits=Slot64(1)<<(child&63);
            }
            if(c.length && key==c.last) dst[c.length-1]|=bits;
            else {
                if(!c.length) c.first=key;
                c.last=key;
                dst[c.length++]=bits;
            }
        };
        for(Size j=0;j<c.count;++j) {
            auto [base,bits]=load(raw,pages,c,j);
            const auto shift=base&63;
            fragment(base>>6,bits<<shift);
            if(shift) fragment((base>>6)+1,bits>>(64-shift));
        }
    }
    MaskColumn* append(Arena& arena,Slot64 extent,unsigned height,Size capacity,
                       ClaimSource type,Size offset,Size n,Slot64 base=0,unsigned channel=0,
                       Slot64 span=UINT64_MAX) {
        auto* begin=first+count;
        for(unsigned h=0;h<height;++h) {
            extent=ceil_div(extent,64);
            span=ceil_div(span,64);
            const auto limit=std::min<Size>({capacity,Size(extent),Size(span)+1});
            auto* dst=arena.array<Slot64>(limit);
            first[count++]={offset,n,base,(6*h)|(Slot64(type)<<8)|(Slot64(channel)<<16),
                           byte_offset(*arena.backing(),dst),0,0,0};
        }
        lanes+=n*height;
        return begin;
    }
    template<class Done>
    void run(Worker& w,Bytes records,Done done) const {
        if(!count || !lanes) {done(w);return;}
        Vectors v{};
        auto& pages=w.team->pages();
        v.threads=count*32;
        v.set(w,0,first,count,TILE_I64,false);
        v.input(w,1,records.data(),records.size());
        v.output(w,2,pages.data(),1);
        const Size work=lanes*8+count*sizeof(MaskColumn);
        v.map(w,{Kernel::Collapse,lanes,work,lanes*8},
              {count,0,0,1,ceil_div(work,count)},[p=first,raw=records.data(),&pages](Worker&,Size j) {
                  project(raw,pages,p[j]);
              },done);
    }
};
} // namespace cca::tiles
