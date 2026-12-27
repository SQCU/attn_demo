#pragma once
#include "tile_cohort.h"

namespace cca::tiles {
// Compile the same relative support and literal representation for
// every byte-valued child, including the variable-width carry stream.
struct OctetsMap {
    OctetRow* rows;
    Size count=0,bytes=0,columns=0;
    void append(Arena& home,Byte* data,Size n) {
        auto* bitmap=home.array<Slot64>(ceil_div(n,64));
        const auto& s=*home.backing();
        rows[count++]={byte_offset(s,data),n,byte_offset(s,bitmap),0,columns};
        bytes+=n;columns+=ceil_div(n,1024);
    }
    static void apply(const Pages& s,mesh_tile x,mesh_tile) {
        auto& a=*row<OctetRow>(s,x,0);
        auto* data=s.data()+a.input;
        auto* masks=reinterpret_cast<Slot64*>(s.data()+a.masks);
        Size used=0;
        for(Size i=0;i<a.count;i+=64) {
            Bytes span{data+i,std::min<Size>(a.count-i,64)};
            auto mask=masks[i>>6]=ballot(span);
            used+=gather(data+used,span,mask);
        }
        a.used=used;
    }
    template<class Ready> void run(Worker& w,Ready ready) const {
        if(!count) {ready(w);return;}
        auto x=borrow(w.team->pages(),rows,count,sizeof(OctetRow)/8,8,TILE_I64,target_slab);
        RowPool::offer(w,Kernel::Compact,apply,x,bytes,2*bytes+count*sizeof(OctetRow),3*bytes,ready,nullptr,columns);
    }
};
struct MaskProjection {
    MaskColumn* first;
    Size count=0,lanes=0,columns=0;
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
        const bool pairs=type==ClaimSource::Pairs || type==ClaimSource::Channel ||
                         (type==ClaimSource::Words && (base&63));
        const Size pitch=2*ceil_div(n*(pairs?2:1),31);
        for(unsigned h=0;h<height;++h) {
            extent=ceil_div(extent,64);
            span=ceil_div(span,64);
            const auto limit=std::min<Size>({capacity,Size(extent),Size(span)+1});
            auto* dst=arena.array<Slot64>(limit);
            first[count++]={offset,n,base,(6*h)|(Slot64(type)<<8)|(Slot64(channel)<<16),
                           byte_offset(*arena.backing(),dst),0,0,0,columns};
            columns+=pitch;
        }
        lanes+=n*height;
        return begin;
    }
    static void apply(const Pages& pages,mesh_tile x,mesh_tile y) {
        project(RowPool::source(pages,y),pages,*row<MaskColumn>(pages,x,0));
    }
    template<class Done>
    void run(Worker& w,Bytes records,Done done) const {
        if(!count || !lanes) {done(w);return;}
        auto& pages=w.team->pages();
        auto x=borrow(pages,first,count,sizeof(MaskColumn)/8,8,TILE_I64,target_slab);
        const auto raw=borrow(pages,records.data(),records.size(),1,1,TILE_U8);
        const Port* source=nullptr;
        if(raw.slab_idx==local_slab)
            for(Size i=0;i<count;++i) first[i].input+=raw.byte_off;
        else source=w.output.make<Port>(raw,records.data());
        const Size work=lanes*8+count*sizeof(MaskColumn);
        RowPool::offer(w,Kernel::Collapse,apply,x,lanes,work,lanes*8,done,source,columns);
    }
};
} // namespace cca::tiles
