// Projection pages are already compact. Ordered products below own
// just views, counts and at most two open edge words per height.
#pragma once
#include "field_project.h"

namespace cca::field::program {
using Support=RankedMasks<ByteRun>;
struct CarryMask {
    std::span<const U64> occupancy;
    Size length;
    Readers* owner;
    Size size() const {return length;}
};
struct Carry:tiles::Run<CarryMask> {
    ByteRun data;
};
struct Fragment {
    Support support;
    ByteRun digits;
    Carry extra;
    void merge(Worker& w,Fragment r) {
        if(!r.digits.size) return;
        if(!digits.size) {*this=r;return;}
        support.merge(Plain{w.output},r.support);
        digits.join(w.output,r.digits);
        extra.join(w.output,r.extra);
        extra.data.join(w.output,r.extra.data);
    }
};
// Each tensor row contains the occupied interval of one temporal key.
// The endpoints are stable even if the underlying producer has moved to
// another queue. Every offset is relative to the borrowed Mesh slab.
using Ranked=tiles::RankItem;
using Columns=tiles::ChannelRow;
inline const RankWord& record(const Pages& slab,const Ranked& v) {
    return *reinterpret_cast<const RankWord*>(slab.data()+v.word);
}
inline std::span<const Ranked> records(const Pages& slab,const Columns& x) {
    return {reinterpret_cast<const Ranked*>(slab.data()+x.input),Size(x.count)};
}

inline void inventory(const Pages& slab,mesh_tile input,mesh_tile) {
    auto& x=*tiles::row<Columns>(slab,input,0);
#if defined(__aarch64__)
    uint32x4_t digits=vdupq_n_u32(0),more=vdupq_n_u32(0);
    for(const auto& r:records(slab,x)) {
        const auto& p=record(slab,r);
        auto active=vcnt_u8(vreinterpret_u8_u16(vld1_u16(p.mask)));
        digits=vaddw_u16(digits,vpaddl_u8(active));
        U32 raw;
        std::memcpy(&raw,p.more,sizeof(raw));
        auto lengths=vreinterpret_u8_u32(vdup_n_u32(raw));
        more=vaddw_u16(more,vget_low_u16(vmovl_u8(lengths)));
    }
    vst1q_u32(x.digits,digits);vst1q_u32(x.more,more);
#else
    for(const auto& r:records(slab,x)) {
        auto& p=record(slab,r);
        for(U32 c=0;c<4;++c) {
            x.digits[c]+=std::popcount(p.mask[c]);x.more[c]+=p.more[c];
        }
    }
#endif
}
inline void weave(const Pages& slab,mesh_tile input,mesh_tile) {
    const auto& x=*tiles::row<Columns>(slab,input,0);
    auto* base=slab.data()+x.output;
    U8 *data[4],*extra[4];
    for(U32 c=0;c<4;++c) {
        data[c]=base;extra[c]=base+x.digits[c];
        base=extra[c]+x.more[c];
    }
    for(const auto& r:records(slab,x)) {
        record(slab,r).channels([&](U32 c,U16,Bytes digit,Bytes carry) {
            copy_bytes(data[c],digit.data(),digit.size());
            data[c]+=digit.size();
            if(!carry.empty()) {
                copy_bytes(extra[c],carry.data(),carry.size());
                extra[c]+=carry.size();
            }
        });
    }
}

struct Track {
    U32 key;
    Fragment* channel[4];
    void disclose(Worker& w,U64 extent,U64 base,U64 width,
                  const Columns& x,Arena& pages,Readers& users) {
        auto mark=w.temporary.mark();
        const auto& slab=w.team->pages();
        auto* data=slab.data()+x.output;
        Placement* placement[4]{};
        for(U32 c=0;c<4;++c) if(x.digits[c])
            placement[c]=w.temporary.make<Placement>(w.temporary,extent,2*x.count);
        for(const auto& r:records(slab,x)) {
            auto& word=record(slab,r);
            for(U32 c=0;c<4;++c) if(auto mask=word.mask[c])
                placement[c]->add(base+r.base+c*width,mask);
        }
        for(U32 c=0;c<4;++c) if(x.digits[c]) {
            auto& f=*(channel[c]=w.output.make<Fragment>());
            f.support=placement[c]->release(Plain{w.output});
            f.digits=ByteRun::published(w.output,{{data,x.digits[c]},&users});
            data+=x.digits[c];
            const Size bytes=x.more[c];
            if(!bytes) continue;
            auto n=ceil_div(bytes,64);
            auto* occupancy=pages.array<U64>(n);
            const auto used=select_octets({data,bytes},data,
                [&](Size i,U64 m){occupancy[i]=m;});
            f.extra={tiles::Run<CarryMask>::published(w.output,{{occupancy,n},bytes,&users}),
                     ByteRun::published(w.output,{{data,used},&users})};
            data+=bytes;
        }
        w.temporary.restore(mark);
    }
};
} // namespace cca::field::program
