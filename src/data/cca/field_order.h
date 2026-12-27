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
// Physical rows are acquired in canonical spatial order and grouped by
// pivot. The group is bounded by the L2 tile, independently of clip size.
struct Ranked {
    U32 tick;
    U64 base;
    const RankWord* word;
};
struct Track {
    U32 key;
    Fragment* channel[4];

    // Size the occupied pages from the small rank headers. Read each
    // producer's payload once, in channel order. This is the last use
    // of producer storage. The output spans are dictionary input too.
    void write(Worker& w,const Vocab* dictionary,U64 extent,U64 base,U64 width,
               std::span<const Ranked> words,Arena& pages,Readers& users) {
        auto mark=w.temporary.mark();
        struct Lane {
            Placement* placement;
            U8 *data,*extra;
            U32 count,bytes;
        } lane[4]{};
        U32 size[4]{},excess[4]{};
#if defined(__aarch64__)
        uint32x4_t digits=vdupq_n_u32(0),more=vdupq_n_u32(0);
        for(const auto& r:words) {
            const auto& p=*r.word;
            auto active=vcnt_u8(vreinterpret_u8_u16(vld1_u16(p.mask)));
            digits=vaddw_u16(digits,vpaddl_u8(active));
            U32 raw;
            std::memcpy(&raw,p.more,sizeof(raw));
            auto lengths=vreinterpret_u8_u32(vdup_n_u32(raw));
            more=vaddw_u16(more,vget_low_u16(vmovl_u8(lengths)));
        }
        vst1q_u32(size,digits);vst1q_u32(excess,more);
#else
        for(const auto& r:words) for(U32 c=0;c<4;++c) {
            size[c]+=std::popcount(r.word->mask[c]);excess[c]+=r.word->more[c];
        }
#endif
        for(U32 c=0;c<4;++c) if(size[c]) {
            auto& l=lane[c];
            l.placement=w.temporary.make<Placement>(w.temporary,extent,2*words.size());
            l.data=pages.array<U8>(Size(size[c])+excess[c]);
            l.extra=l.data+size[c];
        }
        for(const auto& r:words) {
            const auto site=base+r.base;
            r.word->channels([&](U32 c,U16 bits,Bytes digit,Bytes carry) {
                auto& l=lane[c];
                l.placement->add(site+c*width,bits);
                copy_bytes(l.data+l.count,digit.data(),digit.size());
                l.count+=digit.size();
                if(!carry.empty()) {
                    copy_bytes(l.extra+l.bytes,carry.data(),carry.size());
                    l.bytes+=carry.size();
                }
            });
        }
        for(U32 c=0;c<4;++c) if(auto& l=lane[c];l.count) {
            auto& f=*(channel[c]=w.output.make<Fragment>());
            f.support=l.placement->release(Plain{w.output});
            f.digits=ByteRun::published(w.output,clodtok::borrowed(w,dictionary,{l.data,l.count},&users));
            if(!l.bytes) continue;
            auto n=ceil_div(l.bytes,64);
            auto* occupancy=pages.array<U64>(n);
            const auto used=select_octets({l.extra,l.bytes},l.extra,
                [&](Size i,U64 m){occupancy[i]=m;});
            f.extra={tiles::Run<CarryMask>::published(w.output,{{occupancy,n},l.bytes,&users}),
                     ByteRun::published(w.output,clodtok::borrowed(w,dictionary,{l.extra,used},&users))};
        }
        w.temporary.restore(mark);
    }
};
} // namespace cca::field::program
