#pragma once
#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>
#include <bit>
#include <cstdint>
#include <memory>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {
// Each configured feature team is a four-cycle. Label its vertices in
// Gray code so edges flip exactly one bit. Opposite halves of a tensor
// start on different links. Send BF16 leaves, add pairs in FP32, exchange
// those unrounded sums, then distribute the rounded feature result.
//
// A tick uses both full-duplex links. A single vector transfer can contain
// four different strips at consecutive positions in the dependency graph.
class FeatureCycle {
    static constexpr size_t width=1u<<16;
    struct Work {
        uint16_t leaf[2][2*width];
        float pair[2][2*width];
        float other[2][width];
    };
    std::unique_ptr<Work[]> slots;
    int gray=0;
    int channel[2]={-1,-1};

    static void add(const uint16_t* a,const uint16_t* b,float* c,size_t n) {
        size_t i=0;
#if defined(__aarch64__)
        auto widen=[](const uint16_t* x) {
            return vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(x)),16));
        };
        for (;i+4<=n;i+=4) vst1q_f32(c+i,vaddq_f32(widen(a+i),widen(b+i)));
#endif
        for (;i<n;++i)
            c[i]=std::bit_cast<float>(uint32_t(a[i])<<16)+std::bit_cast<float>(uint32_t(b[i])<<16);
    }
    static void finish(const float* a,const float* b,uint16_t* c,size_t n) {
        size_t i=0;
#if defined(__aarch64__)
        for (;i+4<=n;i+=4) {
            auto x=vreinterpretq_u32_f32(vaddq_f32(vld1q_f32(a+i),vld1q_f32(b+i)));
            auto low=vandq_u32(vshrq_n_u32(x,16),vdupq_n_u32(1));
            auto nearest=vaddq_u32(x,vaddq_u32(vdupq_n_u32(0x7fff),low));
            vst1_u16(c+i,vshrn_n_u32(nearest,16));
        }
#endif
        for (;i<n;++i) {
            auto x=std::bit_cast<uint32_t>(a[i]+b[i]);
            c[i]=uint16_t((x+0x7fff+((x>>16)&1))>>16);
        }
    }
    size_t offset(int half) const {return 4*half+2*((gray>>half)&1);}
    size_t part(int half) const {return (gray>>(1-half))&1;}
public:
    void prepare(int rank,const std::vector<int>& peers) {
        gray=rank^(rank>>1);
        for (int bit=0;bit<2;++bit) {
            int peer=rank^(bit?3:1);
            auto i=std::find(peers.begin(),peers.end(),peer);
            if (i==peers.end()) throw std::invalid_argument("four-cycle requires both direct links");
            channel[bit]=int(i-peers.begin());
        }
        slots=std::make_unique_for_overwrite<Work[]>(3);
    }
    template<class Edges,class Transfer>
    void sum(const uint16_t* src,uint16_t* dst,size_t length,Edges& links,Transfer exchange) {
        if (!slots || (length&7)) throw std::invalid_argument("expected complete eight-way feature stripes");
        size_t chunks=(length+8*width-1)/(8*width);
        auto count=[&](size_t i) {return std::min(width,length/8-i*width);};
        for (size_t tick=0;tick<chunks+3;++tick) {
            for (auto& link:links) {link.up.reset();link.down.reset();}
            for (int phase=3;phase>=0;--phase) {
                size_t i=tick-phase;
                if (i>=chunks) continue;
                size_t start=i*8*width,m=count(i);
                auto& w=slots[i%3];
                for (int h=0;h<2;++h) {
                    auto& e=links[channel[(phase==0 || phase==3)?h:1-h]];
                    auto at=offset(h),other=at^2,k=part(h);
                    switch (phase) {
                    case 0:
                        // The POSIX writev descriptor predates const.
                        e.up.add(const_cast<uint16_t*>(src+start+other*m),2*m);
                        e.down.add(w.leaf[h],2*m);
                        break;
                    case 1:
                        e.up.add(w.pair[h]+(1-k)*m,m);
                        e.down.add(w.other[h],m);
                        break;
                    case 2:
                        e.up.add(dst+start+(at+k)*m,m);
                        e.down.add(dst+start+(at+1-k)*m,m);
                        break;
                    default:
                        e.up.add(dst+start+at*m,2*m);
                        e.down.add(dst+start+other*m,2*m);
                    }
                }
            }
            exchange();
            for (int h=0;h<2;++h) {
                if (tick<chunks) {
                    auto& w=slots[tick%3];
                    auto m=count(tick);
                    add(src+tick*8*width+offset(h)*m,w.leaf[h],w.pair[h],2*m);
                }
                if (tick && tick<=chunks) {
                    auto& w=slots[(tick-1)%3];
                    auto m=count(tick-1),k=part(h);
                    finish(w.pair[h]+k*m,w.other[h],dst+(tick-1)*8*width+(offset(h)+k)*m,m);
                }
            }
        }
    }
};
} // namespace
