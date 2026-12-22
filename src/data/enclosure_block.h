// Compute the residual support before allocating addresses. The local
// 64-lane word is transient. Neither the grammar nor the domain has tiles.
#pragma once
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <type_traits>
#if defined(__aarch64__) && defined(__AARCH64EL__)
#include <arm_neon.h>
#endif

namespace enclosure {
struct Witness {
  uint64_t bits;
  unsigned count;
};

#if defined(__aarch64__) && defined(__AARCH64EL__)
inline Witness occupancy(uint8x16_t a,uint8x16_t b,uint8x16_t c,uint8x16_t d) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
  // Two rows of eight 0/1 witnesses times the [bit weight, 1] columns.
  // UMMLA holds the RHS as two columns. Accumulate exactly in u32.
  constexpr uint8x16_t rhs={1,2,4,8,16,32,64,128,1,1,1,1,1,1,1,1};
  auto product=[&](uint8x16_t v) {
    return vmmlaq_u32(vdupq_n_u32(0),vminq_u8(v,vdupq_n_u8(1)),rhs);
  };
  auto pair=[&](uint8x16_t x,uint8x16_t y) {
    return vmovn_u16(vcombine_u16(vmovn_u32(product(x)),vmovn_u32(product(y))));
  };
  auto x=pair(a,b),y=pair(c,d);
  auto masks=vuzp1_u8(x,y),counts=vuzp2_u8(x,y);
  return {vget_lane_u64(vreinterpret_u64_u8(masks),0),vaddv_u8(counts)};
#else
  auto group=[](uint8x16_t v)->uint64_t {
    constexpr uint8x8_t weights={1,2,4,8,16,32,64,128};
    auto zero=vceqzq_u8(v);
    return vaddv_u8(vbic_u8(weights,vget_low_u8(zero))) |
          (vaddv_u8(vbic_u8(weights,vget_high_u8(zero)))<<8);
  };
  auto bits=group(a)|(group(b)<<16)|(group(c)<<32)|(group(d)<<48);
  return {bits,unsigned(std::popcount(bits))};
#endif
}
#endif

template<class Coeff>
inline Witness block_witness(const Coeff* data) {
#if defined(__aarch64__) && defined(__AARCH64EL__)
  if constexpr (std::is_same_v<Coeff,int16_t>) {
    auto pack=[](const int16_t* v) {
      // Unsigned saturation preserves precisely the zero predicate,
      // including a negative number with a zero low byte.
      auto eight=[](const int16_t* p) {return vqmovn_u16(vreinterpretq_u16_s16(vld1q_s16(p)));};
      return vcombine_u8(eight(v),eight(v+8));
    };
    return occupancy(pack(data),pack(data+16),pack(data+32),pack(data+48));
  }
#endif
  uint64_t mask=0;
  for (unsigned i=0;i<64;++i) mask|=uint64_t(data[i]!=0)<<i;
  return {mask,unsigned(std::popcount(mask))};
}

template<class Coeff>
inline uint64_t block_support(const Coeff* data) {return block_witness(data).bits;}

inline Witness changed_word(const uint8_t* v,const uint8_t* base) {
#if defined(__aarch64__) && defined(__AARCH64EL__)
  auto a=vld1q_u8_x4(v);
  if (base) {
    auto b=vld1q_u8_x4(base);
    for (unsigned i=0;i<4;++i) a.val[i]=veorq_u8(a.val[i],b.val[i]);
  }
  return occupancy(a.val[0],a.val[1],a.val[2],a.val[3]);
#else
  uint64_t mask=0;
  for (unsigned i=0;i<64;++i) mask|=uint64_t(v[i]!=(base?base[i]:0))<<i;
  return {mask,unsigned(std::popcount(mask))};
#endif
}

// At most 64 transient comparisons. The callback sees the exact starting
// rank even if the current word starts in the middle of a changed interval.
template<class Emit>
inline size_t changed_words(const uint8_t* v,size_t n,const uint8_t* prior,
                            size_t offset,size_t inherited,Emit emit) {
  size_t total=0;
  auto consume=[&](size_t at,Witness w,unsigned width) {
    emit(at,w,width,total);
    total+=w.count;
  };
  auto piece=[&](size_t start,size_t stop,const uint8_t* base) {
    size_t j=start;
    for (;stop-j>=64;j+=64) consume(j,changed_word(v+j,base?base+(j-start):nullptr),64);
    if (j==stop) return;
    uint64_t mask=0;
    for (size_t i=j;i<stop;++i)
      mask|=uint64_t(v[i]!=(base?base[i-start]:0))<<(i-j);
    consume(j,{mask,unsigned(std::popcount(mask))},unsigned(stop-j));
  };
  offset=std::min(n,offset);
  inherited=std::min(n-offset,inherited);
  piece(0,offset,nullptr);
  piece(offset,offset+inherited,prior);
  piece(offset+inherited,n,nullptr);
  return total;
}

// Report only maximal changed runs. An open tail is carried across words
// and the boundary between inherited and newly introduced positions.
template<class Emit>
inline size_t changed_runs(const uint8_t* v,size_t n,const uint8_t* prior,
                           size_t offset,size_t inherited,Emit emit) {
  size_t first=0;
  bool open=false;
  auto consume=[&](size_t at,Witness w,unsigned width,size_t) {
    // If no two witnesses touch and neither edge can be open, each
    // witness is already both ends of one complete changed interval.
    // Its width is a constant even when one of its neighbours is a
    // register boundary. A tail bit still needs the next word.
    if (!open && !(w.bits&((w.bits<<1)|(uint64_t(1)<<(width-1))))) {
      for (auto bits=w.bits;bits;bits&=bits-1)
        emit(at+std::countr_zero(bits),size_t(1));
      return;
    }
    uint64_t edges=w.bits^((w.bits<<1)|uint64_t(open));
    if (width<64) edges&=(uint64_t(1)<<width)-1;
    while (edges) {
      auto i=at+std::countr_zero(edges);
      if (open) emit(first,i-first);
      else first=i;
      open=!open;
      edges&=edges-1;
    }
  };
  auto total=changed_words(v,n,prior,offset,inherited,consume);
  if (open) emit(first,n-first);
  return total;
}
} // namespace enclosure
