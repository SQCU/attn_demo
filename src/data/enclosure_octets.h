#pragma once
#include "enclosure_fields.h"

namespace enclosure {
#if defined(__aarch64__) && defined(__AARCH64EL__)
// One 2 KiB table shared by all eight-byte selections. Fill positions belong
// only to the store overlap, never to the logical set of witnesses.
constexpr auto selects=[] {
  std::array<std::array<uint8_t,8>,256> table{};
  for (unsigned i=0;i<table.size();++i) {
    unsigned j=0;
    for (unsigned bits=i;bits;bits&=bits-1)
      table[i][j++]=uint8_t(std::countr_zero(bits));
  }
  return table;
}();

inline void collect_word(uint8_t* dest,const uint8_t* x,const uint8_t* prior,uint64_t bits) {
  auto input=vld1q_u8_x4(x);
  if (prior) {
    auto inherited=vld1q_u8_x4(prior);
    for (unsigned i=0;i<4;++i) input.val[i]=veorq_u8(input.val[i],inherited.val[i]);
  }
  if (bits==UINT64_MAX) {
    vst1q_u8_x4(dest,input);
    return;
  }
  // The count consumed before each write is at most 8 per previous
  // block. All eight stores fit inside the caller's 64-byte window.
  auto take=[&](uint8x8_t values,uint8_t set) {
    auto indices=vld1_u8(selects[set].data());
    vst1_u8(dest,vtbl1_u8(values,indices));
    dest+=std::popcount(set);
  };
#pragma clang loop unroll(full)
  for (unsigned i=0;i<4;++i) {
    take(vget_low_u8(input.val[i]),uint8_t(bits>>(16*i)));
    take(vget_high_u8(input.val[i]),uint8_t(bits>>(16*i+8)));
  }
}
#endif

// A byte inherits the previous byte in its lane, or zero for a plain
// byte field and the first snapshot. The exception list alone is sparse.
inline Rows byte_source(std::span<const uint8_t> x,size_t stride,const Storage& owner) {
  auto r=std::make_shared<Relation>();
  auto& a=r->entries;
  auto delta=[&](size_t j) {return int8_t(x[j]^(stride && j>=stride ? x[j-stride] : 0));};
  if (x.size()<16 || x.size()>UINT32_MAX) {
    for (size_t i=0;i<x.size();++i)
      if (auto d=delta(i)) a.emplace_back(i,d);
    return r;
  }
  Octets col;
  if (!stride && !std::memchr(x.data(),0,x.size())) {
    col.slices.push_back({0,0});
    col.capture(x.data(),x.size(),owner);
    a.take(std::move(col));
    return r;
  }
  // For a start bit h, lower occupied bits in this word have rank
  // popcount(w & (h-1)). A high bit inherited from the preceding word
  // suppresses a false start. No end record or interval merge is needed.
  uint64_t previous=0;
  const size_t total=changed_words(x.data(),x.size(),x.data(),stride,stride ? x.size() : 0,
    [&](size_t base,Witness w,unsigned width,size_t at) {
      auto heads=w.bits&~((w.bits<<1)|previous);
      previous=w.bits>>(width-1);
      if (!w.bits) return;
      if (col.values.size()-at<64) col.values.resize(std::max(at+64,col.values.size()*2));
      auto* dest=reinterpret_cast<uint8_t*>(col.values.data())+at;
      if (heads==w.bits) {
        // Each new witness starts a run. Ranking and gathering are the
        // same walk, including an isolated last bit continued next word.
        for (;heads;heads&=heads-1) {
          auto site=base+std::countr_zero(heads);
          col.slices.push_back({uint32_t(site),uint32_t(at++)});
          *dest++=uint8_t(delta(site));
        }
        return;
      }
      while (heads) {
        auto bit=heads&-heads;
        auto offset=at+std::popcount(w.bits&(bit-1));
        col.slices.push_back({uint32_t(base+std::countr_zero(heads)),uint32_t(offset)});
        heads&=heads-1;
      }
#if defined(__aarch64__) && defined(__AARCH64EL__)
      if (width==64 && w.count>=8) {
        collect_word(dest,x.data()+base,stride && base>=stride ? x.data()+base-stride : nullptr,w.bits);
        return;
      }
#endif
      for (auto set=w.bits;set;set&=set-1)
        *dest++=uint8_t(delta(base+std::countr_zero(set)));
    });
  if (!total) return r;
  col.values.resize(total);
  a.take(std::move(col));
  return r;
}

inline void restore_into(const Relation& r,uint8_t* out,size_t count,size_t stride) {
  if (auto* col=r.entries.octets()) {
    // Only the external byte buffer is dense. Many short changes cost
    // one fill of that buffer and a scatter of the present intervals.
    const bool scattered=col->slices.size()>count/128;
    if (scattered) std::memset(out,0,count);
    auto source=col->body();
    const auto* values=source.data();
    size_t next=0;
    col->each([&](size_t pos,size_t at,size_t n) {
      if (pos>count || n>count-pos) throw invalid_argument("octet run outside source");
      if (!scattered && pos>next) std::memset(out+next,0,pos-next);
#if defined(__aarch64__) && defined(__AARCH64EL__)
      // A later run overwrites any bytes covered by the spare lanes.
      // Only the final concrete output is dense. Fill all other lanes
      // with the inherited residual, never with bytes from the next run.
      if (!stride && n<=16 && source.size()-at>=16 && count-pos>=16) {
        constexpr uint8x16_t index={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
        auto x=vld1q_u8(reinterpret_cast<const uint8_t*>(values+at));
        vst1q_u8(out+pos,vandq_u8(x,vcltq_u8(index,vdupq_n_u8(uint8_t(n)))));
      } else
#endif
      if (n==1) out[pos]=uint8_t(values[at]);
      else std::memcpy(out+pos,values+at,n);
      next=pos+n;
    });
    if (!scattered && count>next) std::memset(out+next,0,count-next);
  } else {
    if (count) std::memset(out,0,count);
    r.entries.visit([&](const auto& entries) {
      for (size_t i=0;i<entries.size();++i) {
        auto [j,v]=entries[i];
        if (j>=count) throw invalid_argument("octet outside source");
        out[j]=uint8_t(v);
      }
    });
  }
  if (stride) {
    size_t j=stride;
#if defined(__aarch64__) && defined(__AARCH64EL__)
    if (stride>=16) for (;j+16<=count;j+=16)
      vst1q_u8(out+j,veorq_u8(vld1q_u8(out+j),vld1q_u8(out+j-stride)));
#endif
    for (;j<count;++j) out[j]^=out[j-stride];
  }
}

} // namespace enclosure
