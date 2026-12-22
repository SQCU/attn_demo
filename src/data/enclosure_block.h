// Physical library blocks have 64 frequency positions. The relation needs
// only the set of present positions. A sign or magnitude never takes part
// in this projection except through exact comparison with zero.
#pragma once
#include <cstdint>
#include <type_traits>
#if defined(__aarch64__) && defined(__AARCH64EL__)
#include <arm_neon.h>
#endif

namespace enclosure {
template<class Coeff>
inline uint64_t block_support(const Coeff* data) {
  uint64_t mask=0;
#if defined(__aarch64__) && defined(__AARCH64EL__)
  if constexpr (std::is_same_v<Coeff,int16_t>) {
    constexpr uint8x8_t weights={1,2,4,8,16,32,64,128};
    for (unsigned i=0;i<64;i+=8) {
      auto empty=vmovn_u16(vceqzq_s16(vld1q_s16(data+i)));
      mask|=uint64_t(vaddv_u8(vbic_u8(weights,empty)))<<i;
    }
    return mask;
  }
#endif
  for (unsigned i=0;i<64;++i) mask|=uint64_t(data[i]!=0)<<i;
  return mask;
}
} // namespace enclosure
