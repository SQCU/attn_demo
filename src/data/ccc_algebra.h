// Register-native Void-Algebra Closure Codec (CCA3).
//
// Pure nested Bricken enclosure calculus — zero StageDesc, zero HeaderDesc,
// zero parent-index pointers, zero encoding enums, zero coroutines, zero exceptions:
//
//   stream    = "CCA3"  enclosure*  [0x00]
//   enclosure = mark(u8, bits 0..6, bit7==0, !=0)
//                 [ varint(extent)         ]  if mark & BIT_EXTENT  (0x01)
//                 [ val_spec(u8)           ]  if mark & BIT_SPEC    (0x02)
//                 [ varint(meta_len) meta  ]  if mark & BIT_META    (0x04)
//                 [ 64-ary support pyramid ]  if mark & BIT_SUPPORT (0x08)
//                 [ packed values          ]  if mark & BIT_VALUES  (0x10)
//                 enclosure*                  if !(mark & BIT_LEAF) (0x20)
//               [ 0x00 ]                      if !(mark & BIT_LEAF)
//
// Bricken Pervasion: any omitted operand (extent, val_spec, meta, active sites)
// is inherited directly from the enclosing stack frame (0 extra bytes).
// BIT_ACCUM (0x40) with BIT_SUPPORT unions newly-occupied sites onto the scope's
// active site set for nested progressive bit-plane refinement children.
// Void omission: 0-bit in pyramid omits all descendants (0 B); pruning any child
// enclosure is literal contiguous byte-slice deletion [wire_lo, wire_hi) with
// zero re-encoding and zero parent-index renumbering.
// Q50 1-level unenclosure: any claim violation pops one enclosure frame cleanly
// back to its enclosing parent's body, lifting only violated bytes as SPAN_LITERAL.
//
// Compiles cleanly with -std=c++20 -fno-exceptions -fno-rtti.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__aarch64__) && defined(__AARCH64EL__)
#include <arm_neon.h>
#endif

namespace cca {

using U8  = uint8_t;
using U16 = uint16_t;
using U32 = uint32_t;
using U64 = uint64_t;
using I64 = int64_t;

// ---------------------------------------------------------------------------
// 1. Wire Constants, Bit-Marks & Varint Helpers
// ---------------------------------------------------------------------------

static constexpr U8  kMagic[4]        = {'C', 'C', 'A', '3'};
static constexpr U64 kMaxExtent       = U64(1) << 54; // <= 9 levels of 64-ary pyramid
static constexpr U64 kMaxDenseRestore = 64ULL << 20;  // 64 MiB dense-restore credit cap
static constexpr U32 kMaxLevels       = 9;
static constexpr U32 kMaxMeta         = 65535;
static constexpr U32 kMaxDepth        = 256;          // POD pushdown stack depth
static constexpr U32 kNoParent        = UINT32_MAX;   // root-level enclosure (derived, never on wire)
static constexpr U32 kMaxPieceLen     = 64;           // max CCV1 piece width (Land/clodgram)

static constexpr U8  kClose       = 0x00;         // Unmark / close one enclosure (or stream)
static constexpr U8  BIT_EXTENT   = 0x01;         // varint(extent) follows
static constexpr U8  BIT_SPEC     = 0x02;         // val_spec(u8) follows
static constexpr U8  BIT_META     = 0x04;         // varint(meta_len) + meta follows
static constexpr U8  BIT_SUPPORT  = 0x08;         // 64-ary bit-vector pyramid follows
static constexpr U8  BIT_VALUES   = 0x10;         // packed values follow
static constexpr U8  BIT_LEAF     = 0x20;         // self-closing leaf (0 trailing 0x00 bytes)
static constexpr U8  BIT_ACCUM    = 0x40;         // union BIT_SUPPORT sites onto inherited scope sites

// val_spec(u8): bits 0..2 = width_code in {0..7} -> bit_width in {0,1,2,4,8,16,32,64}
//               bit  3    = signed_zigzag (0=raw unsigned, 1=zigzag signed)
//               bit  4    = observed_zero (standard zigzag 0->0 when explicit sparse_sites admit 0)
//               bit  5    = BIT_PRIOR_XOR (differential lane XOR pervasion against prior_bytes)
//               bits 6..7 = 0 (reserved; nonzero triggers Q50 1-level unenclosure)
static constexpr U8  kSpecWidthMask       = 0x07;
static constexpr U8  kSpecSignedBit       = 0x08;
static constexpr U8  kSpecObservedZeroBit = 0x10;
static constexpr U8  BIT_PRIOR_XOR        = 0x20;
static constexpr U8  kSpecValidMask       = 0x3F;

static constexpr U8 kWidthFromCode[8] = {0, 1, 2, 4, 8, 16, 32, 64};

static inline U8 make_val_spec(U8 bit_width, bool is_signed,
                               bool observed_zero = false,
                               bool prior_xor = false) noexcept {
  U8 code = 0;
  switch (bit_width) {
    case 0:  code = 0; break;
    case 1:  code = 1; break;
    case 2:  code = 2; break;
    case 4:  code = 3; break;
    case 8:  code = 4; break;
    case 16: code = 5; break;
    case 32: code = 6; break;
    default: code = 7; break;
  }
  return U8(code
            | (is_signed ? kSpecSignedBit : 0u)
            | (observed_zero ? kSpecObservedZeroBit : 0u)
            | (prior_xor ? BIT_PRIOR_XOR : 0u));
}

static inline U8 spec_bit_width(U8 spec) noexcept { return kWidthFromCode[spec & kSpecWidthMask]; }
static inline bool spec_is_signed(U8 spec) noexcept { return (spec & kSpecSignedBit) != 0; }
static inline bool spec_observed_zero(U8 spec) noexcept { return (spec & kSpecObservedZeroBit) != 0; }
static inline bool spec_prior_xor(U8 spec) noexcept { return (spec & BIT_PRIOR_XOR) != 0; }

// Compact <64-site root support mask byte width:
//   extent == 1 && (mark & BIT_VALUES) -> 0 bytes (implicit occupied site {0})
//   extent <= 64                       -> ceil(extent / 8) LE bytes
//   extent > 64                        -> 8 bytes (standard 64-ary root word)
static inline U32 root_support_bytes(U64 extent, U8 mark) noexcept {
  if (extent == 0) return 0;
  if (extent == 1 && (mark & BIT_VALUES)) return 0;
  if (extent <= 64) return U32((extent + 7) >> 3);
  return 8;
}

static inline U64 splitmix64(U64 x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

constexpr U32 fourcc(char a, char b, char c, char d) noexcept {
  return U32(U8(a)) | (U32(U8(b)) << 8) | (U32(U8(c)) << 16) | (U32(U8(d)) << 24);
}

static inline void append_varint(U64 v, std::vector<U8>& out) {
  while (v >= 0x80u) {
    out.push_back(U8((v & 0x7Fu) | 0x80u));
    v >>= 7;
  }
  out.push_back(U8(v));
}

static inline U32 pyramid_height(U64 extent) noexcept {
  if (extent <= 64) return 1;
  U32 h = 1;
  U64 cap = 64;
  while (cap < extent && h < kMaxLevels) {
    cap <<= 6;
    ++h;
  }
  return h;
}

static inline U64 valid_tail_mask(U64 extent, U64 base, U32 shift) noexcept {
  if (base >= extent) return 0;
  const U64 rem = extent - base;
  const U64 step = U64(1) << shift;
  const U64 lanes = (rem + step - 1) >> shift;
  return lanes >= 64 ? ~U64(0) : ((U64(1) << lanes) - 1);
}

static inline U64 zigzag_std_encode(I64 v) noexcept {
  return (U64(v) << 1) ^ U64(v >> 63);
}

static inline I64 zigzag_std_decode(U64 u) noexcept {
  return I64((u >> 1) ^ (~(u & 1) + 1));
}

static inline U64 zigzag_nz_encode(I64 v) noexcept {
  if (v == 0) return 0; // guard: NEVER underflow to UINT64_MAX
  const U64 z = (U64(v) << 1) ^ U64(v >> 63);
  return z - 1;
}

static inline I64 zigzag_nz_decode(U64 u) noexcept {
  const U64 z = u + 1;
  return I64((z >> 1) ^ (~(z & 1) + 1));
}

static inline U8 min_power2_width(U64 max_code, bool nonempty) noexcept {
  if (!nonempty) return 0;
  const unsigned bits = max_code ? unsigned(std::bit_width(max_code)) : 1u;
  if (bits <= 1) return 1;
  if (bits <= 2) return 2;
  if (bits <= 4) return 4;
  if (bits <= 8) return 8;
  if (bits <= 16) return 16;
  if (bits <= 32) return 32;
  return 64;
}

static inline U16 load_le16(const U8* p) noexcept { U16 v; std::memcpy(&v, p, 2); return v; }
static inline U32 load_le32(const U8* p) noexcept { U32 v; std::memcpy(&v, p, 4); return v; }
static inline U64 load_le64(const U8* p) noexcept { U64 v; std::memcpy(&v, p, 8); return v; }
static inline void store_le16(U8* p, U16 v) noexcept { std::memcpy(p, &v, 2); }
static inline void store_le32(U8* p, U32 v) noexcept { std::memcpy(p, &v, 4); }
static inline void store_le64(U8* p, U64 v) noexcept { std::memcpy(p, &v, 8); }

// ---------------------------------------------------------------------------
// 2. SIMD Bit-Vector & Bit-Packing Kernels (Branchless Hot Loops)
// ---------------------------------------------------------------------------

static inline U64 popcnt_sum_words(const U8* p, U64 n_words) noexcept {
  U64 sum = 0;
  U64 i = 0;
#if defined(__aarch64__) && defined(__AARCH64EL__)
  uint64x2_t acc = vdupq_n_u64(0);
  for (; i + 8 <= n_words; i += 8) {
    uint8x16_t b0 = vcntq_u8(vld1q_u8(p + i * 8));
    uint8x16_t b1 = vcntq_u8(vld1q_u8(p + i * 8 + 16));
    uint8x16_t b2 = vcntq_u8(vld1q_u8(p + i * 8 + 32));
    uint8x16_t b3 = vcntq_u8(vld1q_u8(p + i * 8 + 48));
    uint8x16_t s01 = vaddq_u8(b0, b1);
    uint8x16_t s23 = vaddq_u8(b2, b3);
    uint16x8_t s16 = vaddl_u8(vget_low_u8(s01), vget_high_u8(s01));
    s16 = vaddw_u8(s16, vget_low_u8(s23));
    s16 = vaddw_u8(s16, vget_high_u8(s23));
    acc = vpadalq_u32(acc, vpaddlq_u16(s16));
  }
  sum = vgetq_lane_u64(acc, 0) + vgetq_lane_u64(acc, 1);
#endif
  for (; i < n_words; ++i) sum += U64(std::popcount(load_le64(p + i * 8)));
  return sum;
}

static inline U64 nonzero_mask_u8_64(const U8* p, U64 n) noexcept {
  if (n == 64) {
#if defined(__aarch64__) && defined(__AARCH64EL__)
    static constexpr uint8x16_t kBitPos = {
        1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    auto lane16 = [&](const U8* q) -> U64 {
      uint8x16_t nz = vtstq_u8(vld1q_u8(q), vdupq_n_u8(0xFF));
      uint8x16_t b  = vandq_u8(nz, kBitPos);
      U64 lo = vaddv_u8(vget_low_u8(b));
      U64 hi = vaddv_u8(vget_high_u8(b));
      return lo | (hi << 8);
    };
    return lane16(p) | (lane16(p + 16) << 16) | (lane16(p + 32) << 32) | (lane16(p + 48) << 48);
#endif
  }
  U64 mask = 0;
  for (U64 k = 0; k < n; ++k) mask |= U64(p[k] != 0) << k;
  return mask;
}

static inline U64 nonzero_mask_i64_64(const I64* p, U64 n) noexcept {
  U64 mask = 0;
  for (U64 k = 0; k < n; ++k) mask |= U64(p[k] != 0) << k;
  return mask;
}

static inline U64 nonzero_mask_u64_64(const U64* p, U64 n) noexcept {
  U64 mask = 0;
  for (U64 k = 0; k < n; ++k) mask |= U64(p[k] != 0) << k;
  return mask;
}

static inline void pack_codes(const U64* codes, U64 n, U8 b, std::vector<U8>& out) noexcept {
  if (!n || !b) return;
  const U64 bytes = (n * b + 7) >> 3;
  const size_t base = out.size();
  out.resize(base + bytes, 0);
  U8* dst = out.data() + base;
  switch (b) {
    case 8:
      for (U64 i = 0; i < n; ++i) dst[i] = U8(codes[i]);
      return;
    case 16:
      for (U64 i = 0; i < n; ++i) store_le16(dst + i * 2, U16(codes[i]));
      return;
    case 32:
      for (U64 i = 0; i < n; ++i) store_le32(dst + i * 4, U32(codes[i]));
      return;
    case 64:
      for (U64 i = 0; i < n; ++i) store_le64(dst + i * 8, codes[i]);
      return;
    case 4: {
      U64 i = 0;
      for (; i + 1 < n; i += 2) dst[i >> 1] = U8((codes[i] & 0xFu) | ((codes[i + 1] & 0xFu) << 4));
      if (i < n) dst[i >> 1] = U8(codes[i] & 0xFu);
      return;
    }
    case 2: {
      for (U64 i = 0; i < n; ++i) dst[i >> 2] |= U8((codes[i] & 3u) << ((i & 3u) * 2u));
      return;
    }
    case 1: {
      for (U64 i = 0; i < n; ++i) dst[i >> 3] |= U8((codes[i] & 1u) << (i & 7u));
      return;
    }
    default: return;
  }
}

static inline void unpack_values(const U8* src, U64 n, U8 spec, I64* dst) noexcept {
  const U8 b = spec_bit_width(spec);
  const bool is_signed = spec_is_signed(spec);
  const bool obs_zero  = spec_observed_zero(spec);
  if (!n) return;
  if (b == 0) {
    const I64 v = (is_signed && !obs_zero) ? zigzag_nz_decode(0) : 0;
    for (U64 i = 0; i < n; ++i) dst[i] = v;
    return;
  }
  auto store = [&](U64 i, U64 u) noexcept {
    dst[i] = is_signed ? (obs_zero ? zigzag_std_decode(u) : zigzag_nz_decode(u)) : I64(u);
  };
  switch (b) {
    case 8:
      if (!is_signed) {
        for (U64 i = 0; i < n; ++i) dst[i] = I64(src[i]);
      } else if (obs_zero) {
        for (U64 i = 0; i < n; ++i) dst[i] = zigzag_std_decode(src[i]);
      } else {
        for (U64 i = 0; i < n; ++i) dst[i] = zigzag_nz_decode(src[i]);
      }
      return;
    case 16:
      for (U64 i = 0; i < n; ++i) store(i, load_le16(src + i * 2));
      return;
    case 32:
      for (U64 i = 0; i < n; ++i) store(i, load_le32(src + i * 4));
      return;
    case 64:
      for (U64 i = 0; i < n; ++i) store(i, load_le64(src + i * 8));
      return;
    case 4: {
      U64 i = 0;
      for (; i + 1 < n; i += 2) {
        const U8 byte = src[i >> 1];
        store(i, byte & 0xFu);
        store(i + 1, byte >> 4);
      }
      if (i < n) store(i, src[i >> 1] & 0xFu);
      return;
    }
    case 2:
      for (U64 i = 0; i < n; ++i) store(i, (src[i >> 2] >> ((i & 3u) * 2u)) & 3u);
      return;
    case 1:
      for (U64 i = 0; i < n; ++i) store(i, (src[i >> 3] >> (i & 7u)) & 1u);
      return;
    default: return;
  }
}

// ---------------------------------------------------------------------------
// 3. Encoder: Pure Nested Void-Algebra Enclosures (Bricken Pervasion)
// ---------------------------------------------------------------------------

struct ScopeBindings {
  U64 extent   = 0;
  U8  val_spec = 0xFF; // sentinel: unset at stream root
  bool has_ext = false;
};

struct EnclosureSpec {
  U64 extent = 0;
  bool has_extent = false;
  bool is_signed = false;
  bool observed_zero = false;
  bool prior_xor = false;
  U8 bit_width = 0xFF;  // 0xFF = auto-select min power-of-2; 0xFE = inherit from parent
  bool accum_support = false;
  bool emit_support = true;
  bool emit_values = true;
  std::span<const U8>  meta;
  std::span<const U8>  raw_bytes;
  std::span<const U8>  prior_bytes;
  std::span<const I64> dense_i64;
  std::span<const U64> sparse_sites;
  std::span<const I64> sparse_values;
  std::vector<EnclosureSpec> children;
};

static inline void emit_pyramid_sparse(
    U64 N, std::span<const U64> sites, std::vector<U8>& out, U32 root_bytes = 8) {
  const U32 H = pyramid_height(N);
  if (H == 1) {
    U64 mask = 0;
    for (U64 site : sites) {
      if (site < 64) mask |= U64(1) << site;
    }
    for (U32 b = 0; b < root_bytes; ++b) out.push_back(U8((mask >> (b * 8)) & 0xFFu));
    return;
  }
  struct Node { U64 idx; U64 mask; };
  std::vector<Node> cur;
  for (U64 site : sites) {
    const U64 widx = site >> 6;
    const U64 bit  = U64(1) << (site & 63);
    if (cur.empty() || cur.back().idx != widx) cur.push_back({widx, bit});
    else cur.back().mask |= bit;
  }
  std::array<std::vector<U64>, kMaxLevels> compact;
  for (U32 l = 0; l < H; ++l) {
    if (l + 1 == H) {
      compact[l].push_back(cur.empty() ? U64(0) : cur[0].mask);
      break;
    }
    compact[l].reserve(cur.size());
    std::vector<Node> next;
    for (auto [idx, m] : cur) {
      compact[l].push_back(m);
      const U64 pidx = idx >> 6;
      const U64 pbit = U64(1) << (idx & 63);
      if (next.empty() || next.back().idx != pidx) next.push_back({pidx, pbit});
      else next.back().mask |= pbit;
    }
    cur.swap(next);
  }
  for (U32 l = H; l-- > 0;) {
    const size_t base = out.size();
    out.resize(base + compact[l].size() * 8);
    for (size_t j = 0; j < compact[l].size(); ++j)
      store_le64(out.data() + base + j * 8, compact[l][j]);
  }
}

static inline void emit_pyramid_dense_levels(
    U32 H, std::array<std::vector<U64>, kMaxLevels>& levels, std::vector<U8>& out, U32 root_bytes = 8) {
  if (H == 1) {
    const U64 mask = levels[0].empty() ? U64(0) : levels[0][0];
    for (U32 b = 0; b < root_bytes; ++b) out.push_back(U8((mask >> (b * 8)) & 0xFFu));
    return;
  }
  for (U32 l = 0; l + 1 < H; ++l) {
    const auto& child = levels[l];
    const U64 pw = (child.size() + 63) >> 6;
    levels[l + 1].resize(pw);
    for (U64 w = 0; w < pw; ++w) {
      const U64 base = w << 6;
      const U64 len  = std::min<U64>(64, child.size() - base);
      levels[l + 1][w] = nonzero_mask_u64_64(child.data() + base, len);
    }
  }
  for (U32 l = H; l-- > 0;) {
    if (l + 1 == H) {
      const size_t base = out.size();
      out.resize(base + 8);
      store_le64(out.data() + base, levels[l][0]);
      if (levels[l][0] == 0) break; // explicit void: emit 0 child words!
    } else {
      for (U64 m : levels[l]) {
        if (m) {
          const size_t base = out.size();
          out.resize(base + 8);
          store_le64(out.data() + base, m);
        }
      }
    }
  }
}

static inline void append_enclosure(
    const EnclosureSpec& enc,
    const ScopeBindings& inherited,
    std::vector<U8>& wire) {
  const U64 eff_ext = enc.has_extent ? enc.extent : inherited.extent;
  const bool need_ext = !inherited.has_ext || eff_ext != inherited.extent;
  const bool explicit_bw = (enc.bit_width != 0xFF && enc.bit_width != 0xFE);
  const bool inherit_spec = (enc.bit_width == 0xFE && inherited.val_spec != 0xFF);

  std::vector<U8> sup_body, octets;
  std::vector<U64> codes;
  U8 eff_bw = 0;
  bool eff_signed   = inherit_spec ? spec_is_signed(inherited.val_spec) : enc.is_signed;
  bool eff_obs_zero = inherit_spec ? spec_observed_zero(inherited.val_spec) : enc.observed_zero;
  bool eff_prior_xor = inherit_spec ? spec_prior_xor(inherited.val_spec)
                                    : (enc.prior_xor || !enc.prior_bytes.empty());
  bool actually_has_support = false;
  bool actually_has_values  = false;

  const auto code_width = [&](U64 peak) {
    if (!inherit_spec && !explicit_bw) return min_power2_width(peak, !codes.empty());
    const U8 spec = inherit_spec ? inherited.val_spec : make_val_spec(enc.bit_width, eff_signed);
    return std::max(spec_bit_width(spec), min_power2_width(peak, peak != 0));
  };

  if (enc.emit_support && eff_ext > 0 &&
      (!enc.raw_bytes.empty() || !enc.dense_i64.empty() ||
       !enc.sparse_sites.empty() || enc.emit_values)) {
    actually_has_support = true;
    const U32 H = pyramid_height(eff_ext);
    if (!enc.raw_bytes.empty()) {
      std::array<std::vector<U64>, kMaxLevels> levels;
      const U64 leaf_words = (eff_ext + 63) >> 6;
      levels[0].resize(leaf_words);
      octets.reserve(eff_ext);
      if (!enc.prior_bytes.empty()) eff_prior_xor = true;
      const bool use_prior = eff_prior_xor;
      for (U64 w = 0; w < leaf_words; ++w) {
        const U64 base = w << 6;
        const U64 len  = std::min<U64>(64, eff_ext - base);
        if (!use_prior) {
          const U64 m  = nonzero_mask_u8_64(enc.raw_bytes.data() + base, len);
          levels[0][w] = m;
          U64 bits = m;
          while (bits) {
            const unsigned k = unsigned(std::countr_zero(bits));
            octets.push_back(enc.raw_bytes[base + k]);
            bits &= bits - 1;
          }
        } else {
          U8 xbuf[64];
          for (U64 k = 0; k < len; ++k) {
            const U64 idx = base + k;
            const U8 pv = (idx < enc.prior_bytes.size()) ? enc.prior_bytes[idx] : 0;
            const U8 rv = (idx < enc.raw_bytes.size()) ? enc.raw_bytes[idx] : 0;
            xbuf[k] = U8(rv ^ pv);
          }
          const U64 m  = nonzero_mask_u8_64(xbuf, len);
          levels[0][w] = m;
          U64 bits = m;
          while (bits) {
            const unsigned k = unsigned(std::countr_zero(bits));
            octets.push_back(xbuf[k]);
            bits &= bits - 1;
          }
        }
      }
      actually_has_values = enc.emit_values && !octets.empty();
      const U32 rbytes = (H == 1) ? root_support_bytes(eff_ext, actually_has_values ? U8(BIT_SUPPORT | BIT_VALUES) : BIT_SUPPORT) : 8u;
      emit_pyramid_dense_levels(H, levels, sup_body, rbytes);
      if (!explicit_bw) {
        eff_signed = false;
        eff_bw = inherit_spec ? spec_bit_width(inherited.val_spec) : U8(8);
      } else {
        eff_bw = enc.bit_width;
      }
    } else if (!enc.dense_i64.empty()) {
      std::array<std::vector<U64>, kMaxLevels> levels;
      const U64 leaf_words = (eff_ext + 63) >> 6;
      levels[0].resize(leaf_words);
      U64 max_code = 0;
      for (U64 w = 0; w < leaf_words; ++w) {
        const U64 base = w << 6;
        const U64 len  = std::min<U64>(64, eff_ext - base);
        const U64 m    = nonzero_mask_i64_64(enc.dense_i64.data() + base, len);
        levels[0][w]   = m;
        U64 bits = m;
        while (bits) {
          const unsigned k = unsigned(std::countr_zero(bits));
          const I64 v = enc.dense_i64[base + k];
          const U64 c = eff_signed ? (eff_obs_zero ? zigzag_std_encode(v) : zigzag_nz_encode(v)) : U64(v);
          max_code = std::max(max_code, c);
          codes.push_back(c);
          bits &= bits - 1;
        }
      }
      actually_has_values = enc.emit_values && !codes.empty();
      const U32 rbytes = (H == 1) ? root_support_bytes(eff_ext, actually_has_values ? U8(BIT_SUPPORT | BIT_VALUES) : BIT_SUPPORT) : 8u;
      emit_pyramid_dense_levels(H, levels, sup_body, rbytes);
      eff_bw = code_width(max_code);
    } else {
      // Sparse (including empty void pyramid when sparse_sites is empty).
      if (eff_signed && !eff_obs_zero) {
        for (size_t i = 0; i < enc.sparse_sites.size(); ++i) {
          const I64 v = (i < enc.sparse_values.size()) ? enc.sparse_values[i] : 0;
          if (v == 0) { eff_obs_zero = true; break; }
        }
      }
      U64 max_code = 0;
      codes.reserve(enc.sparse_sites.size());
      for (size_t i = 0; i < enc.sparse_sites.size(); ++i) {
        const I64 v = (i < enc.sparse_values.size()) ? enc.sparse_values[i] : 0;
        const U64 c = eff_signed ? (eff_obs_zero ? zigzag_std_encode(v) : zigzag_nz_encode(v)) : U64(v);
        max_code = std::max(max_code, c);
        codes.push_back(c);
      }
      actually_has_values = enc.emit_values && !codes.empty();
      const U32 rbytes = (H == 1) ? root_support_bytes(eff_ext, actually_has_values ? U8(BIT_SUPPORT | BIT_VALUES) : BIT_SUPPORT) : 8u;
      emit_pyramid_sparse(eff_ext, enc.sparse_sites, sup_body, rbytes);
      eff_bw = code_width(max_code);
    }
  } else if (!enc.emit_support && enc.emit_values && !enc.sparse_values.empty()) {
    // Inherited-support value enclosure (e.g. progressive bit-plane refinement!):
    // 0 support pyramid bytes!
    actually_has_values = true;
    if (eff_signed && !eff_obs_zero)
      eff_obs_zero = std::find(enc.sparse_values.begin(), enc.sparse_values.end(), I64(0)) != enc.sparse_values.end();
    U64 max_code = 0;
    codes.resize(enc.sparse_values.size());
    for (size_t i = 0; i < enc.sparse_values.size(); ++i) {
      const I64 v = enc.sparse_values[i];
      codes[i] = eff_signed ? (eff_obs_zero ? zigzag_std_encode(v) : zigzag_nz_encode(v)) : U64(v);
      max_code = std::max(max_code, codes[i]);
    }
    eff_bw = code_width(max_code);
  } else {
    // Pure container / empty enclosure (may still set inherited val_spec!).
    if (explicit_bw) {
      eff_bw = enc.bit_width;
    } else if (inherited.val_spec != 0xFF) {
      eff_bw = spec_bit_width(inherited.val_spec);
      eff_signed = spec_is_signed(inherited.val_spec);
      eff_obs_zero = spec_observed_zero(inherited.val_spec);
      eff_prior_xor = spec_prior_xor(inherited.val_spec);
    }
  }

  const U8 eff_spec = make_val_spec(eff_bw, eff_signed, eff_obs_zero, eff_prior_xor);
  const bool force_spec = explicit_bw || eff_prior_xor || (eff_obs_zero && !inherit_spec);
  const bool need_spec = (actually_has_values || force_spec) &&
                         (eff_spec != inherited.val_spec);
  const bool is_leaf = enc.children.empty();

  U8 mark = 0;
  if (need_ext)                mark |= BIT_EXTENT;
  if (need_spec)               mark |= BIT_SPEC;
  if (!enc.meta.empty())       mark |= BIT_META;
  if (actually_has_support)    mark |= BIT_SUPPORT;
  if (actually_has_values)     mark |= BIT_VALUES;
  if (is_leaf)                 mark |= BIT_LEAF;
  if (enc.accum_support && actually_has_support) mark |= BIT_ACCUM;
  if (mark == 0)               mark = BIT_EXTENT; // non-leaf repeating its inherited extent

  wire.push_back(mark);
  if (mark & BIT_EXTENT) append_varint(eff_ext, wire);
  if (mark & BIT_SPEC)   wire.push_back(eff_spec);
  if (mark & BIT_META) {
    append_varint(enc.meta.size(), wire);
    wire.insert(wire.end(), enc.meta.begin(), enc.meta.end());
  }
  if (mark & BIT_SUPPORT) wire.insert(wire.end(), sup_body.begin(), sup_body.end());
  if (mark & BIT_VALUES) {
    if (!enc.raw_bytes.empty() && eff_bw == 8 && !eff_signed) {
      wire.insert(wire.end(), octets.begin(), octets.end());
    } else {
      if (!octets.empty()) codes.assign(octets.begin(), octets.end());
      pack_codes(codes.data(), codes.size(), eff_bw, wire);
    }
  }

  if (!is_leaf) {
    ScopeBindings child_scope = inherited;
    if (mark & BIT_EXTENT) { child_scope.extent = eff_ext; child_scope.has_ext = true; }
    if (mark & BIT_SPEC)   { child_scope.val_spec = eff_spec; }
    for (const auto& ch : enc.children) append_enclosure(ch, child_scope, wire);
    wire.push_back(kClose);
  }
}

static inline std::vector<U8> encode_enclosure(const EnclosureSpec& root, bool close_stream = false) {
  std::vector<U8> wire(kMagic, kMagic + 4);
  ScopeBindings empty{};
  append_enclosure(root, empty, wire);
  if (close_stream) wire.push_back(kClose);
  return wire;
}

static inline std::vector<U8> encode_close() { return {kClose}; }

// Convenience 1: raw bytes -> 1 self-closing leaf enclosure (or 0-extent leaf for empty bytes).
// Optional prior_bytes enables BIT_PRIOR_XOR differential lane pervasion.
static inline std::vector<U8> encode_bytes(
    std::span<const U8> src,
    U32 kind_tag = fourcc('B','Y','T','E'),
    std::span<const U8> prior_bytes = {}) {
  U8 tag[4];
  store_le32(tag, kind_tag);
  EnclosureSpec root{};
  root.extent       = src.size();
  root.has_extent   = true;
  root.is_signed    = false;
  root.bit_width    = 8;
  root.prior_xor    = !prior_bytes.empty();
  root.meta         = tag;
  root.raw_bytes    = src;
  root.prior_bytes  = prior_bytes;
  root.emit_support = !src.empty();
  root.emit_values  = !src.empty();
  return encode_enclosure(root);
}

// Convenience 2: hierarchical byte spans [(lo, hi, parent_idx, tag), ...] ->
// TRUE NESTED Bricken enclosure tree (parent_idx becomes literal nesting, NEVER written to wire!).
struct ByteSpan {
  U64 lo     = 0;
  U64 hi     = 0;
  U16 parent = 0xFFFFu;
  U32 tag    = 0;
};

static inline std::vector<U8> encode_spans(
    std::span<const U8> src,
    std::span<const ByteSpan> spans,
    U32 kind_tag = fourcc('S','P','A','N')) {
  if (spans.empty()) return encode_bytes(src, kind_tag);
  // Build a true well-nested Bricken enclosure tree whose DFS preorder is ALWAYS exact
  // physical byte order [0, 1, ..., N-1]: attach each span i to its nearest ancestor
  // still open on the active nesting stack (exact tree for well-nested inputs like
  // stb_image / LLVM bitcode, clean common-ancestor nesting for mux-interleaved streams).
  U8 root_meta[4];
  store_le32(root_meta, kind_tag);
  std::vector<std::vector<U32>> kids(spans.size());
  std::vector<U32> roots;
  std::vector<U32> open_stack;
  std::vector<U8>  on_stack(spans.size(), 0);
  for (U32 i = 0; i < spans.size(); ++i) {
    U32 target = spans[i].parent;
    while (target != 0xFFFFu && (target >= i || !on_stack[target])) {
      target = (target < i) ? spans[target].parent : 0xFFFFu;
    }
    if (target == 0xFFFFu) {
      while (!open_stack.empty()) { on_stack[open_stack.back()] = 0; open_stack.pop_back(); }
      roots.push_back(i);
    } else {
      while (!open_stack.empty() && open_stack.back() != target) {
        on_stack[open_stack.back()] = 0;
        open_stack.pop_back();
      }
      // Reserve the reader's stream frame, the root container and this span.
      // The source mask still closes the original edge when physical nesting is full.
      if (open_stack.size() + 3 >= kMaxDepth) {
        on_stack[open_stack.back()] = 0;
        open_stack.pop_back();
        target = open_stack.back();
      }
      kids[target].push_back(i);
    }
    open_stack.push_back(i);
    on_stack[i] = 1;
  }
  auto build_node = [&](auto&& self, U32 idx) -> EnclosureSpec {
    EnclosureSpec e{};
    const U64 len = spans[idx].hi - spans[idx].lo;
    e.extent       = len;
    e.has_extent   = true;
    e.is_signed    = false;
    e.bit_width    = 0xFE; // inherit 8-bit unsigned from enclosing root (0 spec bytes per span!)
    e.emit_support = (len > 0);
    e.emit_values  = (len > 0);
    if (len > 0) e.raw_bytes = src.subspan(spans[idx].lo, len);
    e.children.reserve(kids[idx].size());
    for (U32 c : kids[idx]) e.children.push_back(self(self, c));
    return e;
  };
  EnclosureSpec container{};
  container.extent       = src.size();
  container.has_extent   = true;
  container.is_signed    = false;
  container.bit_width    = 8; // declared ONCE for the entire tree via Bricken Pervasion!
  container.emit_support = false;
  container.emit_values  = false;
  container.meta         = root_meta;
  container.children.reserve(roots.size());
  for (U32 r : roots) container.children.push_back(build_node(build_node, r));
  return encode_enclosure(container);
}

// Convenience 4: In-wire MSB-first progressive bit-planes using PURE Bricken Pervasion!
// Outer enclosure declares (extent=N, val_spec=1-bit unsigned, meta=[kind_tag, top_p, user_meta]) ONCE.
// Inside it:
//   - Every refinement plane is a 1-byte mark (BIT_VALUES|BIT_LEAF = 0x30) + raw 1-bit values!
//   - Every significance shell is a 1-byte mark (BIT_SUPPORT|BIT_VALUES|BIT_LEAF|BIT_ACCUM = 0x78)
//     + 64-ary pyramid + 1 sign bit/site, accumulating onto the enclosing scope's active sites!
static inline void append_progressive_bitplane_children(
    std::span<const I64> dense,
    U8 min_plane,
    U8 top_plane,
    std::vector<U8>& wire,
    const ScopeBindings& parent_scope) {
  const U64 N = dense.size();
  std::vector<U64> sig_mags;

  for (int p = top_plane; p >= int(min_plane); --p) {
    const U64 bit = U64(1) << p;
    // 1. Refinement bits for inherited active sites: 1-BYTE MARK (0x30) + ceil(|sig|/8) bytes!
    if (!sig_mags.empty()) {
      std::vector<I64> ref_bits(sig_mags.size());
      for (size_t i = 0; i < sig_mags.size(); ++i) ref_bits[i] = (sig_mags[i] & bit) ? 1 : 0;
      EnclosureSpec rs{};
      rs.has_extent    = false; // inherit extent
      rs.bit_width     = 0xFE;  // inherit 1-bit unsigned
      rs.emit_support  = false; // inherit active sites (0 pyramid bytes!)
      rs.emit_values   = true;
      rs.sparse_values = ref_bits;
      append_enclosure(rs, parent_scope, wire);
    }
    // 2. Newly-significant sites crossing [2^p, 2^(p+1)): 1-BYTE MARK (0x78) + pyramid + sign bits!
    std::vector<U64> new_sites;
    std::vector<I64> new_signs;
    const U64 hi_mask = ~((bit << 1) - 1);
    for (U64 i = 0; i < N; ++i) {
      const I64 v = dense[i];
      if (!v) continue;
      const U64 m = v < 0 ? (U64(-(v + 1)) + 1) : U64(v);
      if ((m & hi_mask) == 0 && (m & bit) != 0) {
        new_sites.push_back(i);
        new_signs.push_back(v < 0 ? 1 : 0);
      }
    }
    if (!new_sites.empty() || sig_mags.empty()) {
      EnclosureSpec ss{};
      ss.has_extent    = false; // inherit extent
      ss.bit_width     = 0xFE;  // inherit 1-bit unsigned
      ss.emit_support  = true;
      ss.emit_values   = !new_sites.empty();
      ss.accum_support = true;  // union onto parent scope's active sites!
      ss.sparse_sites  = new_sites;
      ss.sparse_values = new_signs;
      append_enclosure(ss, parent_scope, wire);
      for (U64 idx : new_sites) {
        const I64 v = dense[idx];
        sig_mags.push_back(v < 0 ? (U64(-(v + 1)) + 1) : U64(v));
      }
    }
  }
}

static inline void append_progressive_enclosure(
    std::vector<U8>& wire,
    U32 kind_tag,
    std::span<const U8> meta,
    std::span<const I64> dense,
    U8 min_plane = 0) {
  const U64 N = dense.size();
  U64 max_mag = 0;
  for (I64 v : dense) {
    const U64 m = v < 0 ? (U64(-(v + 1)) + 1) : U64(v);
    if (m > max_mag) max_mag = m;
  }
  const U8 top_p = (max_mag && N) ? U8(std::bit_width(max_mag) - 1) : min_plane;

  // Compute the peak only over this stage. Its siblings may arrive later.
  const U8 spec = make_val_spec(1, false);
  wire.push_back(BIT_EXTENT | BIT_SPEC | BIT_META);
  append_varint(N, wire);
  wire.push_back(spec);
  append_varint(6 + meta.size(), wire);
  U8 tag[4];
  store_le32(tag, kind_tag);
  wire.insert(wire.end(), tag, tag + 4);
  wire.push_back(top_p);
  wire.push_back(min_plane);
  if (!meta.empty()) wire.insert(wire.end(), meta.begin(), meta.end());
  if (max_mag) append_progressive_bitplane_children(dense, min_plane, top_p, wire, {N, spec, true});
  wire.push_back(kClose);
}

static inline std::vector<U8> encode_progressive_bitplanes(
    U32 kind_tag, std::span<const U8> meta, std::span<const I64> dense, U8 min_plane = 0) {
  std::vector<U8> wire(kMagic, kMagic + 4);
  append_progressive_enclosure(wire, kind_tag, meta, dense, min_plane);
  return wire;
}

// Each stage is a sibling, including empty stages. No mark or peak depends on a later stage.
static inline void append_stage_children(
    std::vector<U8>& wire, U32 kind_tag, std::span<const std::span<const I64>> stages,
    bool progressive, U8 min_plane, ScopeBindings parent_scope = {0, 0xFF, true}) {
  for (auto stage : stages) {
    if (progressive) {
      append_progressive_enclosure(wire, kind_tag, {}, stage, min_plane);
    } else {
      EnclosureSpec e{};
      e.extent = stage.size();
      e.has_extent = true;
      e.is_signed = true;
      e.dense_i64 = stage;
      append_enclosure(e, parent_scope, wire);
    }
  }
}

static inline std::vector<U8> encode_stages(
    U32 kind_tag, std::span<const U8> meta, std::span<const std::span<const I64>> stages,
    bool /*nest_chain*/ = false, bool progressive = false, U8 min_plane = 0) {
  std::vector<U8> wire(kMagic, kMagic + 4);
  wire.push_back(BIT_EXTENT | BIT_META | (stages.empty() ? BIT_LEAF : 0));
  append_varint(0, wire);
  append_varint(4 + meta.size(), wire);
  U8 tag[4];
  store_le32(tag, kind_tag);
  wire.insert(wire.end(), tag, tag + 4);
  if (!meta.empty()) wire.insert(wire.end(), meta.begin(), meta.end());
  append_stage_children(wire, kind_tag, stages, progressive, min_plane);
  if (!stages.empty()) wire.push_back(kClose);
  return wire;
}

// Native incremental CCA3 stream writer with Bricken Pervasion scope stack.
class StreamWriter {
  std::vector<U8> wire_;
  ScopeBindings   stack_[kMaxDepth]{};
  U32             depth_ = 0;
  bool            stream_closed_ = false;

public:
  explicit StreamWriter(bool write_magic = true) {
    if (write_magic) wire_.insert(wire_.end(), kMagic, kMagic + 4);
  }

  bool begin_enclosure(
      U64 extent = 0,
      bool has_extent = false,
      U8 bit_width = 0xFE,
      bool is_signed = false,
      std::span<const U8> meta = {},
      bool observed_zero = false,
      bool prior_xor = false) {
    if (stream_closed_ || depth_ + 2 >= kMaxDepth) return false;
    const ScopeBindings& inh = stack_[depth_];
    const U64 eff_ext = has_extent ? extent : inh.extent;
    const bool need_ext = has_extent && (!inh.has_ext || eff_ext != inh.extent);
    const bool explicit_bw = (bit_width != 0xFE && bit_width != 0xFF);
    U8 eff_spec = inh.val_spec;
    bool need_spec = false;
    if (explicit_bw || observed_zero || prior_xor) {
      const U8 bw = explicit_bw ? bit_width : (inh.val_spec != 0xFF ? spec_bit_width(inh.val_spec) : U8(8));
      eff_spec = make_val_spec(bw, is_signed, observed_zero, prior_xor);
      need_spec = (eff_spec != inh.val_spec);
    }
    U8 mark = 0;
    if (need_ext)      mark |= BIT_EXTENT;
    if (need_spec)     mark |= BIT_SPEC;
    if (!meta.empty()) mark |= BIT_META;
    // If no operand bits are set, emit BIT_EXTENT with current extent so mark != 0 and !BIT_LEAF.
    if (mark == 0) mark |= BIT_EXTENT;
    wire_.push_back(mark);
    if (mark & BIT_EXTENT) append_varint(eff_ext, wire_);
    if (mark & BIT_SPEC)   wire_.push_back(eff_spec);
    if (mark & BIT_META) {
      append_varint(meta.size(), wire_);
      wire_.insert(wire_.end(), meta.begin(), meta.end());
    }
    ScopeBindings next = inh;
    if (mark & BIT_EXTENT) { next.extent = eff_ext; next.has_ext = true; }
    if (mark & BIT_SPEC)   { next.val_spec = eff_spec; }
    stack_[++depth_] = next;
    return true;
  }

  bool end_enclosure() {
    if (stream_closed_ || depth_ == 0) return false;
    wire_.push_back(kClose);
    --depth_;
    return true;
  }

  void write_leaf(const EnclosureSpec& spec) {
    if (stream_closed_) return;
    append_enclosure(spec, stack_[depth_], wire_);
  }

  void write_bytes(std::span<const U8> data, std::span<const U8> meta = {},
                   std::span<const U8> prior_bytes = {}) {
    EnclosureSpec e{};
    e.extent       = data.size();
    e.has_extent   = true;
    e.is_signed    = false;
    e.bit_width    = 8;
    e.prior_xor    = !prior_bytes.empty();
    e.meta         = meta;
    e.raw_bytes    = data;
    e.prior_bytes  = prior_bytes;
    e.emit_support = !data.empty();
    e.emit_values  = !data.empty();
    write_leaf(e);
  }

  void write_stages(U32 kind_tag, std::span<const std::span<const I64>> stages,
                    bool progressive, U8 min_plane) {
    if (!stream_closed_)
      append_stage_children(wire_, kind_tag, stages, progressive, min_plane, stack_[depth_]);
  }

  void write_dense_i64(std::span<const I64> data, bool is_signed = true,
                       U8 bit_width = 0xFF, std::span<const U8> meta = {}) {
    EnclosureSpec e{};
    e.extent       = data.size();
    e.has_extent   = true;
    e.is_signed    = is_signed;
    e.bit_width    = bit_width;
    e.meta         = meta;
    e.dense_i64    = data;
    e.emit_support = !data.empty();
    e.emit_values  = !data.empty();
    write_leaf(e);
  }

  void write_sparse_i64(U64 extent, std::span<const U64> sites,
                        std::span<const I64> values, bool is_signed = true,
                        U8 bit_width = 0xFF, bool observed_zero = false,
                        std::span<const U8> meta = {}) {
    EnclosureSpec e{};
    e.extent        = extent;
    e.has_extent    = true;
    e.is_signed     = is_signed;
    e.bit_width     = bit_width;
    e.observed_zero = observed_zero;
    e.meta          = meta;
    e.sparse_sites  = sites;
    e.sparse_values = values;
    e.emit_support  = (extent > 0);
    e.emit_values   = true;  // Empty sites still declare an explicit void pyramid.
    write_leaf(e);
  }

  void write_close_stream() {
    if (stream_closed_) return;
    while (depth_ > 0) end_enclosure();
    wire_.push_back(kClose);
    stream_closed_ = true;
  }

  const std::vector<U8>& bytes() const noexcept { return wire_; }
  std::vector<U8> take() && { return std::move(wire_); }
  size_t size() const noexcept { return wire_.size(); }
  U32 depth() const noexcept { return depth_; }
};

// ---------------------------------------------------------------------------
// 4. Codomain: Flat Preorder Forest (ONE Enclosure Concept, Zero Pointers)
// ---------------------------------------------------------------------------

enum SpanKind : U8 {
  SPAN_LITERAL   = 0, // unbound / lifted / absorbing exterior bytes
  SPAN_STREAM    = 1, // root container [0, wire.size())
  SPAN_ENCLOSURE = 2, // recursive enclosure container
  SPAN_HEADER    = 3, // bound magic or mark+varint+spec
  SPAN_META      = 4, // bound opaque metadata
  SPAN_SUPPORT   = 5, // bound 64-ary bit-vector pyramid
  SPAN_VALUES    = 6, // bound packed values
  SPAN_CLOSE     = 7, // bound 0x00 close marker
  SPAN_PENDING   = 8, // incomplete prefix pause (NOT a violation; does NOT increment lifted_count)
};

static constexpr U8 FLAG_COMPLETE = 1u << 0;
static constexpr U8 FLAG_INTACT   = 1u << 1;

struct Span {
  U32      parent    = 0;
  U32      owner     = 0; // enclosure index in Forest::enclosures
  SpanKind kind      = SPAN_LITERAL;
  U8       flags     = 0;
  U8       val_spec  = 0;
  U8       mark      = 0;
  U64      wire_lo   = 0;
  U64      wire_hi   = 0;
  U64      data_lo   = 0;
  U64      data_hi   = 0;
};

struct Enclosure {
  U32  parent    = kNoParent; // derived from nesting stack (NEVER stored on wire!)
  U32  span_idx  = 0;
  U64  extent    = 0;         // effective extent (own or inherited via pervasion)
  U64  meta_lo   = 0;         // effective meta slice in wire (own or inherited!)
  U64  meta_hi   = 0;
  U64  wire_lo   = 0;
  U64  wire_hi   = 0;
  U64  data_lo   = 0;         // slice into Forest::sites / Forest::values
  U64  data_hi   = 0;
  U8   mark      = 0;
  U8   val_spec  = 0;
  bool complete  = false;
  bool intact    = false;
};

struct Forest {
  std::vector<U8>        wire;
  std::vector<Span>      spans;
  std::vector<Enclosure> enclosures;
  std::vector<U64>       sites;
  std::vector<I64>       values;
  U64                    lifted_count = 0;
  U64                    invalid_ids = 0;
  U64                    misplaced_compounds = 0;
  U64                    noncanonical_spans = 0;
  bool                   closed       = false;
  bool                   pending      = false;
  U8                     pending_kind = 0;

  bool is_strict_valid() const noexcept {
    return lifted_count == 0 && !invalid_ids && !misplaced_compounds && !noncanonical_spans &&
           !pending && !enclosures.empty() &&
           std::all_of(enclosures.begin(), enclosures.end(),
                       [](const Enclosure& e) { return e.complete && e.intact; });
  }

  std::vector<U8> replay_leaves() const {
    std::vector<U8> out;
    out.reserve(wire.size());
    for (const auto& s : spans) {
      if (s.kind == SPAN_LITERAL || s.kind == SPAN_HEADER || s.kind == SPAN_META ||
          s.kind == SPAN_SUPPORT || s.kind == SPAN_VALUES || s.kind == SPAN_CLOSE ||
          s.kind == SPAN_PENDING) {
        out.insert(out.end(), wire.begin() + s.wire_lo, wire.begin() + s.wire_hi);
      }
    }
    return out;
  }

  // Restore dense int64 array for a single enclosure (capped at kMaxDenseRestore bytes!).
  bool restore_enclosure_dense(U32 enc_idx, std::vector<I64>& dense,
                               U64 limit_bytes = kMaxDenseRestore) const {
    if (enc_idx >= enclosures.size()) return false;
    const auto& e = enclosures[enc_idx];
    if (e.extent > limit_bytes / sizeof(I64)) return false;
    dense.assign(size_t(e.extent), 0);
    for (U64 k = e.data_lo; k < e.data_hi; ++k) {
      if (sites[k] < e.extent) dense[size_t(sites[k])] = values[k];
    }
    return true;
  }

  // Restore sparse (sites, values) for any enclosure regardless of extent (safe up to 2^54!).
  bool restore_enclosure_sparse(U32 enc_idx, std::vector<U64>& out_sites,
                                std::vector<I64>& out_values) const {
    if (enc_idx >= enclosures.size()) return false;
    const auto& e = enclosures[enc_idx];
    out_sites.assign(sites.begin() + e.data_lo, sites.begin() + e.data_hi);
    out_values.assign(values.begin() + e.data_lo, values.begin() + e.data_hi);
    return true;
  }

  // Bounded dense window read [lo, hi) over an arbitrarily large enclosure (safe up to 2^54!).
  bool read_window(U32 enc_idx, U64 lo, U64 hi, std::vector<I64>& out,
                   U64 limit_bytes = kMaxDenseRestore) const {
    if (enc_idx >= enclosures.size() || lo > hi) return false;
    const auto& e = enclosures[enc_idx];
    if (lo >= e.extent) { out.clear(); return true; }
    const U64 end_idx = std::min(hi, e.extent);
    const U64 len = end_idx - lo;
    if (len > limit_bytes / sizeof(I64)) return false;
    out.assign(size_t(len), 0);
    if (e.data_hi <= e.data_lo) return true;
    const bool sorted_sites = (e.mark & BIT_SUPPORT) && !(e.mark & BIT_ACCUM);
    if (sorted_sites) {
      auto it = std::lower_bound(sites.begin() + e.data_lo, sites.begin() + e.data_hi, lo);
      for (U64 k = U64(it - sites.begin()); k < e.data_hi && sites[k] < end_idx; ++k) {
        out[size_t(sites[k] - lo)] = values[k];
      }
    } else {
      for (U64 k = e.data_lo; k < e.data_hi; ++k) {
        const U64 s = sites[k];
        if (s >= lo && s < end_idx) out[size_t(s - lo)] = values[k];
      }
    }
    return true;
  }

  // Restore progressive bit-plane dense reconstruction from a root progressive enclosure
  // and all its completed children (works on ANY literal byte prefix wire[:cut]!).
  bool restore_progressive_dense(U32 root_enc_idx, std::vector<I64>& dense,
                                 U64 limit_bytes = kMaxDenseRestore) const {
    if (root_enc_idx >= enclosures.size()) return false;
    const auto& root = enclosures[root_enc_idx];
    if (root.meta_hi > wire.size() || root.meta_hi - root.meta_lo < 6) return false;
    const U8 top_p = wire[root.meta_lo + 4];
    if (top_p > 63) return false;
    const U64 N = root.extent;
    if (N > limit_bytes / sizeof(I64)) return false;
    dense.assign(size_t(N), 0);

    std::vector<U64> sig_sites;
    int cur_p = int(top_p);
    bool seen_first_sig = false;

    for (U32 i = root_enc_idx + 1; i < enclosures.size(); ++i) {
      const auto& ch = enclosures[i];
      if (ch.parent != root_enc_idx) {
        if (ch.parent == kNoParent || ch.parent < root_enc_idx) break;
        continue;
      }
      if (!ch.complete) continue;
      if (ch.mark & BIT_SUPPORT) {
        // Newly-significant sites at current plane cur_p (1-bit sign in values).
        if (seen_first_sig && sig_sites.empty()) --cur_p;
        seen_first_sig = true;
        if (cur_p < 0) break;
        const U64 mag = U64(1) << cur_p;
        for (U64 k = ch.data_lo; k < ch.data_hi; ++k) {
          const U64 idx = sites[k];
          if (idx < N) {
            dense[size_t(idx)] = I64(values[k] ? -mag : mag);
            sig_sites.push_back(idx);
          }
        }
      } else if (ch.mark & BIT_VALUES) {
        // Refinement bits for already-significant sites at plane (cur_p - 1)!
        --cur_p;
        if (cur_p < 0) break;
        const U64 mag = U64(1) << cur_p;
        const U64 cnt = std::min<U64>(sig_sites.size(), ch.data_hi - ch.data_lo);
        for (U64 j = 0; j < cnt; ++j) {
          if (values[ch.data_lo + j]) {
            const U64 idx = sig_sites[j];
            auto& v = dense[size_t(idx)];
            v = I64(U64(v) + (v < 0 ? -mag : mag));
          }
        }
      }
    }
    return true;
  }

  // Restore contiguous raw bytes from either a single byte leaf enclosure or a nested span tree!
  // Zero redundant length metadata required: sums extents of value-bearing enclosures in preorder.
  // Supports BIT_PRIOR_XOR differential lane pervasion against optional prior bytes, capped at limit_bytes.
  bool restore_bytes(U32 root_enc_idx, std::vector<U8>& out,
                     std::span<const U8> prior = {},
                     U64 limit_bytes = kMaxDenseRestore) const {
    if (root_enc_idx >= enclosures.size()) return false;
    const auto& root = enclosures[root_enc_idx];
    if (!root.complete || !root.intact) return false;
    if (root.mark & BIT_LEAF) {
      if (root.extent > limit_bytes) return false;
      out.assign(size_t(root.extent), 0);
      const bool pxor = spec_prior_xor(root.val_spec);
      if (pxor && !prior.empty()) {
        const size_t copy_n = size_t(std::min<U64>(root.extent, prior.size()));
        std::memcpy(out.data(), prior.data(), copy_n);
      }
      for (U64 k = root.data_lo; k < root.data_hi; ++k) {
        if (sites[k] >= root.extent) return false;
        if (pxor) out[size_t(sites[k])] ^= U8(values[k]);
        else      out[size_t(sites[k])]  = U8(values[k]);
      }
      return true;
    }
    // Nested span tree: collect all descendants of root_enc_idx in preorder!
    auto is_desc = [&](U32 idx) {
      U32 cur = idx;
      while (cur != kNoParent) {
        if (cur == root_enc_idx) return true;
        cur = enclosures[cur].parent;
      }
      return false;
    };
    U64 total = 0;
    std::vector<U32> parts;
    for (U32 i = root_enc_idx; i < enclosures.size(); ++i) {
      if (!is_desc(i)) break;
      const auto& e = enclosures[i];
      if (!e.complete || !e.intact) return false;
      if (e.extent > 0 && ((e.mark & BIT_SUPPORT) || (e.mark & BIT_VALUES))) {
        if (e.extent > limit_bytes || total > limit_bytes - e.extent) return false;
        parts.push_back(i);
        total += e.extent;
      }
    }
    out.assign(size_t(total), 0);
    U64 off = 0;
    for (U32 idx : parts) {
      const auto& e = enclosures[idx];
      const bool pxor = spec_prior_xor(e.val_spec);
      if (pxor && off < prior.size()) {
        const size_t copy_n = size_t(std::min<U64>(e.extent, prior.size() - off));
        std::memcpy(out.data() + off, prior.data() + off, copy_n);
      }
      for (U64 k = e.data_lo; k < e.data_hi; ++k) {
        if (sites[k] >= e.extent) return false;
        if (pxor) out[size_t(off + sites[k])] ^= U8(values[k]);
        else      out[size_t(off + sites[k])]  = U8(values[k]);
      }
      off += e.extent;
    }
    return true;
  }

  // Non-throwing total outer-byte recovery: emits all established byte bindings
  // concatenated with lifted SPAN_LITERAL slices in preorder, capped at `limit` bytes.
  // NEVER throws, NEVER OOMs on malicious/malformed on-policy GPT outputs!
  std::vector<U8> outer_bytes(U64 limit = kMaxDenseRestore) const {
    std::vector<U8> out;
    for (const auto& s : spans) {
      if (out.size() >= limit) break;
      const U64 room = limit - out.size();
      if (s.kind == SPAN_LITERAL) {
        const U64 len = std::min<U64>(s.wire_hi - s.wire_lo, room);
        out.insert(out.end(), wire.begin() + s.wire_lo, wire.begin() + s.wire_lo + len);
      } else if (s.kind == SPAN_VALUES) {
        if (s.owner < enclosures.size()) {
          const auto& e = enclosures[s.owner];
          const U64 emit_len = std::min<U64>(e.extent, room);
          const size_t base = out.size();
          out.resize(base + size_t(emit_len), 0);
          for (U64 k = s.data_lo; k < s.data_hi && k < sites.size() && k < values.size(); ++k) {
            if (sites[k] < emit_len) out[base + size_t(sites[k])] = U8(values[k]);
          }
        }
      } else if (s.kind == SPAN_SUPPORT) {
        // Explicit void support (s.data_lo == s.data_hi -> 0 occupied sites) or support-only leaf
        // without BIT_VALUES: emit established all-zero extent bytes.
        if (s.owner < enclosures.size() && s.data_lo == s.data_hi) {
          const auto& e = enclosures[s.owner];
          const U64 emit_len = std::min<U64>(e.extent, room);
          out.resize(out.size() + size_t(emit_len), 0);
        }
      }
    }
    return out;
  }
};

// ---------------------------------------------------------------------------
// 5. Defunctionalized POD Pushdown Transducer (Pure Void-Algebra + Q50)
// ---------------------------------------------------------------------------

static inline bool is_text_u8_enclosure(const Forest& f, U32 enc_idx) noexcept {
  if (enc_idx >= f.enclosures.size()) return false;
  const auto& e = f.enclosures[enc_idx];
  if (spec_bit_width(e.val_spec) != 8 || spec_is_signed(e.val_spec) || spec_prior_xor(e.val_spec))
    return false;
  if (e.meta_hi - e.meta_lo < 4 || e.meta_hi > f.wire.size()) return false;
  const U8* m = f.wire.data() + e.meta_lo;
  return (std::memcmp(m, "TEXT", 4) == 0 || std::memcmp(m, "CHAT", 4) == 0);
}

enum FrameKind : U8 {
  FR_ABSORB    = 0, // post-close or non-magic pass-through
  FR_MAGIC     = 1, // matching 4-byte "CCA3"
  FR_BODY      = 2, // awaiting child mark (0x01..0x7F) or 0x00 close (for stream OR any enclosure!)
  FR_EXTENT    = 3, // reading varint(extent)
  FR_SPEC      = 4, // reading 1-byte val_spec
  FR_META_LEN  = 5, // reading varint(meta_len)
  FR_META      = 6, // reading meta_len bytes verbatim
  FR_SUPPORT   = 7, // reading 64-ary bit-vector pyramid words
  FR_VALUES    = 8, // reading packed values
};

struct Frame {
  FrameKind kind      = FR_ABSORB;
  U8        mark      = 0;
  U8        val_spec  = 0;
  U8        level     = 0;
  U32       span_idx  = 0;
  U32       enc_idx   = kNoParent;
  U64       extent    = 0;
  U64       meta_lo   = 0;
  U64       meta_hi   = 0;
  U64       rem       = 0;
  U64       aux       = 0;
  U64       start_pos = 0;
  U64       hdr_lo    = 0;
  U64       sites_lo  = 0; // inherited/owned slice in scope_sites_
  U64       sites_hi  = 0;
  U64       saved_scope_sites = 0;
  U64       scope_hash = 0; // strictly causal pre-action enclosing scope hash
  bool      has_ext   = false;
  bool      has_spec  = false;
};

class Transducer {
  Forest   out_;
  Frame    stack_[kMaxDepth]{};
  U32      sp_ = 1;
  U64      wire_pos_ = 0;

  U8       acc_[16]{};
  U32      acc_len_ = 0;
  U64      var_val_ = 0;
  U32      var_shift_ = 0;

  U32      cur_height_ = 0;
  U64      cur_sup_lo_ = 0;
  U64      cur_val_lo_ = 0;
  std::vector<U64> level_bases_;
  std::vector<U64> next_level_bases_;
  std::vector<U64> scope_sites_;
  std::vector<U8>  val_buf_;

  U32 push_span(U32 parent, U32 owner, SpanKind k, U8 flags, U64 lo, U64 hi,
                U8 spec = 0, U8 mark = 0, U64 dlo = 0, U64 dhi = 0) {
    const U32 idx = U32(out_.spans.size());
    out_.spans.push_back({parent, owner, k, flags, spec, mark, lo, hi, dlo, dhi});
    return idx;
  }

  void mark_ancestors_not_intact(U32 enc_idx) {
    U32 cur = enc_idx;
    while (cur != kNoParent && cur < out_.enclosures.size()) {
      out_.enclosures[cur].intact = false;
      out_.spans[out_.enclosures[cur].span_idx].flags &= U8(~FLAG_INTACT);
      cur = out_.enclosures[cur].parent;
    }
  }

  void emit_literal(U32 parent_span, U32 parent_enc, U64 lo, U64 hi) {
    if (hi <= lo) return;
    if (parent_enc != kNoParent) mark_ancestors_not_intact(parent_enc);
    if (!out_.spans.empty()) {
      auto& back = out_.spans.back();
      if (back.kind == SPAN_LITERAL && back.parent == parent_span && back.wire_hi == lo) {
        back.wire_hi = hi;
        return;
      }
    }
    ++out_.lifted_count;
    push_span(parent_span, parent_enc == kNoParent ? 0 : parent_enc, SPAN_LITERAL, FLAG_COMPLETE, lo, hi);
  }

  // Q50 One-Level Unenclosure: dissolve ONLY stack_[sp_], lift [bad_lo, bad_hi)
  // under stack_[sp_ - 1], restore scope_sites_, and resume parent's FR_BODY!
  void unenclose_one_level(U64 bad_lo, U64 bad_hi) {
    const Frame& bad = stack_[sp_];
    if (bad.enc_idx != kNoParent && bad.enc_idx < out_.enclosures.size()) {
      out_.enclosures[bad.enc_idx].wire_hi = bad_hi;
      out_.enclosures[bad.enc_idx].intact = false;
      out_.spans[bad.span_idx].wire_hi = bad_hi;
      out_.spans[bad.span_idx].flags &= U8(~FLAG_INTACT);
    }
    scope_sites_.resize(bad.saved_scope_sites);
    // A malformed accumulated sign payload must also roll back the parent's active range.
    if (sp_ > 1 && (bad.mark & BIT_ACCUM)) {
      Frame& parent = stack_[sp_ - 1];
      parent.sites_hi = std::min(parent.sites_hi, bad.saved_scope_sites);
      parent.sites_lo = std::min(parent.sites_lo, parent.sites_hi);
    }
    const U32 pspan = sp_ > 0 ? stack_[sp_ - 1].span_idx : 0;
    const U32 penc  = sp_ > 0 ? stack_[sp_ - 1].enc_idx  : kNoParent;
    emit_literal(pspan, penc, bad_lo, bad_hi);
    acc_len_ = 0;
    var_val_ = 0;
    var_shift_ = 0;
    if (sp_ > 0) --sp_;
  }

  void finish_enclosure_complete() {
    Frame& f = stack_[sp_];
    auto& e = out_.enclosures[f.enc_idx];
    e.complete = true;
    e.wire_hi  = wire_pos_;
    out_.spans[f.span_idx].wire_hi = wire_pos_;
    out_.spans[f.span_idx].flags |= FLAG_COMPLETE;
    const U64 keep = (f.mark & BIT_ACCUM) && sp_ > 1
        ? std::max(stack_[sp_ - 1].sites_hi, f.saved_scope_sites) : f.saved_scope_sites;
    scope_sites_.resize(keep);
    --sp_;
  }

  void enter_payload_after_meta() {
    Frame& f = stack_[sp_];
    if (f.mark & BIT_SUPPORT) {
      cur_height_ = pyramid_height(f.extent);
      cur_sup_lo_ = wire_pos_;
      level_bases_.assign(1, 0);
      next_level_bases_.clear();
      if (root_support_bytes(f.extent, f.mark) == 0) {
        // Compact <64-site fast path: extent == 1 && (mark & BIT_VALUES) -> 0 support bytes, site {0}.
        next_level_bases_.push_back(0);
        f.kind      = FR_SUPPORT;
        f.level     = 0;
        f.rem       = 0;
        f.aux       = 1;
        f.start_pos = wire_pos_;
        finish_support_level();
        return;
      }
      f.kind      = FR_SUPPORT;
      f.level     = U8(cur_height_ - 1);
      f.rem       = 1;
      f.aux       = 0;
      f.start_pos = wire_pos_;
      return;
    }
    if (f.mark & BIT_VALUES) {
      enter_values_phase();
      return;
    }
    if (f.mark & BIT_LEAF) finish_enclosure_complete();
    else f.kind = FR_BODY;
  }

  void enter_values_phase() {
    Frame& f = stack_[sp_];
    auto& e  = out_.enclosures[f.enc_idx];
    U64 dlo = e.data_lo;
    U64 occ = e.data_hi - e.data_lo;
    if (!(f.mark & BIT_SUPPORT)) {
      occ = f.sites_hi - f.sites_lo;
      dlo = out_.sites.size();
      out_.sites.insert(out_.sites.end(),
                        scope_sites_.begin() + f.sites_lo,
                        scope_sites_.begin() + f.sites_hi);
      out_.values.resize(dlo + occ);
      e.data_lo = dlo;
      e.data_hi = dlo + occ;
    }
    const U8 bw = spec_bit_width(f.val_spec);
    const U64 val_bytes = (occ * bw + 7) >> 3;
    if (val_bytes == 0) {
      unpack_values(nullptr, occ, f.val_spec, out_.values.data() + dlo);
      push_span(f.span_idx, f.enc_idx, SPAN_VALUES, FLAG_COMPLETE | FLAG_INTACT,
                wire_pos_, wire_pos_, f.val_spec, f.mark, dlo, dlo + occ);
      if (f.mark & BIT_LEAF) finish_enclosure_complete();
      else f.kind = FR_BODY;
      return;
    }
    cur_val_lo_ = wire_pos_;
    val_buf_.clear();
    f.kind      = FR_VALUES;
    f.rem       = val_bytes;
    f.aux       = dlo;
    f.start_pos = wire_pos_;
  }

  // Validate all enclosure header preconditions BEFORE committing the single SPAN_HEADER,
  // so any header failure lifts [hdr_lo, wire_pos_) cleanly with zero overlapping spans.
  bool commit_enclosure_header() {
    Frame& f = stack_[sp_];
    const bool sup_ok = !(f.mark & BIT_SUPPORT) || (f.has_ext && f.extent > 0);
    const bool val_ok = !(f.mark & BIT_VALUES) ||
                        (f.has_spec && ((f.mark & BIT_SUPPORT) || f.sites_hi > f.sites_lo));
    if (!sup_ok || !val_ok) {
      unenclose_one_level(f.hdr_lo, wire_pos_);
      return false;
    }
    push_span(f.span_idx, f.enc_idx, SPAN_HEADER, FLAG_COMPLETE | FLAG_INTACT,
              f.hdr_lo, wire_pos_, f.val_spec, f.mark);
    f.hdr_lo = wire_pos_;
    return true;
  }

  void begin_next_phase() {
    Frame& f = stack_[sp_];
    if (f.kind == FR_EXTENT) {
      if (f.mark & BIT_SPEC) { f.kind = FR_SPEC; return; }
    }
    if (f.kind == FR_EXTENT || f.kind == FR_SPEC) {
      if (f.mark & BIT_META) { f.kind = FR_META_LEN; var_val_ = 0; var_shift_ = 0; return; }
      if (!commit_enclosure_header()) return;
      enter_payload_after_meta();
      return;
    }
    if (f.kind == FR_META) {
      enter_payload_after_meta();
      return;
    }
    if (f.kind == FR_SUPPORT) {
      if (f.mark & BIT_VALUES) { enter_values_phase(); return; }
      if (f.mark & BIT_LEAF) finish_enclosure_complete();
      else f.kind = FR_BODY;
    }
  }

  bool consume_support_word(Frame& f, U64 w, U64 word_wire_hi) {
    const U32 shift = U32(f.level) * 6u;
    const U64 base  = level_bases_[f.aux];
    const U64 vmask = valid_tail_mask(f.extent, base, shift);
    const bool is_root = (f.level + 1 == cur_height_);

    if ((w & ~vmask) != 0 || (!is_root && w == 0)) {
      unenclose_one_level(cur_sup_lo_, word_wire_hi);
      return false;
    }

    const U64 step = U64(1) << shift;
    U64 bits = w;
    while (bits) {
      const unsigned k = unsigned(std::countr_zero(bits));
      next_level_bases_.push_back(base + U64(k) * step);
      bits &= bits - 1;
    }
    ++f.aux;
    --f.rem;
    return true;
  }

  void finish_support_level() {
    Frame& f = stack_[sp_];
    if (f.level > 0 && !next_level_bases_.empty()) {
      level_bases_.swap(next_level_bases_);
      next_level_bases_.clear();
      --f.level;
      f.rem = level_bases_.size();
      f.aux = 0;
      return;
    }

    const U64 occ = next_level_bases_.size();
    auto& e = out_.enclosures[f.enc_idx];
    if (occ > 0) {
      const U64 dlo = out_.sites.size();
      out_.sites.insert(out_.sites.end(), next_level_bases_.begin(), next_level_bases_.end());
      out_.values.resize(dlo + occ, 0);
      e.data_lo = dlo;
      e.data_hi = dlo + occ;
      push_span(f.span_idx, f.enc_idx, SPAN_SUPPORT, FLAG_COMPLETE | FLAG_INTACT,
                cur_sup_lo_, wire_pos_, f.val_spec, f.mark, dlo, dlo + occ);

      if (f.mark & BIT_ACCUM) {
        // Union newly occupied sites onto the enclosing parent's active sites slice!
        const U64 prev_end = scope_sites_.size();
        scope_sites_.insert(scope_sites_.end(), next_level_bases_.begin(), next_level_bases_.end());
        if (sp_ > 1) {
          Frame& pf = stack_[sp_ - 1];
          if (pf.sites_hi == pf.sites_lo) pf.sites_lo = prev_end;
          pf.sites_hi = scope_sites_.size();
        }
        f.sites_lo = prev_end;
        f.sites_hi = scope_sites_.size();
      } else {
        const U64 slo = scope_sites_.size();
        scope_sites_.insert(scope_sites_.end(), next_level_bases_.begin(), next_level_bases_.end());
        f.sites_lo = slo;
        f.sites_hi = scope_sites_.size();
      }
    } else {
      // Explicit void shadows all inherited sites for children of this frame.
      f.sites_lo = f.sites_hi = scope_sites_.size();
      push_span(f.span_idx, f.enc_idx, SPAN_SUPPORT, FLAG_COMPLETE | FLAG_INTACT,
                cur_sup_lo_, wire_pos_, f.val_spec, f.mark, 0, 0);
      if (f.mark & BIT_LEAF) { finish_enclosure_complete(); return; }
      f.kind = FR_BODY;
      return;
    }
    begin_next_phase();
  }

  // Feed 1 byte into LEB128 varint decoder. Returns: 0=need more, 1=done, -1=invalid.
  int feed_varint_byte(U8 b, U64 max_val) noexcept {
    if (var_shift_ >= 63 || (var_shift_ == 56 && b > 1)) return -1;
    var_val_ |= U64(b & 0x7Fu) << var_shift_;
    if (b & 0x80u) {
      var_shift_ += 7;
      return 0;
    }
    // Reject non-canonical trailing 0 byte (overlong varint).
    if (var_shift_ > 0 && b == 0) return -1;
    if (var_val_ > max_val) return -1;
    return 1;
  }

public:
  Transducer() {
    out_.spans.push_back({0, 0, SPAN_STREAM, FLAG_INTACT, 0, 0, 0, 0, 0, 0});
    stack_[0] = {FR_ABSORB, 0, 0, 0, 0, kNoParent, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, false, false};
    stack_[1] = {FR_MAGIC,  0, 0, 0, 0, kNoParent, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, false, false};
    sp_ = 1;
  }

  // Strictly pre-action enclosing closure scope hash (depends ONLY on bytes consumed so far).
  U16 current_scope_u16() const noexcept {
    const Frame& f = stack_[sp_];
    const U64 h = splitmix64(f.scope_hash ^ (U64(f.kind) << 40) ^ (U64(f.val_spec) << 32) ^ U64(sp_));
    return U16((h ^ (h >> 16) ^ (h >> 32) ^ (h >> 48)) & 0xFFFFu);
  }

  bool in_values_frame() const noexcept { return stack_[sp_].kind == FR_VALUES; }
  U32  current_enc_idx() const noexcept { return stack_[sp_].enc_idx; }
  U64  current_values_rem() const noexcept {
    return stack_[sp_].kind == FR_VALUES ? stack_[sp_].rem : U64(0);
  }
  bool current_enclosure_is_text_u8() const noexcept {
    return is_text_u8_enclosure(out_, current_enc_idx());
  }
  bool last_values_completed(U32 enc_idx) const noexcept {
    if (enc_idx >= out_.enclosures.size()) return false;
    for (size_t i = out_.spans.size(); i-- > 0;) {
      if (out_.spans[i].owner == enc_idx && out_.spans[i].kind == SPAN_VALUES) {
        return (out_.spans[i].flags & FLAG_COMPLETE) != 0;
      }
      if (out_.spans[i].kind == SPAN_ENCLOSURE && out_.spans[i].owner == enc_idx) break;
    }
    return false;
  }
  void mark_enclosure_noncanonical(U32 enc_idx) noexcept {
    if (enc_idx < out_.enclosures.size()) {
      mark_ancestors_not_intact(enc_idx);
      for (size_t i = out_.spans.size(); i-- > 0;) {
        if (out_.spans[i].owner == enc_idx && out_.spans[i].kind == SPAN_VALUES) {
          out_.spans[i].flags &= U8(~FLAG_INTACT);
          break;
        }
      }
    }
    out_.spans[0].flags &= U8(~FLAG_INTACT);
  }

  void feed(std::span<const U8> chunk) {
    if (chunk.empty()) return;
    out_.wire.insert(out_.wire.end(), chunk.begin(), chunk.end());
    const U8* in  = chunk.data();
    const U8* end = in + chunk.size();

    while (in < end) {
      Frame& f = stack_[sp_];
      switch (f.kind) {
        case FR_ABSORB: {
          const U64 n = U64(end - in);
          emit_literal(0, kNoParent, wire_pos_, wire_pos_ + n);
          wire_pos_ += n;
          in = end;
          return;
        }

        case FR_MAGIC: {
          if (*in != kMagic[acc_len_]) {
            const U64 bad_lo = wire_pos_ - acc_len_;
            ++in; ++wire_pos_;
            unenclose_one_level(bad_lo, wire_pos_);
            break;
          }
          acc_[acc_len_++] = *in++;
          ++wire_pos_;
          if (acc_len_ == 4) {
            push_span(0, 0, SPAN_HEADER, FLAG_COMPLETE | FLAG_INTACT, wire_pos_ - 4, wire_pos_);
            acc_len_ = 0;
            f.kind = FR_BODY;
          }
          break;
        }

        case FR_BODY: {
          const U8 b = *in++;
          const U64 tlo = wire_pos_;
          ++wire_pos_;
          if (b == kClose) {
            if (f.enc_idx == kNoParent) {
              push_span(0, 0, SPAN_CLOSE, FLAG_COMPLETE | FLAG_INTACT, tlo, wire_pos_);
              out_.closed = true;
              --sp_; // pop to FR_ABSORB
            } else {
              push_span(f.span_idx, f.enc_idx, SPAN_CLOSE, FLAG_COMPLETE | FLAG_INTACT, tlo, wire_pos_);
              finish_enclosure_complete();
            }
            break;
          }
          if ((b & 0x80u) != 0 || sp_ + 1 >= kMaxDepth) {
            // Q50 1-level literal lift: invalid mark byte does NOT destroy parent or siblings!
            emit_literal(f.span_idx, f.enc_idx, tlo, wire_pos_);
            break;
          }
          // Open a nested Bricken enclosure inheriting ALL bindings from stack_[sp_]!
          const U32 eidx  = U32(out_.enclosures.size());
          const U32 espan = push_span(f.span_idx, eidx, SPAN_ENCLOSURE, FLAG_INTACT, tlo, tlo, f.val_spec, b);
          Enclosure enc{};
          enc.parent   = f.enc_idx;
          enc.span_idx = espan;
          enc.extent   = f.extent;
          enc.meta_lo  = f.meta_lo;
          enc.meta_hi  = f.meta_hi;
          enc.wire_lo  = tlo;
          enc.wire_hi  = tlo;
          enc.mark     = b;
          enc.val_spec = f.val_spec;
          enc.intact   = true;
          out_.enclosures.push_back(enc);

          Frame child{};
          child.mark       = b;
          child.val_spec   = f.val_spec;
          child.span_idx   = espan;
          child.enc_idx    = eidx;
          child.extent     = f.extent;
          child.meta_lo    = f.meta_lo;
          child.meta_hi    = f.meta_hi;
          child.start_pos  = tlo;
          child.hdr_lo     = tlo;
          child.sites_lo   = f.sites_lo;
          child.sites_hi   = f.sites_hi;
          child.saved_scope_sites = scope_sites_.size();
          child.scope_hash = splitmix64(f.scope_hash ^ (U64(b) << 8) ^ U64(sp_ + 1));
          child.has_ext    = f.has_ext;
          child.has_spec   = f.has_spec;
          stack_[++sp_] = child;

          if (b & BIT_EXTENT) {
            stack_[sp_].kind = FR_EXTENT;
            var_val_ = 0; var_shift_ = 0;
          } else if (b & BIT_SPEC) {
            stack_[sp_].kind = FR_SPEC;
          } else {
            stack_[sp_].kind = FR_EXTENT; // trigger flush_hdr + transition to META/SUPPORT/VALUES/BODY
            begin_next_phase();
          }
          break;
        }

        case FR_EXTENT: {
          const U8 b = *in++;
          ++wire_pos_;
          const int rc = feed_varint_byte(b, kMaxExtent);
          if (rc < 0) { unenclose_one_level(f.start_pos, wire_pos_); break; }
          if (rc > 0) {
            f.extent  = var_val_;
            f.has_ext = true;
            out_.enclosures[f.enc_idx].extent = var_val_;
            var_val_ = 0; var_shift_ = 0;
            begin_next_phase();
          }
          break;
        }

        case FR_SPEC: {
          const U8 spb = *in++;
          ++wire_pos_;
          if ((spb & ~kSpecValidMask) != 0) {
            unenclose_one_level(f.start_pos, wire_pos_);
            break;
          }
          f.val_spec = spb;
          f.has_spec = true;
          f.scope_hash = splitmix64(f.scope_hash ^ (U64(spb) << 16) ^ 0x53504543ULL);
          out_.enclosures[f.enc_idx].val_spec = spb;
          out_.spans[f.span_idx].val_spec     = spb;
          begin_next_phase();
          break;
        }

        case FR_META_LEN: {
          const U8 b = *in++;
          ++wire_pos_;
          const int rc = feed_varint_byte(b, kMaxMeta);
          if (rc < 0) { unenclose_one_level(f.hdr_lo, wire_pos_); break; }
          if (rc > 0) {
            const U64 mlen = var_val_;
            var_val_ = 0; var_shift_ = 0;
            if (!commit_enclosure_header()) break;
            f.meta_lo = wire_pos_;
            f.meta_hi = wire_pos_ + mlen;
            out_.enclosures[f.enc_idx].meta_lo = f.meta_lo;
            out_.enclosures[f.enc_idx].meta_hi = f.meta_hi;
            if (mlen == 0) {
              f.kind = FR_META;
              begin_next_phase();
            } else {
              f.kind      = FR_META;
              f.rem       = mlen;
              f.start_pos = wire_pos_;
            }
          }
          break;
        }

        case FR_META: {
          const U64 take = std::min<U64>(f.rem, U64(end - in));
          in += take; wire_pos_ += take; f.rem -= take;
          if (f.rem == 0) {
            push_span(f.span_idx, f.enc_idx, SPAN_META, FLAG_COMPLETE | FLAG_INTACT,
                      f.start_pos, wire_pos_, f.val_spec, f.mark);
            U64 mh = 0x4d4554415f534350ULL;
            for (U64 p = f.meta_lo; p < f.meta_hi; ++p) mh = splitmix64(mh ^ out_.wire[p]);
            f.scope_hash = splitmix64(f.scope_hash ^ mh);
            f.hdr_lo = wire_pos_;
            begin_next_phase();
          }
          break;
        }

        case FR_SUPPORT: {
          const U32 wbytes = (cur_height_ == 1) ? root_support_bytes(f.extent, f.mark) : 8u;
          if (wbytes == 8 && acc_len_ == 0 && U64(end - in) >= 8) {
            const U64 avail = U64(end - in) >> 3;
            const U64 batch = std::min<U64>(f.rem, avail);
            next_level_bases_.reserve(next_level_bases_.size() + popcnt_sum_words(in, batch));
            for (U64 k = 0; k < batch; ++k) {
              const U64 w = load_le64(in);
              in += 8; wire_pos_ += 8;
              if (!consume_support_word(f, w, wire_pos_)) goto next_outer;
            }
          }
          if (f.rem > 0 && in < end) {
            const U32 take = U32(std::min<U64>(wbytes - acc_len_, U64(end - in)));
            std::memcpy(acc_ + acc_len_, in, take);
            acc_len_ += take; in += take; wire_pos_ += take;
            if (acc_len_ == wbytes) {
              U64 w = 0;
              for (U32 k = 0; k < wbytes; ++k) w |= U64(acc_[k]) << (k * 8);
              acc_len_ = 0;
              if (!consume_support_word(f, w, wire_pos_)) break;
            }
          }
          if (f.rem == 0) finish_support_level();
          break;
        }

        case FR_VALUES: {
          const U64 take = std::min<U64>(f.rem, U64(end - in));
          const U64 dlo  = f.aux;
          const U64 occ  = out_.sites.size() - dlo;
          const U8  bw   = spec_bit_width(f.val_spec);

          auto finish_vals = [&](const U8* src, U64 nbytes) {
            const U32 tail_bits = U32((occ * bw) & 7u);
            if (tail_bits && (src[nbytes - 1] >> tail_bits) != 0) {
              out_.sites.resize(dlo);
              out_.values.resize(dlo);
              out_.enclosures[f.enc_idx].data_lo = 0;
              out_.enclosures[f.enc_idx].data_hi = 0;
              unenclose_one_level(cur_val_lo_, wire_pos_);
              return;
            }
            unpack_values(src, occ, f.val_spec, out_.values.data() + dlo);
            push_span(f.span_idx, f.enc_idx, SPAN_VALUES, FLAG_COMPLETE | FLAG_INTACT,
                      cur_val_lo_, wire_pos_, f.val_spec, f.mark, dlo, dlo + occ);
            if (f.mark & BIT_LEAF) finish_enclosure_complete();
            else f.kind = FR_BODY;
          };

          if (val_buf_.empty() && take == f.rem) {
            const U8* src = in;
            in += take; wire_pos_ += take; f.rem = 0;
            finish_vals(src, take);
          } else {
            val_buf_.insert(val_buf_.end(), in, in + take);
            in += take; wire_pos_ += take; f.rem -= take;
            if (f.rem > 0) return;
            finish_vals(val_buf_.data(), val_buf_.size());
            val_buf_.clear();
          }
          break;
        }
      }
    next_outer:;
    }
  }

  // Const non-destructive snapshot of the current streaming parse state.
  Forest snapshot() const {
    Transducer copy = *this;
    return std::move(copy).finish();
  }

  Forest finish() && {
    const Frame& top = stack_[sp_];
    if (top.kind != FR_ABSORB &&
        !(top.kind == FR_BODY && top.enc_idx == kNoParent && acc_len_ == 0)) {
      out_.pending      = true;
      out_.pending_kind = top.kind;
      U64 committed = 0;
      for (const auto& s : out_.spans) {
        if (s.kind == SPAN_LITERAL || s.kind == SPAN_HEADER || s.kind == SPAN_META ||
            s.kind == SPAN_SUPPORT || s.kind == SPAN_VALUES || s.kind == SPAN_CLOSE ||
            s.kind == SPAN_PENDING) {
          committed = std::max(committed, s.wire_hi);
        }
      }
      if (committed < wire_pos_) {
        // Incomplete prefix pause -> SPAN_PENDING (does NOT increment lifted_count!).
        push_span(top.span_idx, top.enc_idx == kNoParent ? 0 : top.enc_idx,
                  SPAN_PENDING, 0, committed, wire_pos_);
      }
      if (top.kind == FR_VALUES) {
        out_.sites.resize(top.aux);
        out_.values.resize(top.aux);
        out_.enclosures[top.enc_idx].data_lo = 0;
        out_.enclosures[top.enc_idx].data_hi = 0;
      }
    }
    out_.spans[0].wire_hi = wire_pos_;
    out_.spans[0].flags |= FLAG_COMPLETE;
    if (out_.lifted_count > 0 || out_.pending) out_.spans[0].flags &= U8(~FLAG_INTACT);
    return std::move(out_);
  }
};

static inline Forest detokenize(std::span<const U8> wire) {
  Transducer t;
  t.feed(wire);
  return std::move(t).finish();
}

// ---------------------------------------------------------------------------
// 5b. Bricken Beam: ZERO-EDIT Contiguous Byte-Slice Void Pruning!
// ---------------------------------------------------------------------------
//
// Because CCA3 containment IS literal wire nesting (zero parent pointers!),
// downward ancestor closure C = down(keep_mask) computes surviving enclosures in
// O(E) and prunes every unkept subtree by LITERALLY DELETING its contiguous byte
// interval [enc.wire_lo, enc.wire_hi) — zero re-encoding, zero index renumbering,
// zero sibling byte mutations! Exact Blackwell nesting holds by set difference.

static inline std::vector<U8> close_ancestors(
    const Forest& f,
    std::span<const U8> keep_mask) {
  const size_t E = f.enclosures.size();
  std::vector<U8> closed(E, 0);
  const size_t n = std::min(E, keep_mask.size());
  for (size_t i = 0; i < n; ++i) closed[i] = keep_mask[i] ? 1 : 0;
  // An inherited refinement reads the accumulated sites and advances the
  // bit-plane cursor. Earlier significance and refinement siblings are
  // prerequisites even though they are not structural parents.
  std::vector<U8> need_prefix(E, 0);
  for (size_t i = E; i-- > 0;) {
    const auto& e = f.enclosures[i];
    const U32 p = e.parent;
    if (p >= i) continue;
    if ((e.mark & BIT_ACCUM) || ((e.mark & BIT_VALUES) && !(e.mark & BIT_SUPPORT))) {
      closed[i] |= need_prefix[p];
      need_prefix[p] = closed[i];
    }
    if (closed[i]) closed[p] = 1;
  }
  return closed;
}

static inline std::vector<U8> beam_enclosures(
    const Forest& f,
    std::span<const U8> keep_mask) {
  if (!f.is_strict_valid()) return {};
  const auto closed = close_ancestors(f, keep_mask);

  // Collect maximal unkept (voided) contiguous byte intervals [wire_lo, wire_hi).
  std::vector<std::pair<U64, U64>> drops;
  for (size_t i = 0; i < f.enclosures.size(); ++i) {
    if (!closed[i]) {
      const U32 p = f.enclosures[i].parent;
      if (p == kNoParent || closed[p]) {
        drops.emplace_back(f.enclosures[i].wire_lo, f.enclosures[i].wire_hi);
      }
    }
  }
  std::vector<U8> out;
  out.reserve(f.wire.size());
  U64 cur = 0;
  for (auto [lo, hi] : drops) {
    if (lo > cur) out.insert(out.end(), f.wire.begin() + cur, f.wire.begin() + lo);
    cur = std::max(cur, hi);
  }
  if (cur < f.wire.size()) out.insert(out.end(), f.wire.begin() + cur, f.wire.end());
  return out;
}

// Single canonical causal ancestor-visibility relation on Forest::enclosures:
// enclosure i can see enclosure j iff j == i or j is an enclosing ancestor of i!
static inline bool enclosure_can_attend(const Forest& f, U32 query_enc, U32 key_enc) noexcept {
  if (query_enc >= f.enclosures.size() || key_enc >= f.enclosures.size()) return false;
  U32 cur = query_enc;
  while (cur != kNoParent) {
    if (cur == key_enc) return true;
    cur = f.enclosures[cur].parent;
  }
  return false;
}

// ---------------------------------------------------------------------------
// 6. Reversible Land (0xF5..0xF9) Markers & Band-Limited Tropical Dictionary
// ---------------------------------------------------------------------------

static constexpr U8 kLandBow    = 0xF5; // 245
static constexpr U8 kLandEow    = 0xF6; // 246
static constexpr U8 kLandShift  = 0xF7; // 247
static constexpr U8 kLandCaps   = 0xF8; // 248
static constexpr U8 kLandEscape = 0xF9; // 249

enum LandKind : U8 { LAND_WORD = 0, LAND_PUNCT = 1, LAND_OTHER = 2 };

static inline U32 land_scalar(std::span<const U8> s, size_t& i) noexcept {
  const U8 b = s[i++];
  if (b < 128) return b;
  const unsigned n = (b < 194 || b > 244) ? 0u : (b < 224 ? 1u : (b < 240 ? 2u : 3u));
  if (!n || n > s.size() - i) return 0x110000u;
  U32 c = b & ((1u << (6u - n)) - 1u);
  for (unsigned j = 0; j < n; ++j) {
    const U8 x = s[i + j];
    if ((x & 192u) != 128u) return 0x110000u;
    c = (c << 6) | (x & 63u);
  }
  if ((n == 2 && c < 2048u) || (n == 3 && c < 65536u) ||
      (c >= 0xD800u && c <= 0xDFFFu) || c > 0x10FFFFu) return 0x110000u;
  i += n;
  return c;
}

static inline size_t land_put_buf(U8 dst[4], U32 c) noexcept {
  if (c < 128u) { dst[0] = U8(c); return 1; }
  const int count = c < 2048u ? 1 : (c < 65536u ? 2 : 3);
  dst[0] = U8((count == 1 ? 192u : (count == 2 ? 224u : 240u)) | (c >> (6 * count)));
  for (int k = 1; k <= count; ++k) dst[k] = U8(128u | ((c >> (6 * (count - k))) & 63u));
  return size_t(count + 1);
}

static inline void land_put(std::vector<U8>& out, U32 c) {
  U8 buf[4];
  const size_t n = land_put_buf(buf, c);
  out.insert(out.end(), buf, buf + n);
}

static inline bool land_is_upper(U32 c) noexcept {
  if (c >= 'A' && c <= 'Z') return true;
  if ((c >= 0xC0u && c <= 0xD6u) || (c >= 0xD8u && c <= 0xDEu)) return true;
  if (c >= 0x100u && c <= 0x12Eu && (c & 1u) == 0u) return true;
  if (c >= 0x132u && c <= 0x136u && (c & 1u) == 0u) return true;
  if (c >= 0x139u && c <= 0x147u && (c & 1u) == 1u) return true;
  if (c >= 0x14Au && c <= 0x176u && (c & 1u) == 0u) return true;
  if (c >= 0x179u && c <= 0x17Du && (c & 1u) == 1u) return true;
  if ((c >= 0x391u && c <= 0x3A1u) || (c >= 0x3A3u && c <= 0x3ABu)) return true;
  if ((c >= 0x400u && c <= 0x40Fu) || (c >= 0x410u && c <= 0x42Fu)) return true;
  return false;
}

static inline U32 land_to_lower(U32 c) noexcept {
  if (c >= 'A' && c <= 'Z') return c + 32u;
  if ((c >= 0xC0u && c <= 0xD6u) || (c >= 0xD8u && c <= 0xDEu)) return c + 32u;
  if (c >= 0x100u && c <= 0x12Eu && (c & 1u) == 0u) return c + 1u;
  if (c >= 0x132u && c <= 0x136u && (c & 1u) == 0u) return c + 1u;
  if (c >= 0x139u && c <= 0x147u && (c & 1u) == 1u) return c + 1u;
  if (c >= 0x14Au && c <= 0x176u && (c & 1u) == 0u) return c + 1u;
  if (c >= 0x179u && c <= 0x17Du && (c & 1u) == 1u) return c + 1u;
  if ((c >= 0x391u && c <= 0x3A1u) || (c >= 0x3A3u && c <= 0x3ABu)) return c + 32u;
  if (c >= 0x400u && c <= 0x40Fu) return c + 80u;
  if (c >= 0x410u && c <= 0x42Fu) return c + 32u;
  return c;
}

static inline U32 land_to_upper(U32 c) noexcept {
  if (c >= 'a' && c <= 'z') return c - 32u;
  if ((c >= 0xE0u && c <= 0xF6u) || (c >= 0xF8u && c <= 0xFEu)) return c - 32u;
  if (c >= 0x101u && c <= 0x12Fu && (c & 1u) == 1u) return c - 1u;
  if (c >= 0x133u && c <= 0x137u && (c & 1u) == 1u) return c - 1u;
  if (c >= 0x13Au && c <= 0x148u && (c & 1u) == 0u) return c - 1u;
  if (c >= 0x14Bu && c <= 0x177u && (c & 1u) == 1u) return c - 1u;
  if (c >= 0x17Au && c <= 0x17Eu && (c & 1u) == 0u) return c - 1u;
  if ((c >= 0x3B1u && c <= 0x3C1u) || (c >= 0x3C3u && c <= 0x3CBu)) return c - 32u;
  if (c >= 0x450u && c <= 0x45Fu) return c - 80u;
  if (c >= 0x430u && c <= 0x44Fu) return c - 32u;
  return c;
}

static inline bool land_is_alpha(U32 c) noexcept {
  if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return true;
  if ((c >= 0xC0u && c <= 0xD6u) || (c >= 0xD8u && c <= 0xF6u) || (c >= 0xF8u && c <= 0x2AFu)) return true;
  if ((c >= 0x370u && c <= 0x52Fu) || (c >= 0x531u && c <= 0x587u)) return true;
  if ((c >= 0x5D0u && c <= 0x5EAu) || (c >= 0x620u && c <= 0x64Au)) return true;
  if ((c >= 0x904u && c <= 0x939u) || (c >= 0x3041u && c <= 0x3096u) || (c >= 0x30A1u && c <= 0x30FAu)) return true;
  return false;
}

static inline LandKind land_kind(U32 c) noexcept {
  if (c >= 0x10000u || (c >= 0x3400u && c <= 0x4DBFu) || (c >= 0x4E00u && c <= 0x9FFFu) ||
      (c >= 0xF900u && c <= 0xFAFFu) || (c >= 0xAC00u && c <= 0xD7A3u) ||
      c == 0x3005u || c == 0x3006u || (c >= 0x3031u && c <= 0x3035u) ||
      c == 0x303Bu || c == 0x303Cu) return LAND_OTHER;
  if (land_is_alpha(c)) return LAND_WORD;
  if (c > 32u && c < 127u && !(c >= '0' && c <= '9')) return LAND_PUNCT;
  return LAND_OTHER;
}

static inline bool land_is_contraction(std::span<const U8> run) noexcept {
  const std::string_view sv(reinterpret_cast<const char*>(run.data()), run.size());
  return sv == "s" || sv == "t" || sv == "d" || sv == "m" ||
         sv == "ll" || sv == "re" || sv == "ve";
}

// Reversible UTF-8 content marking after Land (2026) / Claude 4.7 (0xF5..0xF9).
static inline std::vector<U8> land_mark(std::span<const U8> s, bool capscode = true) {
  std::vector<U8> out;
  out.reserve(s.size() + (s.size() >> 2));
  bool space = false, apostrophe = false;
  for (size_t i = 0; i < s.size();) {
    const size_t a = i;
    U32 c = land_scalar(s, i);
    const LandKind role = land_kind(c);
    if (role == LAND_OTHER) {
      apostrophe = false;
      if (s[a] >= kLandBow && s[a] <= kLandEscape) out.push_back(kLandEscape);
      out.insert(out.end(), s.begin() + a, s.begin() + i);
      continue;
    }
    bool title = land_is_upper(c);
    bool all = capscode;
    size_t length = 0;
    for (;;) {
      const U32 lower = land_to_lower(c);
      const bool upper = land_is_upper(c);
      const bool invertible = upper && lower != c && land_to_upper(lower) == c && land_kind(lower) == LAND_WORD;
      title = title && (length ? !upper : invertible);
      all = all && invertible;
      ++length;
      if (i == s.size()) break;
      size_t next = i;
      c = land_scalar(s, next);
      if (land_kind(c) != role) break;
      i = next;
    }
    const auto run = s.subspan(a, i - a);
    const bool contracted = apostrophe && land_is_contraction(run);
    apostrophe = (run.size() == 1 && run[0] == '\'');
    const bool left = (role == LAND_WORD && !contracted) || (a > 0 && s[a - 1] == ' ');
    const bool right = (role == LAND_WORD) || (i < s.size() && s[i] == ' ');
    if (space && left && !out.empty()) out.pop_back(); // unique inter-run space
    space = false;
    all = all && (length >= 4);
    if (all || title) out.push_back(all ? kLandCaps : kLandShift);
    if (left) out.push_back(kLandBow);
    if (title || all) {
      size_t j = a;
      do { land_put(out, land_to_lower(land_scalar(s, j))); } while (all && j < i);
      out.insert(out.end(), s.begin() + j, s.begin() + i);
    } else {
      out.insert(out.end(), s.begin() + a, s.begin() + i);
    }
    if (right) out.push_back(kLandEow);
    if (right && i + 1 < s.size() && s[i] == ' ') {
      size_t k = i + 1;
      space = (land_kind(land_scalar(s, k)) != LAND_OTHER);
    }
  }
  return out;
}

// Streaming, non-throwing reversible Land unmarker with exact decoded byte count.
struct LandUnmarker {
  U64  count       = 0;
  U64  produced    = 0;
  bool end         = false;
  bool one         = false;
  bool all         = false;
  bool last_word   = false;
  bool done        = false;
  bool malformed   = false;
  U8   pending[4]{};
  U8   pending_len = 0;

  void reset(U64 expected_count) noexcept {
    count = expected_count;
    produced = 0;
    end = one = all = last_word = malformed = false;
    done = (expected_count == 0);
    pending_len = 0;
  }

  void push(std::span<const U8> chunk, std::vector<U8>& out_decoded, std::vector<U8>& out_leftover) {
    if (done) {
      out_leftover.insert(out_leftover.end(), chunk.begin(), chunk.end());
      return;
    }
    std::vector<U8> scratch;
    std::span<const U8> s = chunk;
    if (pending_len > 0) {
      scratch.reserve(pending_len + chunk.size());
      scratch.insert(scratch.end(), pending, pending + pending_len);
      scratch.insert(scratch.end(), chunk.begin(), chunk.end());
      pending_len = 0;
      s = scratch;
    }

    size_t i = 0;
    while (i < s.size() && !done) {
      if (produced >= count) {
        if (last_word) {
          if (s[i] == kLandEow) { ++i; done = true; break; }
          malformed = true;
          done = true;
          break;
        }
        done = true;
        break;
      }
      const U8 b = s[i];
      if (b == kLandShift || b == kLandCaps) {
        one = (b == kLandShift);
        all = (b == kLandCaps);
        ++i;
        continue;
      }
      if (b == kLandBow) {
        if (end) {
          out_decoded.push_back(' ');
          ++produced;
        }
        end = false;
        ++i;
        continue;
      }
      if (b == kLandEow) {
        end = true;
        one = all = false;
        ++i;
        continue;
      }
      end = false;
      if (b == kLandEscape) {
        if (i + 1 == s.size()) {
          pending[0] = kLandEscape;
          pending_len = 1;
          i = s.size();
          break;
        }
        out_decoded.push_back(s[i + 1]);
        ++produced;
        i += 2;
        last_word = false;
        one = false;
        continue;
      }
      const U64 left = count - produced;
      const size_t width = (b < 194u || b > 244u) ? 1u : (b < 224u ? 2u : (b < 240u ? 3u : 4u));
      if (width > s.size() - i && (one || all || width <= left)) {
        const size_t rem = s.size() - i;
        std::memcpy(pending, s.data() + i, rem);
        pending_len = U8(rem);
        i = s.size();
        break;
      }
      std::span<const U8> win = s;
      if (!one && !all && left < s.size() - i) win = s.subspan(0, i + size_t(left));
      const size_t j = i;
      const U32 c = land_scalar(win, i);
      last_word = (land_kind(c) == LAND_WORD);
      if ((one || all) && last_word) {
        U8 buf[4];
        const size_t n = land_put_buf(buf, land_to_upper(c));
        if (produced + n > count) {
          malformed = true;
          const size_t take = size_t(count - produced);
          out_decoded.insert(out_decoded.end(), buf, buf + take);
          produced = count;
          done = true;
          break;
        }
        out_decoded.insert(out_decoded.end(), buf, buf + n);
        produced += n;
      } else {
        const size_t n = i - j;
        if (produced + n > count) {
          malformed = true;
          const size_t take = size_t(count - produced);
          out_decoded.insert(out_decoded.end(), s.begin() + j, s.begin() + j + take);
          produced = count;
          done = true;
          break;
        }
        out_decoded.insert(out_decoded.end(), s.begin() + j, s.begin() + i);
        produced += n;
      }
      one = false;
    }

    if (!done && produced >= count && !last_word) done = true;
    if (done && i < s.size()) {
      out_leftover.insert(out_leftover.end(), s.begin() + i, s.end());
    }
  }

  void flush_pending(std::vector<U8>& out_raw) {
    if (pending_len > 0) {
      out_raw.insert(out_raw.end(), pending, pending + pending_len);
      pending_len = 0;
      malformed = true;
    }
  }
};

// Non-throwing whole-buffer Land unmarker (for exact round-trip checks and tools).
static inline bool land_unmark(std::span<const U8> s, std::vector<U8>& out) {
  out.clear();
  out.reserve(s.size());
  bool end = false, one = false, all = false, ok = true;
  for (size_t i = 0; i < s.size();) {
    const U8 b = s[i];
    if (b == kLandShift || b == kLandCaps) { one = (b == kLandShift); all = (b == kLandCaps); ++i; continue; }
    if (b == kLandBow) { if (end) out.push_back(' '); end = false; ++i; continue; }
    if (b == kLandEow) { end = true; one = all = false; ++i; continue; }
    end = false;
    if (b == kLandEscape) {
      if (i + 1 == s.size()) { out.push_back(b); ok = false; break; }
      out.push_back(s[i + 1]);
      i += 2;
      one = false;
      continue;
    }
    const size_t j = i;
    const U32 c = land_scalar(s, i);
    if ((one || all) && land_kind(c) == LAND_WORD) land_put(out, land_to_upper(c));
    else out.insert(out.end(), s.begin() + j, s.begin() + i);
    one = false;
  }
  return ok;
}

struct TropicalCost {
  U32    count = UINT32_MAX;
  double score = -std::numeric_limits<double>::infinity();

  static constexpr TropicalCost zero() noexcept { return {}; }
  static constexpr TropicalCost one()  noexcept { return {0, 0.0}; }

  TropicalCost otimes(double w) const noexcept {
    return count == UINT32_MAX ? zero() : TropicalCost{count + 1, score + w};
  }
};

// CCV1 dictionary methods:
//   0 = Literal (byte atoms 0..255)
//   1 = PathPiece-L (longest-last min-count)
//   2 = MinGram (tropical (min, +) semiring)
//   3 = Land v3.0 clodgram (0xF5..0xF9 text markers, capscode=false, right-grouped digit tie-break)
//   4 = Land47 v4.7 clodgram (0xF5..0xF9 text markers, capscode=true, right-grouped digit tie-break)
struct Vocab {
  U8               method    = 0;
  U32              size      = 0;
  U32              max_len   = 1;
  std::vector<U8>  pool;
  std::vector<U32> off;
  std::vector<double> scores;
  std::vector<U8>  numeric; // 1 iff all bytes in piece are ASCII digits '0'..'9'

  struct Slot { U64 h = 0; U32 id = UINT32_MAX; };
  std::vector<Slot> table;
  U32               mask = 0;
  std::array<U64, 256 * 4> prefix_pair{};
  std::array<U64, 256 * 4> suffix_pair{};
  std::array<U8,  256>     prefix_max{};
  std::array<U8,  256>     suffix_max{};

  static inline U64 hash_step(U64 h, U8 byte) noexcept {
    return (h ^ byte) * 0x94d049bb133111ebULL;
  }
  static inline U64 hash_finish(U64 h, U32 len) noexcept {
    h ^= U64(len) * 0xbf58476d1ce4e5b9ULL;
    return (h ^ (h >> 31)) | 1ULL;
  }
  static inline U64 hash_word(const U8* p, U32 len) noexcept {
    U64 h = 0x9e3779b97f4a7c15ULL;
    for (U32 i = 0; i < len; ++i) h = hash_step(h, p[i]);
    return hash_finish(h, len);
  }

  std::span<const U8> word(U32 id) const noexcept {
    return {pool.data() + off[id], off[id + 1] - off[id]};
  }

  U32 lookup_hashed(const U8* p, U32 len, U64 h) const noexcept {
    U32 idx = U32(h) & mask;
    while (true) {
      const Slot s = table[idx];
      if (s.h == 0) return UINT32_MAX;
      if (s.h == h) {
        const U32 lo = off[s.id], wlen = off[s.id + 1] - lo;
        if (wlen == len && std::memcmp(pool.data() + lo, p, len) == 0) return s.id;
      }
      idx = (idx + 1) & mask;
    }
  }

  U32 lookup(const U8* p, U32 len) const noexcept {
    if (len == 1) return p[0];
    if (table.empty() || len > max_len) return UINT32_MAX;
    return lookup_hashed(p, len, hash_word(p, len));
  }

  bool has_prefix_pair(U8 a, U8 b) const noexcept {
    return (prefix_pair[U32(a) * 4 + (b >> 6)] >> (b & 63)) & 1ULL;
  }
  bool has_suffix_pair(U8 a, U8 b) const noexcept {
    return (suffix_pair[U32(a) * 4 + (b >> 6)] >> (b & 63)) & 1ULL;
  }

  bool load_ccv1(std::span<const U8> raw) {
    if (raw.size() < 9 || std::memcmp(raw.data(), "CCV1", 4) != 0) return false;
    const U8 m = raw[4];
    if (m > 4) return false; // 0=Literal, 1=PathPiece-L, 2=MinGram, 3=Land, 4=Land47
    const U32 n = load_le32(raw.data() + 5);
    if (n < 256 || n > 65536) return false;

    std::vector<U8>  new_pool;
    std::vector<U32> new_off(n + 1, 0);
    std::vector<double> new_scores(n);
    std::vector<U8>  new_numeric(n, 0);
    U32 new_max_len = 1;

    size_t pos = 9;
    for (U32 i = 0; i < n; ++i) {
      if (pos + 12 > raw.size()) return false;
      const U32 len = load_le32(raw.data() + pos);
      double sc = 0;
      std::memcpy(&sc, raw.data() + pos + 4, 8);
      pos += 12;
      if (pos + len > raw.size() || len == 0 || len > kMaxPieceLen || !std::isfinite(sc)) return false;
      // Strictly validate byte atoms 0..255!
      if (i < 256 && (len != 1 || raw[pos] != U8(i))) return false;
      if (i >= 256 && len == 1) return false;
      new_off[i] = U32(new_pool.size());
      new_pool.insert(new_pool.end(), raw.data() + pos, raw.data() + pos + len);
      new_scores[i] = sc;
      bool all_digits = true;
      for (U32 k = 0; k < len; ++k) {
        if (raw[pos + k] < '0' || raw[pos + k] > '9') { all_digits = false; break; }
      }
      new_numeric[i] = all_digits ? 1u : 0u;
      new_max_len = std::max(new_max_len, len);
      pos += len;
    }
    new_off[n] = U32(new_pool.size());
    if (pos != raw.size()) return false;

    U32 cap = 1024;
    while (cap < n * 4) cap <<= 1;
    std::vector<Slot> new_table(cap, Slot{});
    const U32 new_mask = cap - 1;
    std::array<U64, 256 * 4> new_pp{};
    std::array<U64, 256 * 4> new_sp{};
    std::array<U8,  256>     new_pm{};
    std::array<U8,  256>     new_sm{};
    new_pm.fill(1);
    new_sm.fill(1);

    for (U32 i = 256; i < n; ++i) {
      const U32 lo = new_off[i], wlen = new_off[i + 1] - lo;
      const U8* wp = new_pool.data() + lo;
      const U64 h = hash_word(wp, wlen);
      U32 idx = U32(h) & new_mask;
      while (new_table[idx].h != 0) {
        if (new_table[idx].h == h) {
          const U32 elo = new_off[new_table[idx].id], elen = new_off[new_table[idx].id + 1] - elo;
          if (elen == wlen && std::memcmp(new_pool.data() + elo, wp, wlen) == 0) return false; // duplicate
        }
        idx = (idx + 1) & new_mask;
      }
      new_table[idx] = {h, i};
      new_pp[U32(wp[0]) * 4 + (wp[1] >> 6)] |= U64(1) << (wp[1] & 63);
      new_sp[U32(wp[wlen - 2]) * 4 + (wp[wlen - 1] >> 6)] |= U64(1) << (wp[wlen - 1] & 63);
      new_pm[wp[0]]        = std::max<U8>(new_pm[wp[0]], U8(wlen));
      new_sm[wp[wlen - 1]] = std::max<U8>(new_sm[wp[wlen - 1]], U8(wlen));
    }

    method      = m;
    size        = n;
    max_len     = new_max_len;
    pool        = std::move(new_pool);
    off         = std::move(new_off);
    scores      = std::move(new_scores);
    numeric     = std::move(new_numeric);
    table       = std::move(new_table);
    mask        = new_mask;
    prefix_pair = new_pp;
    suffix_pair = new_sp;
    prefix_max  = new_pm;
    suffix_max  = new_sm;
    return true;
  }

  std::vector<U16> tile(std::span<const U8> s) const {
    const size_t n = s.size();
    std::vector<U16> ids;
    if (n == 0) return ids;
    if (method == 0 || size <= 256) {
      ids.resize(n);
      for (size_t i = 0; i < n; ++i) ids[i] = s[i];
      return ids;
    }

    if (method == 1) {
      std::vector<U32> dp_cnt(n + 1, UINT32_MAX);
      std::vector<U16> choice(n + 1, 0);
      std::vector<U8>  width(n + 1, 1);
      dp_cnt[0] = 0;
      for (size_t i = 1; i <= n; ++i) {
        const U8 last_b = s[i - 1];
        U32 best_c  = dp_cnt[i - 1] + 1;
        U16 best_id = last_b;
        U8  best_k  = 1;
        if (i >= 2 && has_suffix_pair(s[i - 2], last_b)) {
          const U32 L = U32(std::min<size_t>(suffix_max[last_b], i));
          for (U32 k = 2; k <= L; ++k) {
            if (dp_cnt[i - k] + 1 > best_c) continue;
            const U32 id = lookup(s.data() + i - k, k);
            if (id != UINT32_MAX) {
              best_c  = dp_cnt[i - k] + 1;
              best_id = U16(id);
              best_k  = U8(k);
            }
          }
        }
        dp_cnt[i] = best_c;
        choice[i] = best_id;
        width[i]  = best_k;
      }
      ids.reserve(dp_cnt[n]);
      for (size_t i = n; i > 0; i -= width[i]) ids.push_back(choice[i]);
      std::reverse(ids.begin(), ids.end());
      return ids;
    }

    // method == 2 (MinGram), 3 (Land v3.0 clodgram), 4 (Land47 v4.7 clodgram)
    const bool digit_ties = (method == 3 || method == 4);
    std::vector<TropicalCost> dp(n + 1, TropicalCost::zero());
    std::vector<U16> choice(n, 0);
    std::vector<U8>  width(n, 1);
    dp[n] = TropicalCost::one();
    for (size_t i = n; i-- > 0;) {
      const U8 b0 = s[i];
      TropicalCost best = dp[i + 1].otimes(scores[b0]);
      U16 best_id = b0;
      U8  best_k  = 1;
      if (i + 1 < n && has_prefix_pair(b0, s[i + 1])) {
        const U32 L = U32(std::min<size_t>(prefix_max[b0], n - i));
        U64 h = hash_step(0x9e3779b97f4a7c15ULL, b0);
        for (U32 k = 2; k <= L; ++k) {
          h = hash_step(h, s[i + k - 1]);
          if (dp[i + k].count + 1 > best.count) continue;
          const U32 id = lookup_hashed(s.data() + i, k, hash_finish(h, k));
          if (id == UINT32_MAX) continue;
          const TropicalCost cand = dp[i + k].otimes(scores[id]);
          if (cand.count < best.count) {
            best    = cand;
            best_id = U16(id);
            best_k  = U8(k);
          } else if (cand.count == best.count) {
            if (cand.score < best.score) continue;
            // Right-grouped digit tie-break (Land / Claude 4.7): visiting shortest-first,
            // ignore a longer all-digit piece on an exact (count, score) tie!
            if (digit_ties && cand.score == best.score && numeric[id]) continue;
            best    = cand;
            best_id = U16(id);
            best_k  = U8(k);
          }
        }
      }
      dp[i]     = best;
      choice[i] = best_id;
      width[i]  = best_k;
    }
    ids.reserve(dp[0].count);
    for (size_t i = 0; i < n; i += width[i]) ids.push_back(choice[i]);
    return ids;
  }
};

static inline std::vector<U16> encode_ids(const Forest& canonical, const Vocab& vocab) {
  std::vector<U16> ids;
  ids.reserve(canonical.wire.size());
  const bool use_land = (vocab.method == 3 || vocab.method == 4);
  const bool capscode = (vocab.method == 4);
  for (const auto& s : canonical.spans) {
    if (s.kind == SPAN_HEADER || s.kind == SPAN_META || s.kind == SPAN_SUPPORT ||
        s.kind == SPAN_CLOSE || s.kind == SPAN_LITERAL || s.kind == SPAN_PENDING) {
      for (U64 p = s.wire_lo; p < s.wire_hi; ++p) ids.push_back(canonical.wire[p]);
    } else if (s.kind == SPAN_VALUES) {
      const auto slice = std::span<const U8>(canonical.wire.data() + s.wire_lo, s.wire_hi - s.wire_lo);
      if (use_land && is_text_u8_enclosure(canonical, s.owner)) {
        const auto marked = land_mark(slice, capscode);
        const auto tiled  = vocab.tile(marked);
        ids.insert(ids.end(), tiled.begin(), tiled.end());
      } else {
        const auto tiled = vocab.tile(slice);
        ids.insert(ids.end(), tiled.begin(), tiled.end());
      }
    }
  }
  return ids;
}

// Native streaming uint16 ID transducer with:
//   - strictly pre-action scope hash (`current_scope_u16`)
//   - Land/Land47 streaming text-leaf unmarking (`0xF5..0xF9`)
//   - canonical re-tiling audit on every intact SPAN_VALUES slice
//   - actor turn handoff checkpoints (`commit_actor_handoff`)
class IDTransducer {
  const Vocab*     vocab_ = nullptr;
  Transducer       tx_;
  U64              bad_ids_            = 0;
  U64              bad_compounds_      = 0;
  U64              noncanonical_spans_ = 0;
  U64              tokens_pushed_      = 0;
  U64              handoff_count_      = 0;
  std::vector<U64> handoff_positions_;

  bool             in_values_          = false;
  bool             in_text_land_       = false;
  U32              active_enc_idx_     = kNoParent;
  std::vector<U16> span_ids_;
  std::vector<U8>  span_raw_bytes_;
  LandUnmarker     unmarker_;

  void maybe_enter_values() {
    if (!in_values_ && tx_.in_values_frame()) {
      in_values_ = true;
      active_enc_idx_ = tx_.current_enc_idx();
      span_ids_.clear();
      span_raw_bytes_.clear();
      const bool use_land = vocab_ && (vocab_->method == 3 || vocab_->method == 4);
      in_text_land_ = use_land && tx_.current_enclosure_is_text_u8();
      if (in_text_land_) unmarker_.reset(tx_.current_values_rem());
    }
  }

  void audit_completed_span(bool was_text_land, bool unmarker_malformed) {
    if (!vocab_ || !tx_.last_values_completed(active_enc_idx_)) return;
    bool ok = !unmarker_malformed;
    if (ok) {
      if (was_text_land) {
        const auto marked = land_mark(span_raw_bytes_, vocab_->method == 4);
        const auto expected = vocab_->tile(marked);
        ok = (expected == span_ids_);
      } else {
        const auto expected = vocab_->tile(span_raw_bytes_);
        ok = (expected == span_ids_);
      }
    }
    if (!ok) {
      ++noncanonical_spans_;
      tx_.mark_enclosure_noncanonical(active_enc_idx_);
    }
  }

  void feed_outside_bytes(std::span<const U8> bytes) {
    size_t pos = 0;
    while (pos < bytes.size()) {
      maybe_enter_values();
      if (in_values_) {
        // Remainder of an out-of-place compound entered SPAN_VALUES.
        if (in_text_land_) {
          std::vector<U8> dec, leftover;
          unmarker_.push(bytes.subspan(pos), dec, leftover);
          if (!dec.empty()) {
            span_raw_bytes_.insert(span_raw_bytes_.end(), dec.begin(), dec.end());
            tx_.feed(dec);
          }
          if (unmarker_.done) {
            if (unmarker_.malformed || !leftover.empty()) ++bad_compounds_;
            audit_completed_span(true, unmarker_.malformed);
            in_values_ = false;
            in_text_land_ = false;
            if (!leftover.empty()) feed_outside_bytes(leftover);
          }
          return;
        }
        const U64 rem = tx_.current_values_rem();
        const size_t take = size_t(std::min<U64>(bytes.size() - pos, rem));
        const auto sub = bytes.subspan(pos, take);
        span_raw_bytes_.insert(span_raw_bytes_.end(), sub.begin(), sub.end());
        tx_.feed(sub);
        pos += take;
        if (!tx_.in_values_frame()) {
          audit_completed_span(false, false);
          in_values_ = false;
        }
        continue;
      }
      // Feed 1 byte at a time outside SPAN_VALUES so we catch the exact transition into FR_VALUES!
      tx_.feed(bytes.subspan(pos, 1));
      ++pos;
    }
    maybe_enter_values();
  }

  void apply_audit_flags(Forest& f) const noexcept {
    if (in_values_ && in_text_land_ && !unmarker_.done && unmarker_.produced >= unmarker_.count) {
      f.pending = true;
      if (!f.spans.empty()) f.spans[0].flags &= U8(~FLAG_INTACT);
    }
    f.invalid_ids = bad_ids_;
    f.misplaced_compounds = bad_compounds_;
    f.noncanonical_spans = noncanonical_spans_;
    if ((bad_ids_ || bad_compounds_ || noncanonical_spans_) && !f.spans.empty())
      f.spans[0].flags &= U8(~FLAG_INTACT);
  }

public:
  explicit IDTransducer(const Vocab* vocab) : vocab_(vocab) {}

  U16 current_scope_u16() const noexcept { return tx_.current_scope_u16(); }
  U64 tokens_pushed() const noexcept { return tokens_pushed_; }
  U64 handoff_count() const noexcept { return handoff_count_; }
  const std::vector<U64>& handoff_positions() const noexcept { return handoff_positions_; }

  void push_id(U16 id) {
    ++tokens_pushed_;
    U8 oor_bytes[2];
    std::span<const U8> w;
    if (vocab_ && id < vocab_->size) {
      w = vocab_->word(id);
    } else {
      ++bad_ids_;
      tx_.mark_enclosure_noncanonical(tx_.current_enc_idx());
      oor_bytes[0] = U8(id & 0xFFu);
      oor_bytes[1] = U8(id >> 8);
      w = oor_bytes;
    }

    maybe_enter_values();
    if (!in_values_) {
      if (id >= 256 && vocab_ && id < vocab_->size) {
        ++bad_compounds_;
        tx_.mark_enclosure_noncanonical(tx_.current_enc_idx());
      }
      feed_outside_bytes(w);
      return;
    }

    span_ids_.push_back(id);
    if (in_text_land_) {
      std::vector<U8> dec, leftover;
      unmarker_.push(w, dec, leftover);
      if (!dec.empty()) {
        span_raw_bytes_.insert(span_raw_bytes_.end(), dec.begin(), dec.end());
        tx_.feed(dec);
      }
      if (unmarker_.done) {
        if (unmarker_.malformed || !leftover.empty()) ++bad_compounds_;
        audit_completed_span(true, unmarker_.malformed);
        in_values_ = false;
        in_text_land_ = false;
        if (!leftover.empty()) feed_outside_bytes(leftover);
      }
      return;
    }

    const U64 rem = tx_.current_values_rem();
    const size_t take = size_t(std::min<U64>(w.size(), rem));
    const auto sub = w.subspan(0, take);
    span_raw_bytes_.insert(span_raw_bytes_.end(), sub.begin(), sub.end());
    tx_.feed(sub);
    if (take < w.size()) {
      ++bad_compounds_;
      tx_.mark_enclosure_noncanonical(active_enc_idx_);
    }
    if (!tx_.in_values_frame()) {
      audit_completed_span(false, false);
      in_values_ = false;
      if (take < w.size()) feed_outside_bytes(w.subspan(take));
    }
  }

  void push_ids(std::span<const U16> ids) {
    for (U16 id : ids) push_id(id);
  }

  Forest snapshot() const {
    Forest f = tx_.snapshot();
    apply_audit_flags(f);
    return f;
  }

  // Record an actor handoff boundary and return the committed Forest snapshot
  // without tearing down the live streaming transducer state.
  Forest commit_actor_handoff(bool emit_close = false) {
    if (emit_close) push_id(kClose);
    ++handoff_count_;
    handoff_positions_.push_back(tokens_pushed_);
    return snapshot();
  }

  Forest finish() && {
    if (in_values_ && in_text_land_) {
      std::vector<U8> tail;
      unmarker_.flush_pending(tail);
      if (!tail.empty()) tx_.feed(tail);
    }
    Forest f = std::move(tx_).finish();
    apply_audit_flags(f);
    return f;
  }
};

static inline Forest detokenize_ids(std::span<const U16> ids, const Vocab& vocab) {
  IDTransducer tx(&vocab);
  tx.push_ids(ids);
  return std::move(tx).finish();
}

// Encode CCA3 wire into (ids_u16, scopes_u16) where scopes_u16[i] is the
// strictly pre-action enclosing closure scope hash for token i.
static inline std::pair<std::vector<U16>, std::vector<U16>> encode_to_ids_with_scopes(
    std::span<const U8> wire,
    const Vocab& vocab) {
  const Forest f = detokenize(wire);
  std::vector<U16> ids = encode_ids(f, vocab);
  std::vector<U16> scopes(ids.size(), 0);
  IDTransducer tx(&vocab);
  for (size_t i = 0; i < ids.size(); ++i) {
    scopes[i] = tx.current_scope_u16();
    tx.push_id(ids[i]);
  }
  return {std::move(ids), std::move(scopes)};
}

// ---------------------------------------------------------------------------
// 7. Pre-Action Engram Cursor (12S / 8E / 4M = 24 SplitMix64 Heads)
// ---------------------------------------------------------------------------

static constexpr U32 kEngramSerialHeads    = 12;
static constexpr U32 kEngramEnclosureHeads = 8;
static constexpr U32 kEngramMixedHeads     = 4;
static constexpr U32 kEngramTotalHeads     = 24;

struct EngramStepKeys {
  std::array<U64, kEngramSerialHeads>    serial{};
  std::array<U64, kEngramEnclosureHeads> enclosure{};
  std::array<U64, kEngramMixedHeads>     mixed{};
  std::array<U32, kEngramTotalHeads>     buckets{};
};

class EngramCursor {
  struct ScopeSlot {
    U16 tag   = 0;
    U16 prev1 = 0;
    U16 prev2 = 0;
    U8  count = 0;
    U8  valid = 0;
  };

  std::array<U16, 4>       id_hist_{};
  std::array<U16, 4>       sc_hist_{};
  U64                      step_count_ = 0;
  std::array<ScopeSlot, 64> scope_cache_{};

  static constexpr std::array<U64, 12> kSaltS = {
      0x243f6a8885a308d3ULL, 0x13198a2e03707344ULL, 0xa4093822299f31d0ULL, 0x082efa98ec4e6c89ULL,
      0x452821e638d01377ULL, 0xbe5466cf34e90c6cULL, 0xc0ac29b7c97c50ddULL, 0x3f84d5b5b5470917ULL,
      0x9216d5d98979fb1bULL, 0xd1310ba698dfb5acULL, 0x2ffd72dbd01adfb7ULL, 0xb8e1afed6a267e96ULL,
  };
  static constexpr std::array<U64, 8> kSaltE = {
      0xba7c9045f12c7f99ULL, 0x24a19947b3916cf7ULL, 0x0801f2e2858efc16ULL, 0x636920d871574e69ULL,
      0xa458fea3f4933d7eULL, 0x0d95748f728eb658ULL, 0x718bcd5882154aeeULL, 0x7b54a41dc25a59b5ULL,
  };
  static constexpr std::array<U64, 4> kSaltM = {
      0x9c30d5392af26013ULL, 0xc5d1b023286085f0ULL, 0xca417918b8db38efULL, 0x8e79dcb0603a180eULL,
  };

  static inline U64 mix2(U64 salt, U64 a, U64 b) noexcept {
    return splitmix64(splitmix64(salt ^ a) ^ b);
  }
  static inline U64 mix3(U64 salt, U64 a, U64 b, U64 c) noexcept {
    return splitmix64(mix2(salt, a, b) ^ c);
  }
  static inline U64 mix4(U64 salt, U64 a, U64 b, U64 c, U64 d) noexcept {
    return splitmix64(mix3(salt, a, b, c) ^ d);
  }
  static inline U64 mix5(U64 salt, U64 a, U64 b, U64 c, U64 d, U64 e) noexcept {
    return splitmix64(mix4(salt, a, b, c, d) ^ e);
  }

public:
  void reset() noexcept {
    id_hist_.fill(0);
    sc_hist_.fill(0);
    step_count_ = 0;
    scope_cache_.fill(ScopeSlot{});
  }

  // Strictly causal step using ONLY (ids[0..t], pre-action scopes[0..t]).
  EngramStepKeys step(U16 id_t, U16 scope_t, U64 num_buckets = 131072) noexcept {
    const U64 x0 = U64(id_t);
    const U64 x1 = (step_count_ >= 1) ? U64(id_hist_[0]) : 0x10001ULL;
    const U64 x2 = (step_count_ >= 2) ? U64(id_hist_[1]) : 0x10002ULL;
    const U64 x3 = (step_count_ >= 3) ? U64(id_hist_[2]) : 0x10003ULL;

    const U64 s0 = U64(scope_t);
    const U64 s1 = (step_count_ >= 1) ? U64(sc_hist_[0]) : 0x20001ULL;
    const U64 s2 = (step_count_ >= 2) ? U64(sc_hist_[1]) : 0x20002ULL;

    ScopeSlot& slot = scope_cache_[scope_t & 63u];
    const bool hit = (slot.valid != 0 && slot.tag == scope_t);
    const U64 e1 = (hit && slot.count >= 1) ? U64(slot.prev1) : 0x30001ULL;
    const U64 e2 = (hit && slot.count >= 2) ? U64(slot.prev2) : 0x30002ULL;

    EngramStepKeys out{};

    // 12 Serial heads: 4x 2-gram, 4x 3-gram, 4x 4-gram
    for (U32 h = 0; h < 4; ++h) out.serial[h]     = mix2(kSaltS[h],     x1, x0);
    for (U32 h = 0; h < 4; ++h) out.serial[4 + h] = mix3(kSaltS[4 + h], x2, x1, x0);
    for (U32 h = 0; h < 4; ++h) out.serial[8 + h] = mix4(kSaltS[8 + h], x3, x2, x1, x0);

    // 8 Enclosure-scoped heads: 2x (s0,x0), 2x (s0,e1,x0), 2x (s0,e2,e1,x0), 2x (s1,s0,x0)
    for (U32 h = 0; h < 2; ++h) out.enclosure[h]     = mix2(kSaltE[h],     s0, x0);
    for (U32 h = 0; h < 2; ++h) out.enclosure[2 + h] = mix3(kSaltE[2 + h], s0, e1, x0);
    for (U32 h = 0; h < 2; ++h) out.enclosure[4 + h] = mix4(kSaltE[4 + h], s0, e2, e1, x0);
    for (U32 h = 0; h < 2; ++h) out.enclosure[6 + h] = mix3(kSaltE[6 + h], s1, s0, x0);

    // 4 Mixed heads: serial-x-enclosure cross terms
    out.mixed[0] = mix3(kSaltM[0], s0, x1, x0);
    out.mixed[1] = mix4(kSaltM[1], s0, x2, x1, x0);
    out.mixed[2] = mix4(kSaltM[2], s2, s1, s0, x0);
    out.mixed[3] = mix5(kSaltM[3], s0, x3, x2, x1, x0);

    if (num_buckets > 0) {
      const bool pow2 = (num_buckets & (num_buckets - 1)) == 0;
      const U64 bmask = num_buckets - 1;
      auto bkt = [&](U64 k) noexcept -> U32 { return U32(pow2 ? (k & bmask) : (k % num_buckets)); };
      for (U32 h = 0; h < kEngramSerialHeads; ++h)    out.buckets[h]      = bkt(out.serial[h]);
      for (U32 h = 0; h < kEngramEnclosureHeads; ++h) out.buckets[12 + h] = bkt(out.enclosure[h]);
      for (U32 h = 0; h < kEngramMixedHeads; ++h)     out.buckets[20 + h] = bkt(out.mixed[h]);
    }

    // Update rolling histories AFTER emitting step t keys.
    id_hist_[3] = id_hist_[2];
    id_hist_[2] = id_hist_[1];
    id_hist_[1] = id_hist_[0];
    id_hist_[0] = id_t;

    sc_hist_[3] = sc_hist_[2];
    sc_hist_[2] = sc_hist_[1];
    sc_hist_[1] = sc_hist_[0];
    sc_hist_[0] = scope_t;

    if (hit) {
      slot.prev2 = slot.prev1;
      slot.prev1 = id_t;
      if (slot.count < 2) ++slot.count;
    } else {
      slot.tag   = scope_t;
      slot.prev1 = id_t;
      slot.prev2 = 0;
      slot.count = 1;
      slot.valid = 1;
    }
    ++step_count_;
    return out;
  }
};

struct EngramBatchKeys {
  std::vector<U64> serial_keys;    // T * 12
  std::vector<U64> enclosure_keys; // T * 8
  std::vector<U64> mixed_keys;     // T * 4
  std::vector<U32> buckets_24head; // T * 24
};

static inline EngramBatchKeys engram_extract_keys(
    std::span<const U16> ids,
    std::span<const U16> scopes,
    U64 num_buckets = 131072) {
  const size_t T = std::min(ids.size(), scopes.size());
  EngramBatchKeys out{};
  out.serial_keys.resize(T * kEngramSerialHeads);
  out.enclosure_keys.resize(T * kEngramEnclosureHeads);
  out.mixed_keys.resize(T * kEngramMixedHeads);
  out.buckets_24head.resize(T * kEngramTotalHeads);

  EngramCursor cursor;
  for (size_t t = 0; t < T; ++t) {
    const auto st = cursor.step(ids[t], scopes[t], num_buckets);
    std::memcpy(out.serial_keys.data()    + t * kEngramSerialHeads,    st.serial.data(),    sizeof(st.serial));
    std::memcpy(out.enclosure_keys.data() + t * kEngramEnclosureHeads, st.enclosure.data(), sizeof(st.enclosure));
    std::memcpy(out.mixed_keys.data()     + t * kEngramMixedHeads,     st.mixed.data(),     sizeof(st.mixed));
    std::memcpy(out.buckets_24head.data() + t * kEngramTotalHeads,     st.buckets.data(),   sizeof(st.buckets));
  }
  return out;
}

} // namespace cca
