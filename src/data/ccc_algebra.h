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
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>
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

static constexpr U8  kMagic[4]    = {'C', 'C', 'A', '3'};
static constexpr U64 kMaxExtent   = U64(1) << 54; // <= 9 levels of 64-ary pyramid
static constexpr U32 kMaxLevels   = 9;
static constexpr U32 kMaxMeta     = 65535;
static constexpr U32 kMaxDepth    = 256;          // POD pushdown stack depth
static constexpr U32 kNoParent    = UINT32_MAX;   // root-level enclosure (derived, never on wire)

static constexpr U8  kClose       = 0x00;         // Unmark / close one enclosure (or stream)
static constexpr U8  BIT_EXTENT   = 0x01;         // varint(extent) follows
static constexpr U8  BIT_SPEC     = 0x02;         // val_spec(u8) follows
static constexpr U8  BIT_META     = 0x04;         // varint(meta_len) + meta follows
static constexpr U8  BIT_SUPPORT  = 0x08;         // 64-ary bit-vector pyramid follows
static constexpr U8  BIT_VALUES   = 0x10;         // packed values follow
static constexpr U8  BIT_LEAF     = 0x20;         // self-closing leaf (0 trailing 0x00 bytes)
static constexpr U8  BIT_ACCUM    = 0x40;         // union BIT_SUPPORT sites onto inherited scope sites

// val_spec(u8): bits 0..2 = width_code in {0..7} -> bit_width in {0,1,2,4,8,16,32,64}
//               bit  3    = signed_zigzag (0=raw unsigned, 1=nonzero zigzag signed)
//               bits 4..7 = 0 (reserved; nonzero triggers Q50 1-level unenclosure)
static constexpr U8  kSpecWidthMask = 0x07;
static constexpr U8  kSpecSignedBit = 0x08;
static constexpr U8  kSpecValidMask = 0x0F;

static constexpr U8 kWidthFromCode[8] = {0, 1, 2, 4, 8, 16, 32, 64};

static inline U8 make_val_spec(U8 bit_width, bool is_signed) noexcept {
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
  return U8(code | (is_signed ? kSpecSignedBit : 0u));
}

static inline U8 spec_bit_width(U8 spec) noexcept { return kWidthFromCode[spec & kSpecWidthMask]; }
static inline bool spec_is_signed(U8 spec) noexcept { return (spec & kSpecSignedBit) != 0; }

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

static inline U64 zigzag_nz_encode(I64 v) noexcept {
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
  if (!n) return;
  if (b == 0) {
    const I64 v = is_signed ? 1 : 0;
    for (U64 i = 0; i < n; ++i) dst[i] = v;
    return;
  }
  auto store = [&](U64 i, U64 u) noexcept {
    dst[i] = is_signed ? zigzag_nz_decode(u) : I64(u);
  };
  switch (b) {
    case 8:
      if (!is_signed) {
        for (U64 i = 0; i < n; ++i) dst[i] = I64(src[i]);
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
  U8 bit_width = 0xFF;  // 0xFF = auto-select min power-of-2; 0xFE = inherit from parent
  bool accum_support = false;
  bool emit_support = true;
  bool emit_values = true;
  std::span<const U8>  meta;
  std::span<const U8>  raw_bytes;
  std::span<const I64> dense_i64;
  std::span<const U64> sparse_sites;
  std::span<const I64> sparse_values;
  std::vector<EnclosureSpec> children;
};

static inline void emit_pyramid_sparse(
    U64 N, std::span<const U64> sites, std::vector<U8>& out) {
  const U32 H = pyramid_height(N);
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
    U32 H, std::array<std::vector<U64>, kMaxLevels>& levels, std::vector<U8>& out) {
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

  std::vector<U8> sup_body;
  std::vector<U64> codes;
  U8 eff_bw = 0;
  bool eff_signed = enc.is_signed;
  bool actually_has_support = false;
  bool actually_has_values  = false;

  if (enc.emit_support && eff_ext > 0 &&
      (!enc.raw_bytes.empty() || !enc.dense_i64.empty() ||
       !enc.sparse_sites.empty() || enc.emit_values)) {
    actually_has_support = true;
    const U32 H = pyramid_height(eff_ext);
    if (!enc.raw_bytes.empty()) {
      std::array<std::vector<U64>, kMaxLevels> levels;
      const U64 leaf_words = (eff_ext + 63) >> 6;
      levels[0].resize(leaf_words);
      codes.reserve(eff_ext);
      for (U64 w = 0; w < leaf_words; ++w) {
        const U64 base = w << 6;
        const U64 len  = std::min<U64>(64, eff_ext - base);
        const U64 m    = nonzero_mask_u8_64(enc.raw_bytes.data() + base, len);
        levels[0][w]   = m;
        U64 bits = m;
        while (bits) {
          const unsigned k = unsigned(std::countr_zero(bits));
          codes.push_back(enc.raw_bytes[base + k]);
          bits &= bits - 1;
        }
      }
      emit_pyramid_dense_levels(H, levels, sup_body);
      eff_signed = false;
      eff_bw = (enc.bit_width == 0xFF) ? U8(8) : (enc.bit_width == 0xFE ? spec_bit_width(inherited.val_spec) : enc.bit_width);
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
          const U64 c = eff_signed ? zigzag_nz_encode(v) : U64(v);
          max_code = std::max(max_code, c);
          codes.push_back(c);
          bits &= bits - 1;
        }
      }
      emit_pyramid_dense_levels(H, levels, sup_body);
      eff_bw = (enc.bit_width == 0xFF) ? min_power2_width(max_code, !codes.empty())
                                       : (enc.bit_width == 0xFE ? spec_bit_width(inherited.val_spec) : enc.bit_width);
    } else {
      // Sparse (including empty void pyramid when sparse_sites is empty).
      U64 max_code = 0;
      codes.reserve(enc.sparse_sites.size());
      for (size_t i = 0; i < enc.sparse_sites.size(); ++i) {
        const I64 v = (i < enc.sparse_values.size()) ? enc.sparse_values[i] : 0;
        const U64 c = eff_signed ? zigzag_nz_encode(v) : U64(v);
        max_code = std::max(max_code, c);
        codes.push_back(c);
      }
      emit_pyramid_sparse(eff_ext, enc.sparse_sites, sup_body);
      eff_bw = (enc.bit_width == 0xFF) ? min_power2_width(max_code, !codes.empty())
                                       : (enc.bit_width == 0xFE ? spec_bit_width(inherited.val_spec) : enc.bit_width);
    }
    actually_has_values = enc.emit_values && !codes.empty();
  } else if (!enc.emit_support && enc.emit_values && !enc.sparse_values.empty()) {
    // Inherited-support value enclosure (e.g. progressive bit-plane refinement!):
    // 0 support pyramid bytes!
    actually_has_values = true;
    eff_bw = (enc.bit_width == 0xFE) ? spec_bit_width(inherited.val_spec)
                                     : (enc.bit_width == 0xFF ? U8(1) : enc.bit_width);
    eff_signed = (enc.bit_width == 0xFE) ? spec_is_signed(inherited.val_spec) : enc.is_signed;
    codes.resize(enc.sparse_values.size());
    for (size_t i = 0; i < enc.sparse_values.size(); ++i) {
      codes[i] = eff_signed ? zigzag_nz_encode(enc.sparse_values[i]) : U64(enc.sparse_values[i]);
    }
  } else {
    // Pure container / empty enclosure (may still set inherited val_spec!).
    if (enc.bit_width != 0xFE && enc.bit_width != 0xFF) {
      eff_bw = enc.bit_width;
    } else if (inherited.val_spec != 0xFF) {
      eff_bw = spec_bit_width(inherited.val_spec);
      eff_signed = spec_is_signed(inherited.val_spec);
    }
  }

  const U8 eff_spec = make_val_spec(eff_bw, eff_signed);
  const bool need_spec = (actually_has_values || enc.bit_width != 0xFE) &&
                         (eff_spec != inherited.val_spec) &&
                         (actually_has_values || (enc.bit_width != 0xFE && enc.bit_width != 0xFF));
  const bool is_leaf = enc.children.empty();

  U8 mark = 0;
  if (need_ext)                mark |= BIT_EXTENT;
  if (need_spec)               mark |= BIT_SPEC;
  if (!enc.meta.empty())       mark |= BIT_META;
  if (actually_has_support)    mark |= BIT_SUPPORT;
  if (actually_has_values)     mark |= BIT_VALUES;
  if (is_leaf)                 mark |= BIT_LEAF;
  if (enc.accum_support && actually_has_support) mark |= BIT_ACCUM;
  if (mark == 0)               mark = BIT_LEAF; // minimal 1B empty leaf mark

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
      const size_t base = wire.size();
      wire.resize(base + codes.size());
      for (size_t i = 0; i < codes.size(); ++i) wire[base + i] = U8(codes[i]);
    } else {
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
static inline std::vector<U8> encode_bytes(std::span<const U8> src, U32 kind_tag = fourcc('B','Y','T','E')) {
  U8 tag[4];
  store_le32(tag, kind_tag);
  EnclosureSpec root{};
  root.extent      = src.size();
  root.has_extent  = true;
  root.is_signed   = false;
  root.bit_width   = 8;
  root.meta        = tag;
  root.raw_bytes   = src;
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

// Convenience 3: coarse-to-fine signed stages -> nested chain (stage s+1 nested inside stage s)
// OR flat sibling stages under a single meta container!
// Nesting stage s+1 inside stage s makes prefix truncation drop tail stages cleanly with 0 future leakage.
static inline std::vector<U8> encode_stages(
    U32 kind_tag,
    std::span<const U8> meta,
    std::span<const std::span<const I64>> stages,
    bool nest_chain = true) {
  std::vector<U8> m(4 + meta.size());
  store_le32(m.data(), kind_tag);
  if (!meta.empty()) std::memcpy(m.data() + 4, meta.data(), meta.size());

  EnclosureSpec root{};
  root.meta         = m;
  root.emit_support = false;
  root.emit_values  = false;

  if (stages.empty()) return encode_enclosure(root);

  if (nest_chain) {
    // Build inside-out so stage 0 encloses stage 1 encloses ... stage S-1!
    auto make_stage = [&](size_t s) {
      EnclosureSpec e{};
      e.extent       = stages[s].size();
      e.has_extent   = true;
      e.is_signed    = true;
      e.bit_width    = 0xFF;
      e.emit_support = (e.extent > 0);
      e.emit_values  = (e.extent > 0);
      e.dense_i64    = stages[s];
      return e;
    };
    EnclosureSpec cur = make_stage(stages.size() - 1);
    for (size_t s = stages.size() - 1; s-- > 0;) {
      EnclosureSpec p = make_stage(s);
      p.children.push_back(std::move(cur));
      cur = std::move(p);
    }
    root.children.push_back(std::move(cur));
  } else {
    root.children.reserve(stages.size());
    for (size_t s = 0; s < stages.size(); ++s) {
      EnclosureSpec e{};
      e.extent       = stages[s].size();
      e.has_extent   = true;
      e.is_signed    = true;
      e.bit_width    = 0xFF;
      e.emit_support = (e.extent > 0);
      e.emit_values  = (e.extent > 0);
      e.dense_i64    = stages[s];
      root.children.push_back(std::move(e));
    }
  }
  return encode_enclosure(root);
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
    U8& out_top_plane,
    std::vector<U8>& wire,
    const ScopeBindings& parent_scope) {
  const U64 N = dense.size();
  U64 max_mag = 0;
  for (I64 v : dense) {
    const U64 m = v < 0 ? (U64(-(v + 1)) + 1) : U64(v);
    if (m > max_mag) max_mag = m;
  }
  if (max_mag == 0 || N == 0) {
    out_top_plane = min_plane;
    return;
  }
  const int top_p = int(std::bit_width(max_mag)) - 1;
  out_top_plane = U8(top_p);
  std::vector<U64> sig_mags;

  for (int p = top_p; p >= int(min_plane); --p) {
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

static inline std::vector<U8> encode_progressive_bitplanes(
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

  // Meta layout for progressive bit-plane root: [u32 kind_tag, u8 top_plane, u8 min_plane, user_meta...]
  std::vector<U8> full_meta(6 + meta.size());
  store_le32(full_meta.data(), kind_tag);
  full_meta[4] = top_p;
  full_meta[5] = min_plane;
  if (!meta.empty()) std::memcpy(full_meta.data() + 6, meta.data(), meta.size());

  std::vector<U8> wire(kMagic, kMagic + 4);
  const U8 root_mark = BIT_EXTENT | BIT_SPEC | BIT_META; // non-leaf container!
  const U8 root_spec = make_val_spec(1, false);          // 1-bit unsigned inherited by ALL planes!
  wire.push_back(root_mark);
  append_varint(N, wire);
  wire.push_back(root_spec);
  append_varint(full_meta.size(), wire);
  wire.insert(wire.end(), full_meta.begin(), full_meta.end());

  ScopeBindings sc{N, root_spec, true};
  U8 dummy_top = 0;
  append_progressive_bitplane_children(dense, min_plane, dummy_top, wire, sc);
  wire.push_back(kClose);
  return wire;
}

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
  bool                   closed       = false;
  bool                   pending      = false;
  U8                     pending_kind = 0;

  bool is_strict_valid() const noexcept {
    return lifted_count == 0 && !pending && !enclosures.empty() &&
           std::all_of(enclosures.begin(), enclosures.end(),
                       [](const Enclosure& e) { return e.complete && e.intact; });
  }

  std::vector<U8> replay_leaves() const {
    std::vector<U8> out;
    out.reserve(wire.size());
    for (const auto& s : spans) {
      if (s.kind == SPAN_LITERAL || s.kind == SPAN_HEADER || s.kind == SPAN_META ||
          s.kind == SPAN_SUPPORT || s.kind == SPAN_VALUES || s.kind == SPAN_CLOSE) {
        out.insert(out.end(), wire.begin() + s.wire_lo, wire.begin() + s.wire_hi);
      }
    }
    return out;
  }

  // Restore dense int64 array for a single enclosure (works even on partial/truncated streams).
  bool restore_enclosure_dense(U32 enc_idx, std::vector<I64>& dense) const {
    if (enc_idx >= enclosures.size()) return false;
    const auto& e = enclosures[enc_idx];
    dense.assign(e.extent, 0);
    for (U64 k = e.data_lo; k < e.data_hi; ++k) {
      if (sites[k] < e.extent) dense[sites[k]] = values[k];
    }
    return true;
  }

  // Restore progressive bit-plane dense reconstruction from a root progressive enclosure
  // and all its completed children (works on ANY literal byte prefix wire[:cut]!).
  bool restore_progressive_dense(U32 root_enc_idx, std::vector<I64>& dense) const {
    if (root_enc_idx >= enclosures.size()) return false;
    const auto& root = enclosures[root_enc_idx];
    if (root.meta_hi - root.meta_lo < 6) return false;
    const U8 top_p = wire[root.meta_lo + 4];
    const U64 N = root.extent;
    dense.assign(N, 0);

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
        const I64 mag = I64(U64(1) << cur_p);
        for (U64 k = ch.data_lo; k < ch.data_hi; ++k) {
          const U64 idx = sites[k];
          if (idx < N) {
            dense[idx] = values[k] ? -mag : mag;
            sig_sites.push_back(idx);
          }
        }
      } else if (ch.mark & BIT_VALUES) {
        // Refinement bits for already-significant sites at plane (cur_p - 1)!
        --cur_p;
        if (cur_p < 0) break;
        const I64 mag = I64(U64(1) << cur_p);
        const U64 cnt = std::min<U64>(sig_sites.size(), ch.data_hi - ch.data_lo);
        for (U64 j = 0; j < cnt; ++j) {
          if (values[ch.data_lo + j]) {
            const U64 idx = sig_sites[j];
            dense[idx] += (dense[idx] < 0) ? -mag : mag;
          }
        }
      }
    }
    return true;
  }

  // Restore contiguous raw bytes from either a single byte leaf enclosure or a nested span tree!
  // Zero redundant length metadata required: sums extents of value-bearing enclosures in preorder.
  bool restore_bytes(U32 root_enc_idx, std::vector<U8>& out) const {
    if (root_enc_idx >= enclosures.size()) return false;
    const auto& root = enclosures[root_enc_idx];
    if (!root.complete || !root.intact) return false;
    if (root.mark & BIT_LEAF) {
      out.assign(root.extent, 0);
      for (U64 k = root.data_lo; k < root.data_hi; ++k) {
        if (sites[k] >= root.extent) return false;
        out[sites[k]] = U8(values[k]);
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
    for (U32 i = root_enc_idx + 1; i < enclosures.size(); ++i) {
      if (!is_desc(i)) break;
      const auto& e = enclosures[i];
      if (!e.complete || !e.intact) return false;
      if (e.extent > 0 && ((e.mark & BIT_SUPPORT) || (e.mark & BIT_VALUES))) {
        parts.push_back(i);
        total += e.extent;
      }
    }
    out.assign(total, 0);
    U64 off = 0;
    for (U32 idx : parts) {
      const auto& e = enclosures[idx];
      for (U64 k = e.data_lo; k < e.data_hi; ++k) {
        if (sites[k] >= e.extent) return false;
        out[off + sites[k]] = U8(values[k]);
      }
      off += e.extent;
    }
    return true;
  }
};

// ---------------------------------------------------------------------------
// 5. Defunctionalized POD Pushdown Transducer (Pure Void-Algebra + Q50)
// ---------------------------------------------------------------------------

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
    if (!(f.mark & BIT_ACCUM)) scope_sites_.resize(f.saved_scope_sites);
    --sp_;
  }

  void enter_payload_after_meta() {
    Frame& f = stack_[sp_];
    if (f.mark & BIT_SUPPORT) {
      cur_height_ = pyramid_height(f.extent);
      cur_sup_lo_ = wire_pos_;
      level_bases_.assign(1, 0);
      next_level_bases_.clear();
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

    push_span(f.span_idx, f.enc_idx, SPAN_SUPPORT, FLAG_COMPLETE | FLAG_INTACT,
              cur_sup_lo_, wire_pos_, f.val_spec, f.mark);

    const U64 occ = next_level_bases_.size();
    auto& e = out_.enclosures[f.enc_idx];
    if (occ > 0) {
      const U64 dlo = out_.sites.size();
      out_.sites.insert(out_.sites.end(), next_level_bases_.begin(), next_level_bases_.end());
      out_.values.resize(dlo + occ, 0);
      e.data_lo = dlo;
      e.data_hi = dlo + occ;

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
      // Explicit void support (0 occupied sites): no values follow!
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
    stack_[0] = {FR_ABSORB, 0, 0, 0, 0, kNoParent, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, false, false};
    stack_[1] = {FR_MAGIC,  0, 0, 0, 0, kNoParent, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, false, false};
    sp_ = 1;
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
          child.mark     = b;
          child.val_spec = f.val_spec;
          child.span_idx = espan;
          child.enc_idx  = eidx;
          child.extent   = f.extent;
          child.meta_lo  = f.meta_lo;
          child.meta_hi  = f.meta_hi;
          child.start_pos = tlo;
          child.hdr_lo    = tlo;
          child.sites_lo  = f.sites_lo;
          child.sites_hi  = f.sites_hi;
          child.saved_scope_sites = scope_sites_.size();
          child.has_ext   = f.has_ext;
          child.has_spec  = f.has_spec;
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
            f.hdr_lo = wire_pos_;
            begin_next_phase();
          }
          break;
        }

        case FR_SUPPORT: {
          if (acc_len_ == 0 && U64(end - in) >= 8) {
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
            const U32 take = U32(std::min<U64>(8 - acc_len_, U64(end - in)));
            std::memcpy(acc_ + acc_len_, in, take);
            acc_len_ += take; in += take; wire_pos_ += take;
            if (acc_len_ == 8) {
              const U64 w = load_le64(acc_);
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

  Forest finish() && {
    const Frame& top = stack_[sp_];
    if (top.kind != FR_ABSORB &&
        !(top.kind == FR_BODY && top.enc_idx == kNoParent && acc_len_ == 0)) {
      out_.pending      = true;
      out_.pending_kind = top.kind;
      U64 committed = 0;
      for (const auto& s : out_.spans) {
        if (s.kind == SPAN_LITERAL || s.kind == SPAN_HEADER || s.kind == SPAN_META ||
            s.kind == SPAN_SUPPORT || s.kind == SPAN_VALUES || s.kind == SPAN_CLOSE) {
          committed = std::max(committed, s.wire_hi);
        }
      }
      if (committed < wire_pos_) {
        emit_literal(top.span_idx, top.enc_idx, committed, wire_pos_);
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
  for (size_t i = E; i-- > 0;) {
    const U32 p = f.enclosures[i].parent;
    if (closed[i] && p != kNoParent && p < i) closed[p] = 1;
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
// 6. Band-Limited Tropical (min, +) Semiring Dictionary (CCV1, L <= 16)
// ---------------------------------------------------------------------------

struct TropicalCost {
  U32    count = UINT32_MAX;
  double score = -std::numeric_limits<double>::infinity();

  static constexpr TropicalCost zero() noexcept { return {}; }
  static constexpr TropicalCost one()  noexcept { return {0, 0.0}; }

  TropicalCost otimes(double w) const noexcept {
    return count == UINT32_MAX ? zero() : TropicalCost{count + 1, score + w};
  }
};

struct Vocab {
  U8               method    = 0;
  U32              size      = 0;
  U32              max_len   = 1;
  std::vector<U8>  pool;
  std::vector<U32> off;
  std::vector<double> scores;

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
    if (m != 1 && m != 2) return false;
    const U32 n = load_le32(raw.data() + 5);
    if (n < 256 || n > 65536) return false;

    method  = m;
    size    = n;
    max_len = 1;
    pool.clear();
    off.assign(n + 1, 0);
    scores.resize(n);

    size_t pos = 9;
    for (U32 i = 0; i < n; ++i) {
      if (pos + 12 > raw.size()) return false;
      const U32 len = load_le32(raw.data() + pos);
      double sc = 0;
      std::memcpy(&sc, raw.data() + pos + 4, 8);
      pos += 12;
      if (pos + len > raw.size() || len == 0 || len > 16) return false;
      off[i] = U32(pool.size());
      pool.insert(pool.end(), raw.data() + pos, raw.data() + pos + len);
      scores[i] = sc;
      max_len = std::max(max_len, len);
      pos += len;
    }
    off[n] = U32(pool.size());
    if (pos != raw.size()) return false;

    U32 cap = 1024;
    while (cap < n * 4) cap <<= 1;
    table.assign(cap, Slot{});
    mask = cap - 1;
    prefix_pair.fill(0);
    suffix_pair.fill(0);
    prefix_max.fill(1);
    suffix_max.fill(1);
    for (U32 i = 256; i < n; ++i) {
      const auto w = word(i);
      const U32 wlen = U32(w.size());
      const U64 h = hash_word(w.data(), wlen);
      U32 idx = U32(h) & mask;
      while (table[idx].h != 0) idx = (idx + 1) & mask;
      table[idx] = {h, i};
      prefix_pair[U32(w[0]) * 4 + (w[1] >> 6)] |= U64(1) << (w[1] & 63);
      suffix_pair[U32(w[wlen - 2]) * 4 + (w[wlen - 1] >> 6)] |= U64(1) << (w[wlen - 1] & 63);
      prefix_max[w[0]]        = std::max<U8>(prefix_max[w[0]], U8(wlen));
      suffix_max[w[wlen - 1]] = std::max<U8>(suffix_max[w[wlen - 1]], U8(wlen));
    }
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
          if (cand.count < best.count ||
              (cand.count == best.count && cand.score >= best.score)) {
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
  for (const auto& s : canonical.spans) {
    if (s.kind == SPAN_HEADER || s.kind == SPAN_META || s.kind == SPAN_SUPPORT ||
        s.kind == SPAN_CLOSE || s.kind == SPAN_LITERAL) {
      for (U64 p = s.wire_lo; p < s.wire_hi; ++p) ids.push_back(canonical.wire[p]);
    } else if (s.kind == SPAN_VALUES) {
      const auto slice = std::span<const U8>(canonical.wire.data() + s.wire_lo, s.wire_hi - s.wire_lo);
      const auto tiled = vocab.tile(slice);
      ids.insert(ids.end(), tiled.begin(), tiled.end());
    }
  }
  return ids;
}

static inline Forest detokenize_ids(std::span<const U16> ids, const Vocab& vocab) {
  std::vector<U8> raw;
  std::vector<std::pair<U64, U64>> compounds;
  raw.reserve(ids.size() * 2);
  U64 bad_ids = 0;
  for (U16 id : ids) {
    const U64 lo = raw.size();
    if (id < vocab.size) {
      const auto w = vocab.word(id);
      raw.insert(raw.end(), w.begin(), w.end());
      if (id >= 256) compounds.emplace_back(lo, U64(raw.size()));
    } else {
      ++bad_ids;
      raw.push_back(U8(id & 0xFFu));
      raw.push_back(U8(id >> 8));
    }
  }
  Forest f = detokenize(raw);
  f.lifted_count += bad_ids;

  if (!compounds.empty()) {
    size_t si = 0;
    U64 bad_compounds = 0;
    for (auto [lo, hi] : compounds) {
      while (si < f.spans.size() &&
             (f.spans[si].kind != SPAN_VALUES || f.spans[si].wire_hi <= lo)) {
        ++si;
      }
      if (si >= f.spans.size() || lo < f.spans[si].wire_lo || hi > f.spans[si].wire_hi) {
        ++bad_compounds;
      }
    }
    if (bad_compounds) {
      f.lifted_count += bad_compounds;
      f.spans[0].flags &= U8(~FLAG_INTACT);
      for (auto& e : f.enclosures) e.intact = false;
    }
  }
  return f;
}

} // namespace cca
