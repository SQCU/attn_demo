// Register-native Closure Codec Algebra (CCA2).
//
// Interleaved, zero-lookahead, streaming closure-causal codec — zero coroutines,
// zero exceptions, zero const char* tags, zero heap pointer chasing:
//   1. 64-ary hierarchical bit-vector pyramid (void omission + popcnt/scan+)
//   2. Branchless zigzag + power-of-2 bit-width + progressive MSB bit-plane streams
//   3. Defunctionalized POD pushdown transducer with 1-level unenclosure (Q50)
//   4. Bricken release header inheritance (0x01 0x00 = 2B unchanged header, Q11)
//   5. Band-limited tropical (min, +) semiring vocabulary tiling (L <= 16)
//
// Wire grammar (zero upfront StageDesc table -> zero future leakage, Q41/Q46):
//   stream   = "CCA2"  release*  [0x00]
//   release  = 0x01  hdr_flags  [u32(kind) u16(meta_len) meta]  stage*  0x00
//   stage    = 0x02  StageDesc(16B)  [support_pyramid]  [packed_values]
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
// 1. Wire Constants & POD Descriptors
// ---------------------------------------------------------------------------

static constexpr U8  kMagic[4]    = {'C', 'C', 'A', '2'};
static constexpr U64 kMaxExtent   = U64(1) << 54; // <= 9 levels of 64-ary pyramid
static constexpr U32 kMaxLevels   = 9;
static constexpr U16 kRootParent  = 0xFFFFu;
static constexpr U32 kStageBytes  = 16;
static constexpr U8  kTagClose    = 0x00;
static constexpr U8  kTagRelease  = 0x01;
static constexpr U8  kTagStage    = 0x02;
static constexpr U8  kHdrInherit  = 0x00;
static constexpr U8  kHdrExplicit = 0x01;

enum Encoding : U8 {
  ENC_RAW_UNSIGNED = 0, // occupied values in [0, 2^b - 1]
  ENC_ZIGZAG_NZ    = 1, // nonzero signed values, surjectively mapped onto [0, 2^b - 1]
  ENC_BITPLANE_SIG = 2, // newly-significant sites at plane p=bit_width (1 sign bit each)
  ENC_BITPLANE_REF = 3, // refinement bits at plane p=bit_width (0 support pyramid; inherits parent sites)
};

struct StageDesc {
  U64 extent    = 0;
  U8  bit_width = 8; // {0,1,2,4,8,16,32,64} for RAW/ZIGZAG; plane p in [0..62] for BITPLANE_*
  U8  encoding  = ENC_RAW_UNSIGNED;
  U16 parent    = kRootParent;
  U32 stride    = 0;
};

struct HeaderDesc {
  U16 num_stages = 0; // populated dynamically as stages arrive (never read upfront!)
  U16 meta_bytes = 0;
  U32 kind_tag   = 0;
  U32 reserved   = 0;
};

constexpr U32 fourcc(char a, char b, char c, char d) noexcept {
  return U32(U8(a)) | (U32(U8(b)) << 8) | (U32(U8(c)) << 16) | (U32(U8(d)) << 24);
}

static inline bool valid_bit_width(U8 b) noexcept {
  return b == 0 || b == 1 || b == 2 || b == 4 || b == 8 || b == 16 || b == 32 || b == 64;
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
  // Number of valid lanes at this node covering [base, base + 64 * 2^shift).
  if (base >= extent) return 0;
  const U64 rem = extent - base;
  const U64 step = U64(1) << shift;
  const U64 lanes = (rem + step - 1) >> shift;
  return lanes >= 64 ? ~U64(0) : ((U64(1) << lanes) - 1);
}

// Branchless zigzag bijection for nonzero signed integers <-> [0, 2^64 - 1].
// +1 -> 0, -1 -> 1, +2 -> 2, -2 -> 3, ...
static inline U64 zigzag_nz_encode(I64 v) noexcept {
  const U64 z = (U64(v) << 1) ^ U64(v >> 63);
  return z - 1;
}

static inline I64 zigzag_nz_decode(U64 u) noexcept {
  const U64 z = u + 1;
  return I64((z >> 1) ^ (~(z & 1) + 1));
}

// Minimum power-of-2 bit width in {0, 1, 2, 4, 8, 16, 32, 64} covering max_code.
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

static inline U16 load_le16(const U8* p) noexcept {
  U16 v;
  std::memcpy(&v, p, 2);
  return v;
}
static inline U32 load_le32(const U8* p) noexcept {
  U32 v;
  std::memcpy(&v, p, 4);
  return v;
}
static inline U64 load_le64(const U8* p) noexcept {
  U64 v;
  std::memcpy(&v, p, 8);
  return v;
}
static inline void store_le16(U8* p, U16 v) noexcept { std::memcpy(p, &v, 2); }
static inline void store_le32(U8* p, U32 v) noexcept { std::memcpy(p, &v, 4); }
static inline void store_le64(U8* p, U64 v) noexcept { std::memcpy(p, &v, 8); }

// ---------------------------------------------------------------------------
// 2. SIMD Bit-Vector & Bit-Packing Kernels (Branchless Hot Loops)
// ---------------------------------------------------------------------------

// Compute sum of popcounts over n uint64_t words using SIMD when available.
static inline U64 popcnt_sum_words(const U8* p, U64 n_words) noexcept {
  U64 sum = 0;
  U64 i = 0;
#if defined(__aarch64__) && defined(__AARCH64EL__)
  // Process 64 bytes (8 x uint64_t) per iteration with NEON vcntq_u8.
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
  for (; i < n_words; ++i) {
    sum += U64(std::popcount(load_le64(p + i * 8)));
  }
  return sum;
}

// Build 1 uint64_t nonzero bitmask from up to 64 contiguous bytes (NEON movemask).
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

// Build 1 uint64_t nonzero bitmask from up to 64 contiguous int64_t words.
static inline U64 nonzero_mask_i64_64(const I64* p, U64 n) noexcept {
  U64 mask = 0;
  for (U64 k = 0; k < n; ++k) mask |= U64(p[k] != 0) << k;
  return mask;
}

// Build 1 uint64_t nonzero bitmask from up to 64 contiguous uint64_t words.
static inline U64 nonzero_mask_u64_64(const U64* p, U64 n) noexcept {
  U64 mask = 0;
  for (U64 k = 0; k < n; ++k) mask |= U64(p[k] != 0) << k;
  return mask;
}

// Branchless bit-pack of n values in [0, 2^b - 1] into out (exact ceil(n*b/8) bytes).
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
      std::memcpy(dst, codes, n * 8);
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
    default:
      return;
  }
}

// Branchless bit-unpack of n values (b in {0,1,2,4,8,16,32,64}) into dst[0..n).
static inline void unpack_values(const U8* src, U64 n, U8 b, U8 enc, I64* dst) noexcept {
  if (!n) return;
  if (b == 0) {
    const I64 v = (enc == ENC_ZIGZAG_NZ) ? 1 : 0;
    std::fill_n(dst, n, v);
    return;
  }
  auto finish = [&](U64 u) noexcept -> I64 {
    return enc == ENC_ZIGZAG_NZ ? zigzag_nz_decode(u) : I64(u);
  };
  switch (b) {
    case 8:
      if (enc == ENC_RAW_UNSIGNED) {
        for (U64 i = 0; i < n; ++i) dst[i] = I64(src[i]);
      } else {
        for (U64 i = 0; i < n; ++i) dst[i] = zigzag_nz_decode(src[i]);
      }
      return;
    case 16:
      for (U64 i = 0; i < n; ++i) dst[i] = finish(load_le16(src + i * 2));
      return;
    case 32:
      for (U64 i = 0; i < n; ++i) dst[i] = finish(load_le32(src + i * 4));
      return;
    case 64:
      for (U64 i = 0; i < n; ++i) dst[i] = finish(load_le64(src + i * 8));
      return;
    case 4:
      for (U64 i = 0; i < n; ++i) {
        const U64 u = (src[i >> 1] >> ((i & 1u) * 4u)) & 0xFu;
        dst[i] = finish(u);
      }
      return;
    case 2:
      for (U64 i = 0; i < n; ++i) {
        const U64 u = (src[i >> 2] >> ((i & 3u) * 2u)) & 3u;
        dst[i] = finish(u);
      }
      return;
    case 1:
      for (U64 i = 0; i < n; ++i) {
        const U64 u = (src[i >> 3] >> (i & 7u)) & 1u;
        dst[i] = finish(u);
      }
      return;
    default:
      return;
  }
}

// ---------------------------------------------------------------------------
// 3. Encoder (Zero-Branch Pyramid Reduction + Packed Value Emission)
// ---------------------------------------------------------------------------

struct StageInput {
  U64 extent    = 0;
  U8  bit_width = 0xFF; // 0xFF = auto-select minimal power-of-2 width
  U8  encoding  = ENC_ZIGZAG_NZ;
  U16 parent    = kRootParent;
  U32 stride    = 0;
  // Exactly one of raw_bytes (extent bytes, ENC_RAW_UNSIGNED) or dense_i64 (extent words)
  // or sparse (sites + values) is supplied.
  std::span<const U8>  raw_bytes;
  std::span<const I64> dense_i64;
  std::span<const U64> sparse_sites;
  std::span<const I64> sparse_values;
};

static inline void append_pyramid_and_values(
    const StageInput& st, StageDesc& desc, std::vector<U8>& out) {
  const U64 N = st.extent;
  const U32 H = pyramid_height(N);

  // Build leaf mask words M_0 (dense array of ceil(N/64) words for dense input,
  // or directly from sparse_sites for sparse input) + compacted value codes.
  std::vector<U64> codes;
  std::array<std::vector<U64>, kMaxLevels> levels;

  if (!st.raw_bytes.empty()) {
    const U64 leaf_words = (N + 63) >> 6;
    levels[0].resize(leaf_words);
    codes.reserve(N);
    for (U64 w = 0; w < leaf_words; ++w) {
      const U64 base = w << 6;
      const U64 len  = std::min<U64>(64, N - base);
      const U64 m    = nonzero_mask_u8_64(st.raw_bytes.data() + base, len);
      levels[0][w]   = m;
      U64 bits = m;
      while (bits) {
        const unsigned k = unsigned(std::countr_zero(bits));
        codes.push_back(st.raw_bytes[base + k]);
        bits &= bits - 1;
      }
    }
    desc.encoding  = ENC_RAW_UNSIGNED;
    desc.bit_width = (st.bit_width == 0xFF) ? U8(8) : st.bit_width;
  } else if (!st.dense_i64.empty()) {
    const U64 leaf_words = (N + 63) >> 6;
    levels[0].resize(leaf_words);
    U64 max_code = 0;
    for (U64 w = 0; w < leaf_words; ++w) {
      const U64 base = w << 6;
      const U64 len  = std::min<U64>(64, N - base);
      const U64 m    = nonzero_mask_i64_64(st.dense_i64.data() + base, len);
      levels[0][w]   = m;
      U64 bits = m;
      while (bits) {
        const unsigned k = unsigned(std::countr_zero(bits));
        const I64 v = st.dense_i64[base + k];
        const U64 c = (st.encoding == ENC_ZIGZAG_NZ) ? zigzag_nz_encode(v) : U64(v);
        max_code = std::max(max_code, c);
        codes.push_back(c);
        bits &= bits - 1;
      }
    }
    desc.encoding  = st.encoding;
    desc.bit_width = (st.bit_width == 0xFF) ? min_power2_width(max_code, !codes.empty()) : st.bit_width;
  } else {
    // Purely sparse input: allocate ONLY touched pyramid nodes (never O(N)!).
    // Build bottom-up by grouping sorted sites by (site >> 6).
    struct Node { U64 idx; U64 mask; };
    std::vector<Node> cur;
    U64 max_code = 0;
    codes.reserve(st.sparse_sites.size());
    for (size_t i = 0; i < st.sparse_sites.size(); ++i) {
      const U64 site = st.sparse_sites[i];
      const U64 widx = site >> 6;
      const U64 bit  = U64(1) << (site & 63);
      if (cur.empty() || cur.back().idx != widx) cur.push_back({widx, bit});
      else cur.back().mask |= bit;
      const I64 v = st.sparse_values[i];
      const U64 c = (st.encoding == ENC_ZIGZAG_NZ) ? zigzag_nz_encode(v) : U64(v);
      max_code = std::max(max_code, c);
      codes.push_back(c);
    }
    desc.encoding  = st.encoding;
    desc.bit_width = (st.bit_width == 0xFF) ? min_power2_width(max_code, !codes.empty()) : st.bit_width;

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
    // Emit top-down (root H-1 down to leaf 0).
    for (U32 l = H; l-- > 0;) {
      const size_t base = out.size();
      out.resize(base + compact[l].size() * 8);
      for (size_t j = 0; j < compact[l].size(); ++j)
        store_le64(out.data() + base + j * 8, compact[l][j]);
    }
    pack_codes(codes.data(), codes.size(), desc.bit_width, out);
    return;
  }

  // Dense bottom-up bitmask reduction: 64 child words -> 1 parent word, zero branches.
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

  // Stream-compact top-down: root always emits 1 word (0 if void); lower levels emit only nonzero words!
  for (U32 l = H; l-- > 0;) {
    if (l + 1 == H) {
      const size_t base = out.size();
      out.resize(base + 8);
      store_le64(out.data() + base, levels[l][0]);
      if (levels[l][0] == 0) break; // void stage: emit nothing below!
    } else {
      const auto& lv = levels[l];
      for (U64 m : lv) {
        if (m) {
          const size_t base = out.size();
          out.resize(base + 8);
          store_le64(out.data() + base, m);
        }
      }
    }
  }

  // Emit compacted value stream (fast direct copy for 8-bit raw bytes).
  if (!st.raw_bytes.empty() && desc.bit_width == 8) {
    const size_t base = out.size();
    out.resize(base + codes.size());
    for (size_t i = 0; i < codes.size(); ++i) out[base + i] = U8(codes[i]);
  } else {
    pack_codes(codes.data(), codes.size(), desc.bit_width, out);
  }
}

static inline void append_stage_wire(const StageInput& st, std::vector<U8>& wire) {
  StageDesc desc{};
  desc.extent    = st.extent;
  desc.parent    = st.parent;
  desc.stride    = st.stride;
  desc.encoding  = st.encoding;
  desc.bit_width = st.bit_width;

  std::vector<U8> body;
  if (st.encoding == ENC_BITPLANE_REF) {
    // Inherited support: 0 pyramid bytes! Pack 1 refinement bit per inherited site directly.
    std::vector<U64> bits(st.sparse_values.size());
    for (size_t i = 0; i < st.sparse_values.size(); ++i) bits[i] = U64(st.sparse_values[i] != 0);
    pack_codes(bits.data(), bits.size(), 1, body);
  } else if (st.encoding == ENC_BITPLANE_SIG) {
    // Significance shell at plane p = st.bit_width: pyramid of newly-significant sites + 1 sign bit each.
    StageInput sig_in = st;
    sig_in.encoding = ENC_RAW_UNSIGNED;
    sig_in.bit_width = 1;
    StageDesc tmp_desc = desc;
    append_pyramid_and_values(sig_in, tmp_desc, body);
    desc.encoding = ENC_BITPLANE_SIG;
    desc.bit_width = st.bit_width;
  } else {
    append_pyramid_and_values(st, desc, body);
  }

  const size_t base = wire.size();
  wire.resize(base + 1 + kStageBytes);
  wire[base] = kTagStage;
  U8* sd = wire.data() + base + 1;
  store_le64(sd, desc.extent);
  sd[8] = desc.bit_width;
  sd[9] = desc.encoding;
  store_le16(sd + 10, desc.parent);
  store_le32(sd + 12, desc.stride);
  wire.insert(wire.end(), body.begin(), body.end());
}

static inline void append_release_wire(
    std::vector<U8>& wire,
    U32 kind_tag,
    std::span<const U8> meta,
    std::span<const StageInput> stages,
    bool inherit_hdr = false) {
  wire.push_back(kTagRelease);
  if (inherit_hdr) {
    wire.push_back(kHdrInherit);
  } else {
    wire.push_back(kHdrExplicit);
    const size_t hpos = wire.size();
    wire.resize(hpos + 6 + meta.size());
    store_le32(wire.data() + hpos, kind_tag);
    store_le16(wire.data() + hpos + 4, U16(meta.size()));
    if (!meta.empty()) std::memcpy(wire.data() + hpos + 6, meta.data(), meta.size());
  }
  for (size_t s = 0; s < stages.size(); ++s) append_stage_wire(stages[s], wire);
  wire.push_back(kTagClose); // end of release
}

static inline std::vector<U8> encode_publication(
    U32 kind_tag,
    std::span<const U8> meta,
    std::span<const StageInput> stages) {
  std::vector<U8> wire(kMagic, kMagic + 4);
  append_release_wire(wire, kind_tag, meta, stages, false);
  return wire;
}

// Encode a multi-release streaming sequence with Bricken header inheritance (0x01 0x00 = 2 B
// whenever a release shares the previous release's kind_tag and metadata).
struct ReleaseInput {
  U32 kind_tag = 0;
  std::vector<U8> meta;
  std::vector<StageInput> stages;
};

static inline std::vector<U8> encode_stream(std::span<const ReleaseInput> releases, bool close_stream = true) {
  std::vector<U8> wire(kMagic, kMagic + 4);
  for (size_t i = 0; i < releases.size(); ++i) {
    const bool same = (i > 0 && releases[i].kind_tag == releases[i - 1].kind_tag &&
                       releases[i].meta == releases[i - 1].meta);
    append_release_wire(wire, releases[i].kind_tag, releases[i].meta, releases[i].stages, same);
  }
  if (close_stream) wire.push_back(kTagClose);
  return wire;
}

static inline void append_progressive_bitplane_stages(
    std::vector<U8>& wire,
    std::span<const I64> dense,
    U32 stride = 0,
    U8 min_plane = 0,
    U16 parent_base = kRootParent,
    U16* stage_count_io = nullptr) {
  const U64 N = dense.size();
  U64 max_mag = 0;
  for (I64 v : dense) {
    const U64 m = v < 0 ? (U64(-(v + 1)) + 1) : U64(v);
    if (m > max_mag) max_mag = m;
  }
  U16 stage_count = stage_count_io ? *stage_count_io : U16(0);
  U16 last_stage = parent_base;

  if (max_mag == 0 || N == 0) {
    StageInput empty{};
    empty.extent = std::max<U64>(1, N);
    empty.encoding = ENC_BITPLANE_SIG;
    empty.bit_width = min_plane;
    empty.parent = last_stage;
    empty.stride = stride;
    append_stage_wire(empty, wire);
    ++stage_count;
    if (stage_count_io) *stage_count_io = stage_count;
    return;
  }

  const int top_p = int(std::bit_width(max_mag)) - 1;
  std::vector<U64> sig_sites;
  std::vector<U64> sig_mags;
  const U16 initial_count = stage_count;

  for (int p = top_p; p >= int(min_plane); --p) {
    const U64 bit = U64(1) << p;
    // 1. Refinement bits for already-significant sites (0 support pyramid bytes — inherited!)
    if (!sig_sites.empty()) {
      std::vector<I64> ref_bits(sig_sites.size());
      for (size_t i = 0; i < sig_sites.size(); ++i) ref_bits[i] = (sig_mags[i] & bit) ? 1 : 0;
      StageInput rs{};
      rs.extent        = N;
      rs.bit_width     = U8(p);
      rs.encoding      = ENC_BITPLANE_REF;
      rs.parent        = last_stage;
      rs.stride        = stride;
      rs.sparse_values = ref_bits;
      append_stage_wire(rs, wire);
      last_stage = stage_count++;
    }
    // 2. Newly-significant sites crossing [2^p, 2^(p+1))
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
    if (!new_sites.empty() || stage_count == initial_count) {
      StageInput ss{};
      ss.extent        = N;
      ss.bit_width     = U8(p);
      ss.encoding      = ENC_BITPLANE_SIG;
      ss.parent        = last_stage;
      ss.stride        = stride;
      ss.sparse_sites  = new_sites;
      ss.sparse_values = new_signs;
      append_stage_wire(ss, wire);
      last_stage = stage_count++;
      for (U64 idx : new_sites) {
        const I64 v = dense[idx];
        sig_sites.push_back(idx);
        sig_mags.push_back(v < 0 ? (U64(-(v + 1)) + 1) : U64(v));
      }
    }
  }
  if (stage_count_io) *stage_count_io = stage_count;
}

// Encode dense int64 coefficients as a single in-wire MSB-first progressive bit-plane CCA2 stream.
// Truncating the raw wire bytes after any stage yields the exact coarse precision q_p = sign*(|v|>>p<<p);
// full wire reconstructs exact lossless int64 values!
static inline std::vector<U8> encode_progressive_bitplanes(
    U32 kind_tag,
    std::span<const U8> meta,
    std::span<const I64> dense,
    U32 stride = 0,
    U8 min_plane = 0) {
  std::vector<U8> wire(kMagic, kMagic + 4);
  wire.push_back(kTagRelease);
  wire.push_back(kHdrExplicit);
  const size_t hpos = wire.size();
  wire.resize(hpos + 6 + meta.size());
  store_le32(wire.data() + hpos, kind_tag);
  store_le16(wire.data() + hpos + 4, U16(meta.size()));
  if (!meta.empty()) std::memcpy(wire.data() + hpos + 6, meta.data(), meta.size());
  append_progressive_bitplane_stages(wire, dense, stride, min_plane);
  wire.push_back(kTagClose);
  return wire;
}

static inline std::vector<U8> encode_bytes(std::span<const U8> src, U32 kind_tag = fourcc('B','Y','T','E')) {
  if (src.empty()) {
    // Empty byte stream: 1 stage? No, encode 0-byte meta with 1-site empty stage or meta length 0.
    // Represent empty bytes as 1 stage of extent 1 with empty root mask, meta = le64(0).
    U8 len_meta[8]{};
    StageInput st{};
    st.extent = 1;
    st.bit_width = 8;
    st.encoding = ENC_RAW_UNSIGNED;
    return encode_publication(kind_tag, len_meta, {&st, 1});
  }
  U8 len_meta[8];
  store_le64(len_meta, src.size());
  StageInput st{};
  st.extent    = src.size();
  st.bit_width = 8;
  st.encoding  = ENC_RAW_UNSIGNED;
  st.raw_bytes = src;
  return encode_publication(kind_tag, len_meta, {&st, 1});
}

struct ByteSpan {
  U64 lo     = 0;
  U64 hi     = 0;
  U16 parent = kRootParent;
  U32 tag    = 0;
};

static inline std::vector<U8> encode_spans(
    std::span<const U8> src,
    std::span<const ByteSpan> spans,
    U32 kind_tag = fourcc('S','P','A','N')) {
  if (spans.empty()) return encode_bytes(src, kind_tag);
  U8 len_meta[8];
  store_le64(len_meta, src.size());
  std::vector<StageInput> stages(spans.size());
  for (size_t i = 0; i < spans.size(); ++i) {
    const U64 len = spans[i].hi - spans[i].lo;
    stages[i].extent    = len ? len : 1;
    stages[i].bit_width = 8;
    stages[i].encoding  = ENC_RAW_UNSIGNED;
    stages[i].parent    = spans[i].parent;
    stages[i].stride    = spans[i].tag;
    if (len) stages[i].raw_bytes = src.subspan(spans[i].lo, len);
  }
  return encode_publication(kind_tag, len_meta, stages);
}

static inline std::vector<U8> encode_close() {
  return {kTagClose};
}

// ---------------------------------------------------------------------------
// 4. Codomain: Flat Preorder Forest (Zero Pointers, Bijective Leaf Replay)
// ---------------------------------------------------------------------------

enum SpanKind : U8 {
  SPAN_LITERAL = 0, // unbound / lifted / absorbing exterior bytes
  SPAN_STREAM  = 1, // root container [0, wire.size())
  SPAN_RECORD  = 2, // publication container
  SPAN_HEADER  = 3, // bound header + stage descriptors
  SPAN_META    = 4, // bound opaque metadata
  SPAN_STAGE   = 5, // stage container
  SPAN_SUPPORT = 6, // bound bit-vector pyramid for stage `owner`
  SPAN_VALUES  = 7, // bound packed values for stage `owner`
  SPAN_CLOSE   = 8, // bound stream close marker
};

static constexpr U8 FLAG_COMPLETE = 1u << 0;
static constexpr U8 FLAG_INTACT   = 1u << 1;

struct Span {
  U32      parent    = 0;
  U32      owner     = 0; // record idx (RECORD/HEADER/META) or stage idx (STAGE/SUPPORT/VALUES)
  SpanKind kind      = SPAN_LITERAL;
  U8       flags     = 0;
  U8       bit_width = 0;
  U8       encoding  = 0;
  U64      wire_lo   = 0;
  U64      wire_hi   = 0;
  U64      data_lo   = 0; // index range into Forest::sites / Forest::values
  U64      data_hi   = 0;
};

struct RecordView {
  U32        span_idx   = 0;
  HeaderDesc header     = {};
  U64        meta_lo    = 0;
  U64        meta_hi    = 0;
  U32        stage_lo   = 0; // index range into Forest::stages
  U32        stage_hi   = 0;
  bool       complete   = false;
  bool       intact     = false;
};

struct Forest {
  std::vector<U8>         wire;
  std::vector<Span>       spans;
  std::vector<RecordView> records;
  std::vector<StageDesc>  stages;
  std::vector<U64>        sites;
  std::vector<I64>        values;
  U64                     lifted_count = 0;
  bool                    closed       = false;
  bool                    pending      = false;
  U8                      pending_kind = 0;

  bool is_strict_valid() const noexcept {
    return lifted_count == 0 && !pending && !records.empty() &&
           std::all_of(records.begin(), records.end(),
                       [](const RecordView& r) { return r.complete && r.intact; });
  }

  // Replay directly from leaf spans (always identical to `wire` for every t in V*).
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

  // Restore progressive bit-plane (or direct) dense reconstruction for a record,
  // even if the record was truncated mid-stream (consumes all completed stages!).
  bool restore_progressive_dense(U32 record_idx, std::vector<I64>& dense) const {
    if (record_idx >= records.size()) return false;
    const auto& rec = records[record_idx];
    if (rec.stage_hi <= rec.stage_lo) return false;
    const U64 N = stages[rec.stage_lo].extent;
    dense.assign(N, 0);
    std::vector<U64> sig_sites;
    for (const auto& s : spans) {
      if (s.kind != SPAN_VALUES || s.owner < rec.stage_lo || s.owner >= rec.stage_hi) continue;
      if (!(s.flags & FLAG_COMPLETE)) continue;
      const auto& sd = stages[s.owner];
      if (sd.encoding == ENC_BITPLANE_SIG) {
        const I64 mag = I64(U64(1) << sd.bit_width);
        for (U64 k = s.data_lo; k < s.data_hi; ++k) {
          const U64 idx = sites[k];
          if (idx < N) {
            dense[idx] = values[k] ? -mag : mag;
            sig_sites.push_back(idx);
          }
        }
      } else if (sd.encoding == ENC_BITPLANE_REF) {
        const I64 mag = I64(U64(1) << sd.bit_width);
        const U64 cnt = std::min<U64>(sig_sites.size(), s.data_hi - s.data_lo);
        for (U64 j = 0; j < cnt; ++j) {
          if (values[s.data_lo + j]) {
            const U64 idx = sig_sites[j];
            dense[idx] += (dense[idx] < 0) ? -mag : mag;
          }
        }
      } else {
        for (U64 k = s.data_lo; k < s.data_hi; ++k) {
          if (sites[k] < N) dense[sites[k]] = values[k];
        }
      }
    }
    return true;
  }

  // Restore raw bytes for a single BYTE/TEXT record (or project stage s into dense buffer).
  bool restore_stage_dense(U32 stage_global_idx, std::vector<I64>& dense) const {
    if (stage_global_idx >= stages.size()) return false;
    const U64 N = stages[stage_global_idx].extent;
    dense.assign(N, 0);
    for (const auto& s : spans) {
      if (s.kind == SPAN_VALUES && s.owner == stage_global_idx) {
        for (U64 k = s.data_lo; k < s.data_hi; ++k) dense[sites[k]] = values[k];
        return true;
      }
    }
    return true;
  }

  bool restore_bytes(U32 record_idx, std::vector<U8>& out) const {
    if (record_idx >= records.size()) return false;
    const auto& rec = records[record_idx];
    if (!rec.complete || !rec.intact || rec.meta_hi - rec.meta_lo != 8 ||
        rec.stage_hi <= rec.stage_lo)
      return false;
    const U64 len = load_le64(wire.data() + rec.meta_lo);
    out.assign(len, 0);
    if (!len) return true;
    // Fast single-stage or multi-stage contiguous span restore!
    if (rec.stage_hi - rec.stage_lo == 1) {
      const U32 st = rec.stage_lo;
      for (const auto& s : spans) {
        if (s.kind == SPAN_VALUES && s.owner == st) {
          for (U64 k = s.data_lo; k < s.data_hi; ++k) {
            if (sites[k] >= len) return false;
            out[sites[k]] = U8(values[k]);
          }
          return true;
        }
      }
      return true;
    }
    std::vector<U64> stage_off(rec.stage_hi - rec.stage_lo, 0);
    U64 cursor = 0;
    for (U32 g = rec.stage_lo; g < rec.stage_hi; ++g) {
      stage_off[g - rec.stage_lo] = cursor;
      cursor += stages[g].extent;
    }
    if (cursor != len) return false;
    for (const auto& s : spans) {
      if (s.kind == SPAN_VALUES && s.owner >= rec.stage_lo && s.owner < rec.stage_hi) {
        const U64 base = stage_off[s.owner - rec.stage_lo];
        for (U64 k = s.data_lo; k < s.data_hi; ++k) {
          const U64 pos = base + sites[k];
          if (pos >= len) return false;
          out[pos] = U8(values[k]);
        }
      }
    }
    return true;
  }
};

// ---------------------------------------------------------------------------
// 5. Defunctionalized POD Pushdown Transducer (CCA2, 1-Level Unenclosure Q50)
// ---------------------------------------------------------------------------

enum FrameKind : U8 {
  FR_ABSORB_LITERAL = 0, // post-close or non-magic pass-through
  FR_MAGIC          = 1, // matching 4-byte "CCA2"
  FR_STREAM         = 2, // dispatch 0x01 release / 0x00 close / literal lift
  FR_RELEASE_HDR    = 3, // reading hdr_flags (0x00 inherit | 0x01 explicit 6B)
  FR_META           = 4, // reading meta_bytes verbatim
  FR_RELEASE_BODY   = 5, // dispatch 0x02 stage / 0x00 end-release / 1-level literal lift
  FR_STAGE_HDR      = 6, // reading 16-byte StageDesc right before its own support & values
  FR_SUPPORT_LEVEL  = 7, // reading 64-ary pyramid level words
  FR_VALUES         = 8, // reading packed values (or 1-bit sign/refinement bits)
};

struct Frame {
  FrameKind kind      = FR_ABSORB_LITERAL;
  U8        level     = 0;
  U8        bit_width = 0; // or bit-plane p for ENC_BITPLANE_*
  U8        encoding  = 0;
  U32       span_idx  = 0;
  U32       owner     = 0;
  U64       rem       = 0;
  U64       aux       = 0;
  U64       start_pos = 0;
};

class Transducer {
  Forest   out_;
  Frame    stack_[8]{};
  U32      sp_ = 1;
  U64      wire_pos_ = 0;

  U8       acc_[16]{};
  U32      acc_len_ = 0;

  // Prior release header for Bricken inheritance (0x01 0x00 = 2B repeated header).
  bool     has_prior_hdr_  = false;
  U32      prior_kind_tag_ = 0;
  U64      prior_meta_lo_  = 0;
  U64      prior_meta_hi_  = 0;

  U32      cur_record_ = 0;
  U32      cur_stage_global_ = 0;
  U64      cur_stage_extent_ = 0;
  U32      cur_stage_height_ = 0;
  U64      cur_support_start_ = 0;
  U64      cur_values_start_  = 0;
  std::vector<U64> level_bases_;
  std::vector<U64> next_level_bases_;
  std::vector<U64> record_sig_sites_; // accumulated significant sites for active bit-plane chain
  U32      record_sig_stride_ = UINT32_MAX;
  U64      record_sig_extent_ = 0;
  std::vector<U8>  val_buf_;

  U32 push_span(U32 parent, U32 owner, SpanKind k, U8 flags, U64 lo, U64 hi,
                U8 bw = 0, U8 enc = 0, U64 dlo = 0, U64 dhi = 0) {
    const U32 idx = U32(out_.spans.size());
    out_.spans.push_back({parent, owner, k, flags, bw, enc, lo, hi, dlo, dhi});
    return idx;
  }

  void emit_literal(U32 parent_span, U64 lo, U64 hi) {
    if (hi <= lo) return;
    if (parent_span > 0 && cur_record_ < out_.records.size()) {
      out_.records[cur_record_].intact = false;
      out_.spans[out_.records[cur_record_].span_idx].flags &= U8(~FLAG_INTACT);
    }
    if (!out_.spans.empty()) {
      auto& back = out_.spans.back();
      if (back.kind == SPAN_LITERAL && back.parent == parent_span && back.wire_hi == lo) {
        back.wire_hi = hi;
        return;
      }
    }
    ++out_.lifted_count;
    push_span(parent_span, 0, SPAN_LITERAL, FLAG_COMPLETE, lo, hi);
  }

  // Q50 One-Level Unenclosure: dissolve ONLY stack_[sp_], lift [bad_lo, bad_hi)
  // under stack_[sp_ - 1], and let the parent frame keep parsing sibling closures!
  void unenclose_one_level(U64 bad_lo, U64 bad_hi) {
    const U32 parent_span = sp_ > 0 ? stack_[sp_ - 1].span_idx : 0;
    emit_literal(parent_span, bad_lo, bad_hi);
    acc_len_ = 0;
    if (sp_ > 0) --sp_;
  }

  bool consume_support_word(Frame& f, U64 w, U64 word_wire_hi) {
    const U32 shift = U32(f.level) * 6u;
    const U64 base  = level_bases_[f.aux];
    const U64 vmask = valid_tail_mask(cur_stage_extent_, base, shift);
    const bool is_root = (f.level + 1 == cur_stage_height_);

    if ((w & ~vmask) != 0 || (!is_root && w == 0)) {
      out_.spans[f.span_idx].wire_hi = word_wire_hi;
      out_.spans[f.span_idx].flags &= U8(~FLAG_INTACT);
      unenclose_one_level(cur_support_start_, word_wire_hi); // pops back to FR_RELEASE_BODY!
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
    Frame f = stack_[sp_];
    if (f.level > 0 && !next_level_bases_.empty()) {
      level_bases_.swap(next_level_bases_);
      next_level_bases_.clear();
      --stack_[sp_].level;
      stack_[sp_].rem = level_bases_.size();
      stack_[sp_].aux = 0;
      return;
    }

    push_span(f.span_idx, f.owner, SPAN_SUPPORT, FLAG_COMPLETE | FLAG_INTACT,
              cur_support_start_, wire_pos_);

    const U64 occupied = next_level_bases_.size();
    if (occupied == 0) {
      out_.spans[f.span_idx].wire_hi = wire_pos_;
      out_.spans[f.span_idx].flags |= FLAG_COMPLETE;
      --sp_; // pop back to FR_RELEASE_BODY
      return;
    }

    const U64 dlo = out_.sites.size();
    out_.sites.insert(out_.sites.end(), next_level_bases_.begin(), next_level_bases_.end());
    out_.values.resize(dlo + occupied);
    if (f.encoding == ENC_BITPLANE_SIG) {
      record_sig_sites_.insert(record_sig_sites_.end(), next_level_bases_.begin(), next_level_bases_.end());
    }

    const U8 eff_bw = (f.encoding == ENC_BITPLANE_SIG) ? U8(1) : f.bit_width;
    const U64 val_bytes = (occupied * eff_bw + 7) >> 3;
    if (val_bytes == 0) {
      unpack_values(nullptr, occupied, 0, f.encoding, out_.values.data() + dlo);
      push_span(f.span_idx, f.owner, SPAN_VALUES, FLAG_COMPLETE | FLAG_INTACT,
                wire_pos_, wire_pos_, f.bit_width, f.encoding, dlo, dlo + occupied);
      out_.spans[f.span_idx].wire_hi = wire_pos_;
      out_.spans[f.span_idx].flags |= FLAG_COMPLETE;
      --sp_;
      return;
    }

    cur_values_start_ = wire_pos_;
    val_buf_.clear();
    auto& vf = stack_[sp_];
    vf.kind      = FR_VALUES;
    vf.rem       = val_bytes;
    vf.aux       = dlo;
    vf.start_pos = wire_pos_;
  }

public:
  Transducer() {
    out_.spans.push_back({0, 0, SPAN_STREAM, FLAG_INTACT, 0, 0, 0, 0, 0, 0});
    stack_[0] = {FR_ABSORB_LITERAL, 0, 0, 0, 0, 0, 0, 0, 0};
    stack_[1] = {FR_MAGIC, 0, 0, 0, 0, 0, 4, 0, 0};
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
        case FR_ABSORB_LITERAL: {
          const U64 n = U64(end - in);
          emit_literal(0, wire_pos_, wire_pos_ + n);
          wire_pos_ += n;
          in = end;
          return;
        }

        case FR_MAGIC: {
          if (*in != kMagic[acc_len_]) {
            const U64 bad_lo = wire_pos_ - acc_len_;
            ++in; ++wire_pos_;
            unenclose_one_level(bad_lo, wire_pos_); // pops to FR_ABSORB_LITERAL
            break;
          }
          acc_[acc_len_++] = *in++;
          ++wire_pos_;
          if (acc_len_ == 4) {
            push_span(0, 0, SPAN_HEADER, FLAG_COMPLETE | FLAG_INTACT, wire_pos_ - 4, wire_pos_);
            acc_len_ = 0;
            f.kind = FR_STREAM;
          }
          break;
        }

        case FR_STREAM: {
          const U8 tag = *in++;
          const U64 tlo = wire_pos_;
          ++wire_pos_;
          if (tag == kTagClose) {
            push_span(0, 0, SPAN_CLOSE, FLAG_COMPLETE | FLAG_INTACT, tlo, wire_pos_);
            out_.closed = true;
            --sp_; // trailing bytes after explicit stream close become literal
          } else if (tag == kTagRelease) {
            const U32 rec_idx  = U32(out_.records.size());
            const U32 rec_span = push_span(0, rec_idx, SPAN_RECORD, FLAG_INTACT, tlo, tlo);
            RecordView rv{};
            rv.span_idx = rec_span;
            rv.stage_lo = U32(out_.stages.size());
            rv.stage_hi = rv.stage_lo;
            rv.intact   = true;
            out_.records.push_back(rv);
            cur_record_ = rec_idx;
            record_sig_sites_.clear();
            record_sig_stride_ = UINT32_MAX;
            record_sig_extent_ = 0;
            acc_len_ = 0;
            stack_[++sp_] = {FR_RELEASE_HDR, 0, 0, 0, rec_span, rec_idx, 1, 0, tlo};
          } else {
            // 1-level literal lift: bad byte at stream level does NOT destroy later releases!
            emit_literal(0, tlo, wire_pos_);
          }
          break;
        }

        case FR_RELEASE_HDR: {
          if (f.aux == 0) {
            // Reading 1-byte hdr_flags
            const U8 flg = *in++;
            ++wire_pos_;
            if (flg == kHdrInherit) {
              if (!has_prior_hdr_) {
                out_.spans[f.span_idx].wire_hi = wire_pos_;
                out_.spans[f.span_idx].flags &= U8(~FLAG_INTACT);
                unenclose_one_level(f.start_pos, wire_pos_);
                break;
              }
              auto& rec = out_.records[f.owner];
              rec.header.kind_tag   = prior_kind_tag_;
              rec.header.meta_bytes = U16(prior_meta_hi_ - prior_meta_lo_);
              rec.meta_lo           = prior_meta_lo_;
              rec.meta_hi           = prior_meta_hi_;
              push_span(f.span_idx, f.owner, SPAN_HEADER, FLAG_COMPLETE | FLAG_INTACT,
                        f.start_pos, wire_pos_);
              f.kind = FR_RELEASE_BODY;
              break;
            } else if (flg == kHdrExplicit) {
              f.aux = 1;
              f.rem = 6; // u32(kind_tag) + u16(meta_len)
              acc_len_ = 0;
              break;
            } else {
              out_.spans[f.span_idx].wire_hi = wire_pos_;
              out_.spans[f.span_idx].flags &= U8(~FLAG_INTACT);
              unenclose_one_level(f.start_pos, wire_pos_);
              break;
            }
          }
          const U32 take = U32(std::min<U64>(6 - acc_len_, U64(end - in)));
          std::memcpy(acc_ + acc_len_, in, take);
          acc_len_ += take; in += take; wire_pos_ += take;
          if (acc_len_ < 6) return;
          auto& rec = out_.records[f.owner];
          rec.header.kind_tag   = load_le32(acc_);
          rec.header.meta_bytes = load_le16(acc_ + 4);
          acc_len_ = 0;
          push_span(f.span_idx, f.owner, SPAN_HEADER, FLAG_COMPLETE | FLAG_INTACT,
                    f.start_pos, wire_pos_);
          if (rec.header.meta_bytes > 0) {
            rec.meta_lo = wire_pos_;
            rec.meta_hi = wire_pos_ + rec.header.meta_bytes;
            f.kind      = FR_META;
            f.rem       = rec.header.meta_bytes;
            f.start_pos = wire_pos_;
          } else {
            rec.meta_lo = rec.meta_hi = wire_pos_;
            has_prior_hdr_  = true;
            prior_kind_tag_ = rec.header.kind_tag;
            prior_meta_lo_  = rec.meta_lo;
            prior_meta_hi_  = rec.meta_hi;
            f.kind = FR_RELEASE_BODY;
          }
          break;
        }

        case FR_META: {
          const U64 take = std::min<U64>(f.rem, U64(end - in));
          in += take; wire_pos_ += take; f.rem -= take;
          if (f.rem == 0) {
            const auto& rec = out_.records[f.owner];
            push_span(rec.span_idx, f.owner, SPAN_META, FLAG_COMPLETE | FLAG_INTACT,
                      f.start_pos, wire_pos_);
            has_prior_hdr_  = true;
            prior_kind_tag_ = rec.header.kind_tag;
            prior_meta_lo_  = rec.meta_lo;
            prior_meta_hi_  = rec.meta_hi;
            f.kind = FR_RELEASE_BODY;
          }
          break;
        }

        case FR_RELEASE_BODY: {
          const U8 tag = *in++;
          const U64 tlo = wire_pos_;
          ++wire_pos_;
          if (tag == kTagClose) {
            auto& rec = out_.records[f.owner];
            push_span(rec.span_idx, f.owner, SPAN_CLOSE, FLAG_COMPLETE | FLAG_INTACT, tlo, wire_pos_);
            rec.complete = true;
            rec.stage_hi = U32(out_.stages.size());
            rec.header.num_stages = U16(rec.stage_hi - rec.stage_lo);
            out_.spans[rec.span_idx].wire_hi = wire_pos_;
            out_.spans[rec.span_idx].flags |= FLAG_COMPLETE;
            --sp_; // pop back to FR_STREAM!
          } else if (tag == kTagStage) {
            acc_len_ = 0;
            stack_[++sp_] = {FR_STAGE_HDR, 0, 0, 0, f.span_idx, f.owner, kStageBytes, 0, tlo};
          } else {
            // Q50 1-level literal lift inside release: preserves subsequent 0x02 stages & 0x00 end!
            emit_literal(f.span_idx, tlo, wire_pos_);
          }
          break;
        }

        case FR_STAGE_HDR: {
          const U8* p = nullptr;
          if (acc_len_ == 0 && U64(end - in) >= kStageBytes) {
            p = in; in += kStageBytes; wire_pos_ += kStageBytes;
          } else {
            const U32 take = U32(std::min<U64>(kStageBytes - acc_len_, U64(end - in)));
            std::memcpy(acc_ + acc_len_, in, take);
            acc_len_ += take; in += take; wire_pos_ += take;
            if (acc_len_ < kStageBytes) return;
            p = acc_; acc_len_ = 0;
          }

          StageDesc sd{};
          sd.extent    = load_le64(p);
          sd.bit_width = p[8];
          sd.encoding  = p[9];
          sd.parent    = load_le16(p + 10);
          sd.stride    = load_le32(p + 12);

          auto& rec = out_.records[f.owner];
          const U32 local_idx = U32(out_.stages.size()) - rec.stage_lo;
          const bool bw_ok = (sd.encoding <= ENC_ZIGZAG_NZ) ? valid_bit_width(sd.bit_width)
                                                            : (sd.bit_width <= 62);
          const bool ref_ok = (sd.encoding != ENC_BITPLANE_REF) ||
                              (sd.parent != kRootParent && !record_sig_sites_.empty() &&
                               sd.stride == record_sig_stride_ && sd.extent == record_sig_extent_);
          const bool ok = sd.extent >= 1 && sd.extent <= kMaxExtent &&
                          sd.encoding <= ENC_BITPLANE_REF && bw_ok && ref_ok &&
                          (sd.parent == kRootParent || sd.parent < local_idx);
          if (!ok) {
            // Q50 1-level unenclosure: lift ONLY this bad 17B stage header, stay in FR_RELEASE_BODY!
            unenclose_one_level(f.start_pos, wire_pos_);
            break;
          }

          if (sd.encoding == ENC_BITPLANE_SIG &&
              (sd.stride != record_sig_stride_ || sd.extent != record_sig_extent_)) {
            record_sig_sites_.clear();
            record_sig_stride_ = sd.stride;
            record_sig_extent_ = sd.extent;
          }

          const U32 gidx = U32(out_.stages.size());
          out_.stages.push_back(sd);
          rec.stage_hi = U32(out_.stages.size());
          rec.header.num_stages = U16(rec.stage_hi - rec.stage_lo);

          const U32 st_span = push_span(rec.span_idx, gidx, SPAN_STAGE, FLAG_INTACT,
                                        f.start_pos, wire_pos_, sd.bit_width, sd.encoding);
          push_span(st_span, gidx, SPAN_HEADER, FLAG_COMPLETE | FLAG_INTACT, f.start_pos, wire_pos_);

          cur_stage_global_ = gidx;
          cur_stage_extent_ = sd.extent;
          cur_stage_height_ = pyramid_height(sd.extent);

          if (sd.encoding == ENC_BITPLANE_REF) {
            // Inherited support (0 pyramid bytes!): jump straight to 1-bit refinement values.
            const U64 occ = record_sig_sites_.size();
            const U64 dlo = out_.sites.size();
            out_.sites.insert(out_.sites.end(), record_sig_sites_.begin(), record_sig_sites_.end());
            out_.values.resize(dlo + occ);
            cur_values_start_ = wire_pos_;
            val_buf_.clear();
            f.kind      = FR_VALUES;
            f.bit_width = sd.bit_width;
            f.encoding  = sd.encoding;
            f.span_idx  = st_span;
            f.owner     = gidx;
            f.rem       = (occ + 7) >> 3;
            f.aux       = dlo;
            f.start_pos = wire_pos_;
            break;
          }

          cur_support_start_ = wire_pos_;
          level_bases_.assign(1, 0);
          next_level_bases_.clear();
          f.kind      = FR_SUPPORT_LEVEL;
          f.level     = U8(cur_stage_height_ - 1);
          f.bit_width = sd.bit_width;
          f.encoding  = sd.encoding;
          f.span_idx  = st_span;
          f.owner     = gidx;
          f.rem       = 1;
          f.aux       = 0;
          f.start_pos = wire_pos_;
          break;
        }

        case FR_SUPPORT_LEVEL: {
          if (acc_len_ == 0 && U64(end - in) >= 8) {
            const U64 avail_words = U64(end - in) >> 3;
            const U64 batch = std::min<U64>(f.rem, avail_words);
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
          const U8 eff_bw = (f.encoding >= ENC_BITPLANE_SIG) ? U8(1) : f.bit_width;
          const U8 eff_enc = (f.encoding >= ENC_BITPLANE_SIG) ? U8(ENC_RAW_UNSIGNED) : f.encoding;

          auto finish_vals = [&](const U8* src, U64 nbytes) {
            const U32 tail_bits = U32((occ * eff_bw) & 7u);
            if (tail_bits && (src[nbytes - 1] >> tail_bits) != 0) {
              out_.sites.resize(dlo);
              out_.values.resize(dlo);
              out_.spans[f.span_idx].wire_hi = wire_pos_;
              out_.spans[f.span_idx].flags &= U8(~FLAG_INTACT);
              unenclose_one_level(cur_values_start_, wire_pos_); // pops to FR_RELEASE_BODY!
              return;
            }
            unpack_values(src, occ, eff_bw, eff_enc, out_.values.data() + dlo);
            push_span(f.span_idx, f.owner, SPAN_VALUES, FLAG_COMPLETE | FLAG_INTACT,
                      cur_values_start_, wire_pos_, f.bit_width, f.encoding, dlo, dlo + occ);
            out_.spans[f.span_idx].wire_hi = wire_pos_;
            out_.spans[f.span_idx].flags |= FLAG_COMPLETE;
            --sp_; // pop back to FR_RELEASE_BODY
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
    if (top.kind != FR_ABSORB_LITERAL &&
        !(top.kind == FR_STREAM && acc_len_ == 0)) {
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
        emit_literal(top.span_idx, committed, wire_pos_);
      }
      if (top.kind == FR_VALUES) {
        out_.sites.resize(top.aux);
        out_.values.resize(top.aux);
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
// 5b. Bricken Beam: Downward Ancestor Closure & Zero-Tree Semantic Pruning
// ---------------------------------------------------------------------------
//
// Operates directly on a decoded CCA1 Forest without access to the source or
// parser. Given a DAG of causal stages with parent pointers, computes
//   C = down(keep_mask)   via a single reverse O(S) OR scan
// and emits a valid CCA1 publication where:
//   - Kept stages/sites retain exact values.
//   - Pruned subtrees either vanish completely (drop_pruned=true, 0 wire bytes
//     including 0 descendant metadata) or undergo consistent bit-plane deadzone
//     truncation T_r(v) = sign(v) * ((|v| >> r) << r) for r in [0..64], where
//     r >= 64 yields total zero-tree omission (0 pyramid subtrees, 0 values).
// Satisfies exact Blackwell nesting: T_{r0}(T_{r1}(v)) == T_{r0}(v) for r0 >= r1,
// and beam(detokenize(beam(F, C1)), C0|C1) == beam(F, C0) bit-for-bit.

static inline std::vector<U8> close_ancestors(
    std::span<const StageDesc> stages,
    std::span<const U8> keep_mask) {
  std::vector<U8> closed(stages.size(), 0);
  const size_t n = std::min(stages.size(), keep_mask.size());
  for (size_t i = 0; i < n; ++i) closed[i] = keep_mask[i] ? 1 : 0;
  for (size_t s = stages.size(); s-- > 0;) {
    const U16 p = stages[s].parent;
    if (closed[s] && p != kRootParent && p < s) closed[p] = 1;
  }
  return closed;
}

static inline I64 truncate_deadzone(I64 v, U8 shift_r) noexcept {
  if (shift_r == 0 || v == 0) return v;
  if (shift_r >= 63) return 0;
  const U64 mag = v < 0 ? U64(-(v + 1)) + 1 : U64(v);
  const U64 q = (mag >> shift_r) << shift_r;
  if (q == 0) return 0;
  return v < 0 ? -I64(q) : I64(q);
}

// Helper: index SPAN_VALUES span indices for each stage of a record in O(|spans|).
static inline std::vector<U32> record_value_spans(const Forest& f, const RecordView& rec) {
  const U32 S = rec.stage_hi - rec.stage_lo;
  std::vector<U32> vspan(S, UINT32_MAX);
  for (U32 i = 0; i < f.spans.size(); ++i) {
    const auto& sp = f.spans[i];
    if (sp.kind == SPAN_VALUES && sp.owner >= rec.stage_lo && sp.owner < rec.stage_hi) {
      vspan[sp.owner - rec.stage_lo] = i;
    }
  }
  return vspan;
}

// Stage-level Bricken beam over a CCA1 record's causal stage DAG.
//   keep_mask: 1 for requested tips + mandatory base; automatically ancestor-closed.
//   drop_pruned: true => omit pruned stages completely (0 bytes, remaps parents,
//                updates 8-byte byte-span length metadata); false => retain void
//                (or ext_shift_r-truncated) stages for fixed coordinate alignment.
static inline std::vector<U8> beam_stages(
    const Forest& f,
    U32 record_idx,
    std::span<const U8> keep_mask,
    bool drop_pruned = true,
    U8 ext_shift_r = 64) {
  if (record_idx >= f.records.size()) return {};
  const auto& rec = f.records[record_idx];
  if (!rec.complete || !rec.intact || rec.stage_hi <= rec.stage_lo) return {};

  const U32 S = rec.stage_hi - rec.stage_lo;
  const auto st_span = std::span<const StageDesc>(f.stages.data() + rec.stage_lo, S);
  const auto closed  = close_ancestors(st_span, keep_mask);
  const auto vspan   = record_value_spans(f, rec);

  std::vector<U16> remap(S, kRootParent);
  std::vector<std::vector<U64>> kept_sites;
  std::vector<std::vector<I64>> kept_vals;
  std::vector<StageInput> out_stages;
  kept_sites.reserve(S);
  kept_vals.reserve(S);
  out_stages.reserve(S);

  U64 total_extent = 0;
  for (U32 s = 0; s < S; ++s) {
    const bool kept = closed[s] != 0;
    if (!kept && drop_pruned && ext_shift_r >= 64) continue;

    const U16 new_idx = U16(out_stages.size());
    remap[s] = new_idx;

    StageInput in{};
    in.extent    = st_span[s].extent;
    in.encoding  = st_span[s].encoding;
    in.bit_width = (st_span[s].encoding == ENC_ZIGZAG_NZ) ? U8(0xFF) : st_span[s].bit_width;
    in.parent    = (st_span[s].parent == kRootParent) ? kRootParent : remap[st_span[s].parent];
    in.stride    = st_span[s].stride;
    total_extent += in.extent;

    kept_sites.emplace_back();
    kept_vals.emplace_back();
    auto& ks = kept_sites.back();
    auto& kv = kept_vals.back();

    if (vspan[s] != UINT32_MAX && (kept || ext_shift_r < 64)) {
      const auto& sp = f.spans[vspan[s]];
      const U64 n = sp.data_hi - sp.data_lo;
      ks.reserve(n);
      kv.reserve(n);
      for (U64 k = sp.data_lo; k < sp.data_hi; ++k) {
        const I64 v = kept ? f.values[k] : truncate_deadzone(f.values[k], ext_shift_r);
        if (v != 0) {
          ks.push_back(f.sites[k]);
          kv.push_back(v);
        }
      }
      if (in.encoding == ENC_RAW_UNSIGNED && ks.empty()) in.bit_width = 0;
    } else if (in.encoding == ENC_RAW_UNSIGNED) {
      in.bit_width = 0;
    }
    in.sparse_sites  = ks;
    in.sparse_values = kv;
    out_stages.push_back(in);
  }

  // Re-bind span pointers after vector growth (no reallocations beyond this point).
  for (size_t i = 0; i < out_stages.size(); ++i) {
    out_stages[i].sparse_sites  = kept_sites[i];
    out_stages[i].sparse_values = kept_vals[i];
  }

  std::vector<U8> meta(f.wire.begin() + rec.meta_lo, f.wire.begin() + rec.meta_hi);
  if (drop_pruned && meta.size() == 8 &&
      (rec.header.kind_tag == fourcc('S','P','A','N') ||
       rec.header.kind_tag == fourcc('B','Y','T','E'))) {
    store_le64(meta.data(), total_extent);
  }
  if (out_stages.empty()) {
    // Empty beam: emit a canonical 1-stage void publication with 0-length meta.
    StageInput empty_st{};
    empty_st.extent    = 1;
    empty_st.bit_width = 0;
    empty_st.encoding  = ENC_RAW_UNSIGNED;
    return encode_publication(rec.header.kind_tag, meta, {&empty_st, 1});
  }
  return encode_publication(rec.header.kind_tag, meta, out_stages);
}

// Coordinate-level Bricken beam (fixed-grid fields: Haar wavelets, chirplets, etc.):
//   stage_modes[s]: 2 = keep full stage verbatim; 1 = keep sorted sites in keep_sites[s]
//                   verbatim and apply truncate_deadzone(v, ext_shift_r) to exterior sites;
//                   0 = apply truncate_deadzone(v, ext_shift_r) to all sites in stage s.
// Preserves fixed stage/grid geometry so synthesis can invert directly without the source.
static inline std::vector<U8> beam_sites(
    const Forest& f,
    U32 record_idx,
    std::span<const U8> stage_modes,
    const std::vector<std::vector<U64>>& keep_sites,
    U8 ext_shift_r = 64) {
  if (record_idx >= f.records.size()) return {};
  const auto& rec = f.records[record_idx];
  if (!rec.complete || !rec.intact || rec.stage_hi <= rec.stage_lo) return {};

  const U32 S = rec.stage_hi - rec.stage_lo;
  const auto st_span = std::span<const StageDesc>(f.stages.data() + rec.stage_lo, S);
  const auto vspan   = record_value_spans(f, rec);

  std::vector<std::vector<U64>> out_sites(S);
  std::vector<std::vector<I64>> out_vals(S);
  std::vector<StageInput> out_stages(S);

  for (U32 s = 0; s < S; ++s) {
    const U8 mode = (s < stage_modes.size()) ? stage_modes[s] : U8(0);
    auto& ks = out_sites[s];
    auto& kv = out_vals[s];
    if (vspan[s] != UINT32_MAX) {
      const auto& sp = f.spans[vspan[s]];
      const U64 n = sp.data_hi - sp.data_lo;
      if (mode == 2) {
        ks.assign(f.sites.begin() + sp.data_lo, f.sites.begin() + sp.data_hi);
        kv.assign(f.values.begin() + sp.data_lo, f.values.begin() + sp.data_hi);
      } else if (mode == 1 && s < keep_sites.size()) {
        // Two-pointer merge against sorted keep_sites[s] in O(nnz + |keep_sites|).
        const auto& req = keep_sites[s];
        size_t r = 0;
        ks.reserve(std::min<U64>(n, req.size() + (ext_shift_r < 63 ? n : 0)));
        kv.reserve(ks.capacity());
        for (U64 k = sp.data_lo; k < sp.data_hi; ++k) {
          const U64 site = f.sites[k];
          while (r < req.size() && req[r] < site) ++r;
          const bool inside = (r < req.size() && req[r] == site);
          const I64 v = inside ? f.values[k] : truncate_deadzone(f.values[k], ext_shift_r);
          if (v != 0) {
            ks.push_back(site);
            kv.push_back(v);
          }
        }
      } else if (ext_shift_r < 63) {
        ks.reserve(n);
        kv.reserve(n);
        for (U64 k = sp.data_lo; k < sp.data_hi; ++k) {
          const I64 v = truncate_deadzone(f.values[k], ext_shift_r);
          if (v != 0) {
            ks.push_back(f.sites[k]);
            kv.push_back(v);
          }
        }
      }
    }
    StageInput& in = out_stages[s];
    in.extent        = st_span[s].extent;
    in.encoding      = st_span[s].encoding;
    in.bit_width     = (in.encoding == ENC_ZIGZAG_NZ)
                           ? U8(0xFF)
                           : (in.encoding == ENC_RAW_UNSIGNED && ks.empty() ? U8(0) : st_span[s].bit_width);
    in.parent        = st_span[s].parent;
    in.stride        = st_span[s].stride;
    in.sparse_sites  = ks;
    in.sparse_values = kv;
  }

  const auto meta = std::span<const U8>(f.wire.data() + rec.meta_lo, rec.meta_hi - rec.meta_lo);
  return encode_publication(rec.header.kind_tag, meta, out_stages);
}

// ---------------------------------------------------------------------------
// 6. Band-Limited Tropical (min, +) Semiring Dictionary (CCV1, L <= 16)
// ---------------------------------------------------------------------------
//
// Semiring:
//   Carrier C = (count: U32, score: double)  [or (count, 0) for longest-last]
//   oplus   = min (lexicographic: fewer tokens first, then higher score / longer piece)
//   otimes  = +   (additive token count and log-likelihood score)
//   zero    = (+inf, -inf)
//   one     = (0, 0.0)
//
// Flat open-addressed hash table over packed length + word bytes (L <= 16):
// zero Trie pointer chasing, compiles with -fno-exceptions.

struct TropicalCost {
  U32    count = UINT32_MAX;
  double score = -std::numeric_limits<double>::infinity();

  static constexpr TropicalCost zero() noexcept { return {}; }
  static constexpr TropicalCost one()  noexcept { return {0, 0.0}; }

  // Semiring otimes (+): extend a tiling by one token of score w.
  TropicalCost otimes(double w) const noexcept {
    return count == UINT32_MAX ? zero() : TropicalCost{count + 1, score + w};
  }
};

struct Vocab {
  U8               method    = 0; // 0 = literal, 1 = pathpiece (longest-last), 2 = mingram (scored)
  U32              size      = 0;
  U32              max_len   = 1;
  std::vector<U8>  pool;          // flat concatenated word bytes
  std::vector<U32> off;           // word i is pool[off[i] .. off[i+1])
  std::vector<double> scores;

  // Flat open-addressed hash table mapping word bytes (len 2..16) -> token ID,
  // plus L1-resident 8 KiB prefix/suffix 2-byte pair bit-vectors to skip empty probes in 1 op.
  struct Slot { U64 h = 0; U32 id = UINT32_MAX; };
  std::vector<Slot> table;
  U32               mask = 0;
  std::array<U64, 256 * 4> prefix_pair{}; // bit (a, b) set iff some word starts with (a, b)
  std::array<U64, 256 * 4> suffix_pair{}; // bit (a, b) set iff some word ends with (a, b)
  std::array<U8,  256>     prefix_max{};  // max length of word starting with byte a
  std::array<U8,  256>     suffix_max{};  // max length of word ending with byte b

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

  // Load a CCV1 dictionary file from raw bytes (returns false on malformed file, zero throws).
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

    // Build 2x-load flat hash table + 8 KiB pair bit-vectors for multi-byte words (i >= 256).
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

  // Band-limited tropical (min, +) tiling of any byte span into uint16_t IDs.
  //   method == 2 (MinGram): backward DP, oplus = min(count), then max(score), then longest leading.
  //   method == 1 (PathPiece-L): forward DP, oplus = min(count), then longest last.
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
      // PathPiece-L: forward tropical (min, +) with longest-last tie break.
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

    // MinGram (method == 2): backward tropical (min, +) with max(score) then longest leading.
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

  // Total expansion over ALL uint16_t* sequences: in-range IDs expand via flat pool;
  // out-of-range IDs emit their raw 2 little-endian bytes so detokenization is total over U16*.
  std::vector<U8> expand_total(std::span<const U16> ids, U64* out_of_range = nullptr) const {
    std::vector<U8> raw;
    raw.reserve(ids.size() * 2);
    for (U16 id : ids) {
      if (id < size) {
        const auto w = word(id);
        raw.insert(raw.end(), w.begin(), w.end());
      } else {
        if (out_of_range) ++(*out_of_range);
        raw.push_back(U8(id & 0xFFu));
        raw.push_back(U8(id >> 8));
      }
    }
    return raw;
  }
};

// Apply tropical tiling ONLY to SPAN_VALUES segments; controls stay literal octets.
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
  // Expand all IDs totally while recording byte spans of compound IDs (id >= 256).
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

  // Verify every compound ID lies strictly within a single SPAN_VALUES segment
  // (no compound-in-control and no cross-section compound). O(|compounds| + |spans|).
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
      for (auto& r : f.records) r.intact = false;
    }
  }
  return f;
}

} // namespace cca
