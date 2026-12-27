// ccctok — causal closure collapsing tokenizer. CCA3 is its byte grammar.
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
static constexpr U32 kNoParent        = UINT32_MAX;   // root-level enclosure (derived, never on wire)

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

// Concatenation of ordered sparse subtrees is associative. Only the
// coincident boundary word at each height can need a bitwise union.
template<class Column>
struct SupportRun {
  std::array<Column,kMaxLevels> level;
  std::array<U64,kMaxLevels> first{},back;
  U32 height;
  explicit SupportRun(U64 extent):height(pyramid_height(extent)) {back.fill(UINT64_MAX);}
  void add_word(U64 word,U64 bits) {
    if (!bits) return;
    for (U32 i=0;i<height;++i) {
      auto& col=level[i];
      if (back[i]==word) {
        col.back()|=bits;
        break;
      }
      if (!col.size()) first[i]=word;
      col.push_back(bits);
      back[i]=word;
      bits=U64(1)<<(word&63);
      word>>=6;
    }
  }
  void add(U64 site) {add_word(site>>6,U64(1)<<(site&63));}
  void bits_at(U64 site,U64 bits) {
    const unsigned shift=unsigned(site&63);
    add_word(site>>6,bits<<shift);
    if (shift) add_word((site>>6)+1,bits>>(64-shift));
  }
  static void write_runs(std::span<const SupportRun> runs,std::vector<U8>& out,U32 root_bytes) {
    const U32 height=runs.empty()?1:runs[0].height;
    if (height==1 || (runs.size()==1 && !runs[0].level[height-1].size())) {
      U64 mask=0;
      for (auto& r:runs) if(r.level[0].size()) mask|=r.level[0].data()[0];
      for (U32 b=0;b<root_bytes;++b) out.push_back(U8(mask>>(b*8)));
      return;
    }
    for (U32 i=height;i-->0;) {
      U64 prev=UINT64_MAX;
      for (auto& r:runs) {
        const auto& src=r.level[i];
        if (!src.size()) continue;
        const auto n=src.size();
        const bool join=prev==r.first[i];
        if(join) {
          U8* p=out.data()+out.size()-8;
          store_le64(p,load_le64(p)|src.data()[0]);
        }
        prev=r.back[i];
        const auto* bytes=reinterpret_cast<const U8*>(src.data());
        out.insert(out.end(),bytes+8*join,bytes+8*n);
      }
    }
  }
  void write(std::vector<U8>& out,U32 root_bytes) const {write_runs({this,1},out,root_bytes);}
};
using SparsePyramid=SupportRun<std::vector<U64>>;
struct WordSlice {
  U64* begin=nullptr;
  size_t used=0;
  void push_back(U64 v) {begin[used++]=v;}
  U64& back() {return begin[used-1];}
  size_t size() const {return used;}
  const U64* data() const {return begin;}
};
struct SparseOctets {
  std::span<const SupportRun<WordSlice>> support;
  std::span<const U8> values;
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
  const SparseOctets* sparse_octets = nullptr;
};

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

static inline ScopeBindings append_enclosure(
    const EnclosureSpec& enc,
    const ScopeBindings& inherited,
    std::vector<U8>& wire, bool open_for_children = false) {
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
       !enc.sparse_sites.empty() || enc.sparse_octets || enc.emit_values)) {
    actually_has_support = true;
    const U32 H = pyramid_height(eff_ext);
    if (enc.sparse_octets) {
      actually_has_values = enc.emit_values && !enc.sparse_octets->values.empty();
      eff_bw=8;
      eff_signed=false;
      eff_obs_zero=false;
    } else if (!enc.raw_bytes.empty()) {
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
      SparsePyramid support(eff_ext);
      for (auto site:enc.sparse_sites) support.add(site);
      support.write(sup_body,rbytes);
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
  const bool is_leaf = enc.children.empty() && !open_for_children;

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
  if (mark & BIT_SUPPORT) {
    if (enc.sparse_octets) {
      const auto& support = enc.sparse_octets->support;
      SupportRun<WordSlice>::write_runs(support,wire,pyramid_height(eff_ext)==1 ? root_support_bytes(eff_ext,mark) : 8);
    } else wire.insert(wire.end(), sup_body.begin(), sup_body.end());
  }
  if (mark & BIT_VALUES) {
    if (enc.sparse_octets) {
      const auto& data=enc.sparse_octets->values;
      wire.insert(wire.end(),data.begin(),data.end());
    } else if (!enc.raw_bytes.empty() && eff_bw == 8 && !eff_signed) {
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
    if (open_for_children) return child_scope;
    for (const auto& ch : enc.children) append_enclosure(ch, child_scope, wire);
    wire.push_back(kClose);
  }
  return inherited;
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
  U32 parent = kNoParent;
  U32 tag    = 0;
};

static inline std::vector<U8> encode_spans(
    std::span<const U8> src,
    std::span<const ByteSpan> spans,
    U32 kind_tag = fourcc('S','P','A','N'), bool retain_tags = false) {
  if (spans.empty()) return encode_bytes(src, kind_tag);
  // Resolve the physical nesting of an interleaved source once. Parents
  // in a declared preorder are retained exactly. For a mux DAG the source
  // retains the other edges, as before. No stack or packet budget cuts.
  std::vector<U32> parents(spans.size()), open;
  std::vector<U8> active(spans.size());
  for (size_t i=0;i<spans.size();++i) {
    U32 target=spans[i].parent;
    while (target!=kNoParent && (target>=i || !active[target]))
      target=target<i ? spans[target].parent : kNoParent;
    while (!open.empty() && open.back()!=target) {
      active[open.back()]=0;
      open.pop_back();
    }
    parents[i]=target;
    active[i]=1;
    open.push_back(U32(i));
  }
  // Write directly from the declarations. A parent and its descendants
  // share a scope even when the source is larger than a transfer buffer.
  std::vector<U8> wire(kMagic,kMagic+4);
  U8 role[4];
  store_le32(role,kind_tag);
  EnclosureSpec root{};
  root.has_extent=true;
  root.extent=src.size();
  root.bit_width=8;
  root.emit_support=root.emit_values=false;
  root.meta=role;
  std::vector<ScopeBindings> frames{append_enclosure(root,{},wire,true)};
  open.clear();
  for (size_t i=0;i<spans.size();++i) {
    const auto& part=spans[i];
    const U32 parent=parents[i];
    while (!open.empty() && open.back()!=parent) {
      wire.push_back(kClose);
      open.pop_back();
      frames.pop_back();
    }
    const U32 inherited=parent==kNoParent ? kind_tag : spans[parent].tag;
    EnclosureSpec e{};
    if (retain_tags && part.tag!=inherited) {
      store_le32(role,part.tag);
      e.meta=role;
    }
    e.has_extent=true;
    e.extent=part.hi-part.lo;
    e.bit_width=0xFE;
    e.emit_support=e.emit_values=e.extent>0;
    e.raw_bytes=src.subspan(part.lo,e.extent);
    const bool inner=i+1<parents.size() && parents[i+1]==i;
    auto scope=append_enclosure(e,frames.back(),wire,inner);
    if (inner) {open.push_back(U32(i)); frames.push_back(scope);}
  }
  wire.insert(wire.end(),frames.size(),kClose);
  return wire;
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
  std::vector<ScopeBindings> stack_{ScopeBindings{}};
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
    if (stream_closed_) return false;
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
    if (++depth_==stack_.size()) stack_.push_back(next);
    else stack_[depth_]=next;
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
  bool operator==(const Span&) const = default;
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
  bool operator==(const Enclosure&) const = default;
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
  bool operator==(const Forest&) const = default;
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

  // A projected forest (Transducer(false)) retains the wire, with no
  // 64-bit site/value pair per byte. Consume one support word at a time.
  // The level offsets are counts of *present* parent bits. There is no
  // allocation proportional to the declared universe or to its population.
  template<class Emit>
  bool support_words(const Span& s, Emit emit) const {
    if (s.kind!=SPAN_SUPPORT || s.owner>=enclosures.size() || s.wire_hi>wire.size()) return false;
    const auto& e=enclosures[s.owner];
    const U32 h=pyramid_height(e.extent);
    if (h==1) {
      const U32 n=root_support_bytes(e.extent,e.mark);
      if (s.wire_hi-s.wire_lo!=n) return false;
      U64 mask=n ? 0 : 1;
      for (U32 i=0;i<n;++i) mask|=U64(wire[s.wire_lo+i])<<(i*8);
      return !(mask&~valid_tail_mask(e.extent,0,0)) && emit(U64(0),mask);
    }
    std::array<U64,kMaxLevels> p{};
    U64 cursor=s.wire_lo,n=1;
    for (U32 d=h;d-->0;) {
      if (cursor>s.wire_hi || n>(s.wire_hi-cursor)/8) return false;
      p[d]=cursor;
      cursor+=8*n;
      if (d) n=popcnt_sum_words(wire.data()+p[d],n);
    }
    if (cursor!=s.wire_hi) return false;
    auto walk=[&](auto&& self,U32 d,U64 base)->bool {
      const U64 mask=load_le64(wire.data()+p[d]);
      p[d]+=8;
      if (!d) return emit(base,mask);
      for (U64 w=mask;w;w&=w-1)
        if (!self(self,d-1,base+(U64(std::countr_zero(w))<<(6*d)))) return false;
      return true;
    };
    return walk(walk,h-1,0);
  }

  // Exact inverse for the ordinary byte-leaf grammar produced by
  // encode_bytes / encode_spans. For a complete document the caller supplies
  // its original byte extent. Inherited-site and signed numeric sections
  // have their own inverse and cannot be mistaken for byte leaves here.
  bool restore_byte_tree_into(std::span<U8> out) const {
    const U64 extent=out.size();
    if (!is_strict_valid() || enclosures[0].extent!=extent) return false;
    U64 off=0;
    for (const auto& s:spans) if (s.kind==SPAN_SUPPORT) {
      const auto& e=enclosures[s.owner];
      if (e.extent>extent-off || (e.mark&BIT_ACCUM) || spec_is_signed(e.val_spec) ||
          spec_prior_xor(e.val_spec) || spec_bit_width(e.val_spec)!=8) return false;
      U64 v=s.wire_hi,cursor=0;
      if (!support_words(s,[&](U64 base,U64 mask) {
        const U64 count=std::popcount(mask);
        if (count>wire.size()-v || (count && !(e.mark&BIT_VALUES))) return false;
        if (base<cursor || base>=e.extent) return false;
        // A caller-owned buffer may be nonzero. Write inherited holes
        // only where needed, including gaps between positive words.
        const U64 end=std::min<U64>(base+64,e.extent);
        const U64 zero_end=mask==UINT64_MAX ? base : end;
        if (zero_end>cursor) std::memset(out.data()+off+cursor,0,zero_end-cursor);
        cursor=end;
        if (mask==UINT64_MAX) {
          std::memcpy(out.data()+off+base,wire.data()+v,64);
          v+=64;
        } else for (U64 w=mask;w;w&=w-1)
          out[off+base+std::countr_zero(w)]=wire[v++];
        return true;
      }) || v-s.wire_hi!=s.data_hi-s.data_lo) return false;
      if (cursor<e.extent) std::memset(out.data()+off+cursor,0,e.extent-cursor);
      off+=e.extent;
    }
    return off==extent;
  }

  bool restore_byte_tree(std::vector<U8>& out,U64 extent) const {
    if (enclosures.empty() || enclosures[0].extent!=extent) return false;
    out.resize(extent);
    return restore_byte_tree_into(out);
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
  std::vector<Frame> stack_{Frame{},Frame{}};
  U32      sp_ = 1;
  U64      wire_pos_ = 0;
  U32      last_leaf_ = 0;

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
  // clodtok consumes the same traversal as detokenization, with only
  // wire intervals requested. Final support words then need popcounts
  // instead of an address, value and active-site copy per occupied site.
  bool bind_;
  U64 scope_count_ = 0, leaf_count_ = 0;

  U32 push_span(U32 parent, U32 owner, SpanKind k, U8 flags, U64 lo, U64 hi,
                U8 spec = 0, U8 mark = 0, U64 dlo = 0, U64 dhi = 0) {
    const U32 idx = U32(out_.spans.size());
    out_.spans.push_back({parent, owner, k, flags, spec, mark, lo, hi, dlo, dhi});
    if (hi > lo && k != SPAN_ENCLOSURE) last_leaf_ = idx;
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
    scope_count_ = bad.saved_scope_sites;
    if (bind_) scope_sites_.resize(scope_count_);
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
    scope_count_ = keep;
    if (bind_) scope_sites_.resize(keep);
    --sp_;
  }

  void enter_payload_after_meta() {
    Frame& f = stack_[sp_];
    if (f.mark & BIT_SUPPORT) {
      cur_height_ = pyramid_height(f.extent);
      cur_sup_lo_ = wire_pos_;
      leaf_count_ = 0;
      level_bases_.assign(1, 0);
      next_level_bases_.clear();
      if (root_support_bytes(f.extent, f.mark) == 0) {
        // Compact <64-site fast path: extent == 1 && (mark & BIT_VALUES) -> 0 support bytes, site {0}.
        if (bind_) next_level_bases_.push_back(0);
        leaf_count_ = 1;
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
      if (bind_) {
        out_.sites.insert(out_.sites.end(), scope_sites_.begin() + f.sites_lo,
                          scope_sites_.begin() + f.sites_hi);
        out_.values.resize(dlo + occ);
      }
      e.data_lo = dlo;
      e.data_hi = dlo + occ;
    }
    const U8 bw = spec_bit_width(f.val_spec);
    const U64 val_bytes = (occ * bw + 7) >> 3;
    if (val_bytes == 0) {
      if (bind_ && occ) unpack_values(nullptr, occ, f.val_spec, out_.values.data() + dlo);
      push_span(f.span_idx, f.enc_idx, SPAN_VALUES, FLAG_COMPLETE | FLAG_INTACT,
                wire_pos_, wire_pos_, f.val_spec, f.mark, dlo, dlo + occ);
      if (f.mark & BIT_LEAF) finish_enclosure_complete();
      else f.kind = FR_BODY;
      return;
    }
    cur_val_lo_ = wire_pos_;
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

    if (!bind_ && !shift) {
      leaf_count_ += std::popcount(w);
      ++f.aux;
      --f.rem;
      return true;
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

    const U64 occ = bind_ ? next_level_bases_.size() : leaf_count_;
    auto& e = out_.enclosures[f.enc_idx];
    if (occ > 0) {
      const U64 dlo = out_.sites.size();
      if (bind_) {
        out_.sites.insert(out_.sites.end(), next_level_bases_.begin(), next_level_bases_.end());
        out_.values.resize(dlo + occ, 0);
        scope_sites_.insert(scope_sites_.end(), next_level_bases_.begin(), next_level_bases_.end());
      }
      e.data_lo = dlo;
      e.data_hi = dlo + occ;
      push_span(f.span_idx, f.enc_idx, SPAN_SUPPORT, FLAG_COMPLETE | FLAG_INTACT,
                cur_sup_lo_, wire_pos_, f.val_spec, f.mark, dlo, dlo + occ);

      f.sites_lo = scope_count_;
      scope_count_ += occ;
      f.sites_hi = scope_count_;
      if ((f.mark & BIT_ACCUM) && sp_ > 1) {
        Frame& pf = stack_[sp_ - 1];
        if (pf.sites_hi == pf.sites_lo) pf.sites_lo = f.sites_lo;
        pf.sites_hi = scope_count_;
      }
    } else {
      // Explicit void shadows all inherited sites for children of this frame.
      f.sites_lo = f.sites_hi = scope_count_;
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
  explicit Transducer(bool bind = true) : bind_(bind) {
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
  const Forest& forest() const noexcept { return out_; }
  const Span& last_leaf() const noexcept { return out_.spans[last_leaf_]; }
  void mark_enclosure_noncanonical(U32 enc_idx) noexcept {
    if (enc_idx < out_.enclosures.size()) mark_ancestors_not_intact(enc_idx);
    out_.spans[0].flags &= U8(~FLAG_INTACT);
  }

  // Stop on the same positive-width span the byte reader commits. Empty
  // consequences (e.g. a forced support) consume no dictionary input.
  size_t consume(std::span<const U8> chunk, bool stop_on_leaf) {
    if (chunk.empty()) return 0;
    out_.wire.insert(out_.wire.end(), chunk.begin(), chunk.end());
    return consume_loaded(chunk,stop_on_leaf);
  }

  // A producer handing off a complete buffer can give it directly to
  // the same parser. All interior spans keep offsets into this owner.
  static Forest take_wire(std::vector<U8>&& bytes,bool bind) {
    Transducer reader(bind);
    reader.out_.wire=std::move(bytes);
    if (!reader.out_.wire.empty()) reader.consume_loaded(reader.out_.wire,false);
    return std::move(reader).finish();
  }

private:
  size_t consume_loaded(std::span<const U8> chunk, bool stop_on_leaf) {
    const U32 initial_leaf = last_leaf_;
    const U8* in  = chunk.data();
    const U8* end = in + chunk.size();

    while (in < end) {
      if (stop_on_leaf && initial_leaf != last_leaf_) break;
      Frame& f = stack_[sp_];
      switch (f.kind) {
        case FR_ABSORB: {
          const U64 n = U64(end - in);
          emit_literal(0, kNoParent, wire_pos_, wire_pos_ + n);
          wire_pos_ += n;
          in = end;
          break;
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
          if ((b & 0x80u) != 0) {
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
          child.saved_scope_sites = scope_count_;
          child.scope_hash = splitmix64(f.scope_hash ^ (U64(b) << 8) ^ U64(sp_ + 1));
          child.has_ext    = f.has_ext;
          child.has_spec   = f.has_spec;
          if (++sp_==stack_.size()) stack_.push_back(child);
          else stack_[sp_]=child;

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
          const int rc = feed_varint_byte(b, kMaxExtent);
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
            if (bind_ || f.level) {
              const auto needed = next_level_bases_.size() + popcnt_sum_words(in, batch);
              if (needed > next_level_bases_.capacity())
                next_level_bases_.reserve(std::max<size_t>(needed, 2*next_level_bases_.capacity()));
            }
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
          const U64 occ  = out_.enclosures[f.enc_idx].data_hi - dlo;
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
            if (bind_) unpack_values(src, occ, f.val_spec, out_.values.data() + dlo);
            push_span(f.span_idx, f.enc_idx, SPAN_VALUES, FLAG_COMPLETE | FLAG_INTACT,
                      cur_val_lo_, wire_pos_, f.val_spec, f.mark, dlo, dlo + occ);
            if (f.mark & BIT_LEAF) finish_enclosure_complete();
            else f.kind = FR_BODY;
          };

          in += take;
          wire_pos_ += take;
          f.rem -= take;
          if (f.rem > 0) return chunk.size();
          finish_vals(out_.wire.data()+cur_val_lo_, wire_pos_-cur_val_lo_);
          break;
        }
      }
    next_outer:;
    }
    if (in < end) out_.wire.resize(wire_pos_);
    return size_t(in - chunk.data());
  }

public:
  void feed(std::span<const U8> chunk) { consume(chunk, false); }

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


} // namespace cca
