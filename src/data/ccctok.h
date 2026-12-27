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

#include "tile_tree.h"
#include "tile_binding.h"
#include "tile_pyramid.h"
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

static inline U64 splitmix64(U64 x) noexcept {return tiles::scramble(x);}

constexpr U32 fourcc(char a, char b, char c, char d) noexcept {
  return U32(U8(a)) | (U32(U8(b)) << 8) | (U32(U8(c)) << 16) | (U32(U8(d)) << 24);
}

inline U8* number(U8* out,U64 x) {
  do {*out++=U8(x&127)|U8((x>=128)<<7);x>>=7;}while(x);
  return out;
}
static inline void append_varint(U64 v,std::vector<U8>& out) {
  U8 buf[10];
  out.insert(out.end(),buf,number(buf,v));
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

static inline U64 magnitude(I64 v) noexcept {
  return v<0?U64(0)-U64(v):U64(v);
}

static inline U64 nonzero_mask_i64_64(const I64* p, U64 n) noexcept {
  U64 mask = 0;
  for (U64 k = 0; k < n; ++k) mask |= U64(p[k] != 0) << k;
  return mask;
}

// Whole-byte ownership for external fields. A single lane reconstructs
// an index, even if the field is packed into a fraction of an octet.
static inline void unpack_values(const U8* src,U64 n,U8 spec,I64* dst) {
  if(!n) return;
  using namespace tiles;
  const U8 width=spec_bit_width(spec);
  const bool sign=spec_is_signed(spec),nz=sign && !spec_observed_zero(spec);
  const Size bytes=ceil_div(n*width,8),grain=hardware().l1/32;
  auto& team=Team::local();
  Team::Scratch frame(team);
  auto& w=team.resume();
  Vectors v{};
  v.args.shape[3]=U64(sign?Zigzag:0)|(nz?OmitZero:0)|(U64(width)<<8);
  v.threads=align(n,32);
  v.row_threads=grain;
  v.repeats=sign && width!=0;
  v.args.shape[0]=n;
  v.input(w,0,src,bytes);
  v.set(w,2,dst,n,TILE_I64,false);
  v.map(w,{Kernel::Unpack,n,bytes+8*n,4*n},
        {ceil_div(n,grain),0,0,1,grain*8},[=](Worker&,Size j) {
    const U64 stop=std::min<U64>(n,(j+1)*grain);
    for(U64 i=j*grain;i<stop;++i) {
      const U64 bit=i*width;
      const auto* p=width?src+bit/8:src;
      U64 value=0;
      switch(width) {
        case 64:value=load_le64(p);break;
        case 32:value=load_le32(p);break;
        case 16:value=load_le16(p);break;
        case 8:value=*p;break;
        case 0:break;
        default:value=(*p>>(bit&7))&((1u<<width)-1);
      }
      dst[i]=I64(sign?signed_unzigzag(value+nz):value);
    }
  },[](Worker&){});
  team.finish();
}

// ---------------------------------------------------------------------------
// 3. Encoder: Pure Nested Void-Algebra Enclosures (Bricken Pervasion)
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

// Header formation and the reader share these transitions. A dictionary
// boundary can occur inside a header, so its pre-action state belongs
// to the first octet consumed by that word.
struct ScopeKey {
  U64 hash=0;
  U32 depth=1;
  U8 spec=0;
  ScopeKey child(U8 mark) const {
    return {splitmix64(hash^(U64(mark)<<8)^U64(depth+1)),depth+1,spec};
  }
  void specify(U8 b) {hash=splitmix64(hash^(U64(b)<<16)^0x53504543ULL);spec=b;}
  void metadata(std::span<const U8> bytes) {
    if(bytes.empty()) return;
    U64 h=0x4d4554415f534350ULL;
    for(auto b:bytes) h=splitmix64(h^b);
    hash=splitmix64(hash^h);
  }
  U16 before(FrameKind phase) const noexcept {
    const U64 h=splitmix64(hash^(U64(phase)<<40)^(U64(spec)<<32)^U64(depth));
    return U16(h^(h>>16)^(h>>32)^(h>>48));
  }
};
struct ScopeBindings {
  U64 extent   = 0;
  U8  val_spec = 0xFF; // sentinel: unset at stream root
  bool has_ext = false;
  ScopeKey key{};
  U32 tag=0;
};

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

// Optional, sparse state boundaries of a supplied wire. A word query
// needs only the label at its first consumed byte. There is no trace
// entry for each value, bit or ID.
struct ScopeTrace {
  struct Point {U64 offset;U16 scope;U16 pad[3]{};};
  std::vector<Point> changes;
  void record(U64 pos,U16 value) {
    // Several rewrites may consume no bytes. Only the final scope
    // at that address has an extent in the output.
    if(!changes.empty() && changes.back().offset==pos) changes.pop_back();
    if(changes.empty() || changes.back().scope!=value) changes.push_back({pos,value});
  }
  void expand(std::span<U16> out) const {
    if(out.empty()) return;
    using namespace tiles;
    auto& team=Team::local();
    Team::Scratch keep(team);
    auto& w=team.resume();
    const Size grain=hardware().l1/(4*sizeof(U16));
    constexpr Size segment=Size(1)<<30;
    for(Size base=0;base<out.size();base+=segment) {
      auto part=out.subspan(base,std::min(segment,out.size()-base));
      Vectors v{};
      v.set(w,0,changes.data(),changes.size(),TILE_I64,true);
      v.set(w,1,part.data(),part.size(),TILE_I16,false);
      v.args.shape[0]=changes.size();v.args.shape[1]=base;
      v.args.shape[2]=part.size();
      v.row_threads=grain;v.threads=align(part.size(),32);
      v.map(w,{Kernel::ScopeRuns,part.size(),part.size_bytes()+sizeof(Point)*changes.size(),
                part.size()*std::bit_width(changes.size())},
            {ceil_div(part.size(),grain),0,0,1,grain*2},
            [this,part,base,grain](Worker&,Size j) {
              const auto end=base+std::min(part.size(),(j+1)*grain);
              auto i=base+j*grain;
              auto next=std::upper_bound(changes.begin(),changes.end(),i,
                  [](U64 at,const Point& x){return at<x.offset;});
              while(i<end) {
                auto stop=next==changes.end()?end:std::min<U64>(end,next->offset);
                std::fill_n(part.data()+(i-base),stop-i,(next-1)->scope);
                if(stop==end) break;
                i=stop;++next;
              }
            },[](Worker&){});
    }
    team.finish();
  }
  U16 at(U64 offset) const {
    auto next=std::upper_bound(changes.begin(),changes.end(),offset,
      [](U64 i,const Point& x){return i<x.offset;});
    return (next-1)->scope;
  }
};
inline bool text_payload(U8 spec,U32 tag) {
  return spec_bit_width(spec)==8 && !spec_is_signed(spec) && !spec_prior_xor(spec) &&
         (tag==fourcc('T','E','X','T') || tag==fourcc('C','H','A','T'));
}

// Optional direct account of the roles written at a transport boundary.
// An observer consuming our own output never has to discover the roles
// or the scope changes again by reconstructing a reader.
struct Written {
  struct Role {SpanKind kind;U64 wire_lo,wire_hi;bool text;};
  std::vector<Role> spans;
  ScopeTrace trace;
  void put(SpanKind kind,size_t lo,size_t hi,U16 before,bool text=false) {
    if(lo==hi) return;
    spans.push_back({kind,lo,hi,text});
    trace.record(lo,before);
  }
  void begin() {
    spans.clear();trace.changes.clear();
    put(SPAN_HEADER,0,4,ScopeKey{}.before(FR_MAGIC));
  }
  void close(size_t pos,ScopeKey key) {
    put(SPAN_CLOSE,pos,pos+1,key.before(FR_BODY));
  }
};

struct Header {
  U8 data[22];
  U8 size=0;
  ScopeBindings bindings;
  U8 mark() const {return *data;}
  std::span<const U8> bytes() const {return {data,size};}

  // extent/spec are the effective bindings. 'declare' selects which of
  // them the current observation establishes. Inherit every equal fact.
  Header(ScopeBindings parent,U64 extent,U8 spec,U8 declare,U64 meta,U8 roles,
         ScopeKey* state=nullptr,U16* before=nullptr):bindings(parent) {
    const bool ext=(declare&BIT_EXTENT) && (!parent.has_ext || extent!=parent.extent);
    const bool type=(declare&BIT_SPEC) && spec!=parent.val_spec;
    U8 m=roles|(ext?BIT_EXTENT:0)|(type?BIT_SPEC:0)|(meta?BIT_META:0);
    if(!m) m=BIT_EXTENT;
    data[size++]=m;
    if(state) {
      before[0]=state->before(FR_BODY);
      *state=state->child(m);
    }
    auto varint=[&](U64 x,FrameKind k) {
      const auto start=size;
      size=U8(number(data+start,x)-data);
      if(state) std::fill(before+start,before+size,state->before(k));
    };
    if(m&BIT_EXTENT) {
      varint(extent,FR_EXTENT);
      bindings.extent=extent;bindings.has_ext=true;
    }
    if(m&BIT_SPEC) {
      if(state) {
        before[size]=state->before(FR_SPEC);
        state->specify(spec);
      }
      data[size++]=spec;
      bindings.val_spec=spec;
    }
    if(m&BIT_META) varint(meta,FR_META_LEN);
  }
  ScopeBindings write(std::vector<U8>& wire,std::span<const U8> meta={}) const {
    wire.insert(wire.end(),data,data+size);
    if(!meta.empty()) wire.insert(wire.end(),meta.begin(),meta.end());
    return bindings;
  }
};
inline U8 disclosure_bits(bool support,bool values,bool leaf,bool accumulate=false) {
  return U8((support?BIT_SUPPORT:0)|(values?BIT_VALUES:0)|(leaf?BIT_LEAF:0)|
            (accumulate && support?BIT_ACCUM:0));
}

// Ordered sparse placement. The same boundary-word product is used
// for opaque octets, explicitly placed integers and coefficient ranks.
// The sink chooses how to retain literal interiors and concatenate them.
template<class Stream>
struct RankedMasks {
  struct Column {
    U64 low,high,begin,end;
    Stream* inside;
    template<class Sink> void append(Sink s,Stream b) {
      if(!b.size) return;
      if(!inside) inside=s.storage.template make<Stream>();
      s.append(*inside,b);
    }
    template<class Sink> void merge(Sink s,Column b) {
      const bool left=low==high,right=b.low==b.high;
      if(high==b.low) {
        const U64 joint=end|b.begin;
        if(left) begin=joint;
        if(right) b.end=joint;
        if(!left && !right) append(s,s.word(joint));
      } else {
        if(!left) append(s,s.word(end));
        if(!right) append(s,s.word(b.begin));
      }
      if(b.inside) append(s,*b.inside);
      high=b.high;end=b.end;
    }
  };
  Column* level;
  U32 height;
  template<class Sink> void merge(Sink s,RankedMasks rhs) {
    if(!rhs.height) return;
    if(!height) {*this=rhs;return;}
    for(U32 h=0;h<height;++h) level[h].merge(s,rhs.level[h]);
  }
  template<class Sink> Stream expose(Sink s,U64 extent,bool occupied) const {
    const auto width=root_support_bytes(extent,occupied?BIT_VALUES:0);
    if(!width) return {};
    if(!height) return s.word(0,width);
    Stream result{};
    for(U32 i=height;i-->0;) {
      const auto& c=level[i];
      s.append(result,s.word(c.begin,i+1==height?width:8));
      if(c.inside) s.append(result,*c.inside);
      if(c.low!=c.high) s.append(result,s.word(c.end));
    }
    return result;
  }
};
struct Placement {
  tiles::MaskColumn* level=nullptr;
  U32 height=0;
  template<class Sink> RankedMasks<typename Sink::Part> release(Sink s,tiles::Readers* owner=nullptr) const {
    if(!height || !level->length) return {};
    using Column=typename RankedMasks<typename Sink::Part>::Column;
    auto* columns=s.storage.template array<Column>(height);
    for(U32 i=0;i<height;++i) {
      const auto& v=level[i];
      auto* data=s.storage.backing()->data()+v.destination;
      auto* words=reinterpret_cast<U64*>(data);
      auto& c=columns[i];
      c={v.first,v.last,words[0],words[v.length-1],nullptr};
      if(v.length>2) {
        const auto n=8*(v.length-2);
        if constexpr(std::endian::native!=std::endian::little)
          for(size_t j=1;j+1<v.length;++j) words[j]=__builtin_bswap64(words[j]);
        c.append(s,tiles::ByteRun::published(s.storage,{{data+8,n},owner}));
      }
    }
    return {columns,height};
  }
};
struct MaskSink {
  tiles::Arena& storage;
  tiles::Bytes little(U64 word,size_t n) const {
    auto* data=storage.array<U8>(n);
    for(size_t i=0;i<n;++i) data[i]=U8(word>>(8*i));
    return {data,n};
  }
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

// Contiguous sink for the same ordered support product used by field
// disclosures. Segments point into the worker table, including edges.
struct Plain:MaskSink {
  using Part=tiles::ByteRun;
  void append(Part& a,Part b) const {a.join(storage,b);}
  Part literal(tiles::Bytes b) const {return Part::published(storage,{b});}
  Part word(U64 bits,size_t width=8) const {return literal(little(bits,width));}
};

struct SectionWriter {
  using Worker=tiles::Worker;
  using Support=RankedMasks<Plain::Part>;
  using Word=tiles::Presence;
  struct Summary {
    Support support;
    size_t count,first;
    U64 peak;
    bool has_zero;
  };
  const EnclosureSpec& e;
  ScopeBindings inherited;
  std::vector<U8>& wire;
  Written* record;
  bool leaf;
  ScopeBindings child;
  U64 extent;
  bool explicit_bw,inherit_spec,sign,observed,difference,support,octets,placed;
  enum { Sign=tiles::SignBit, Whole=tiles::AllBits };
  U8 plane=Whole,width=0;
  size_t length=0,grain=0,n=0,words=0;
  Word* rows=nullptr;
  U8* destination=nullptr;
  struct Node {Node *left,*right;size_t start,count;Summary data;};

  // Rank and the value representation are separate. An explicit site
  // with value zero is distinct from an unmentioned coordinate.
  SectionWriter(const EnclosureSpec& input,ScopeBindings parent,std::vector<U8>& out,bool last,Written* log):
      e(input),inherited(parent),wire(out),record(log),leaf(last) {
    extent=e.has_extent?e.extent:parent.extent;
    explicit_bw=e.bit_width!=0xff && e.bit_width!=0xfe;
    inherit_spec=e.bit_width==0xfe && parent.val_spec!=0xff;
    sign=inherit_spec?spec_is_signed(parent.val_spec):e.is_signed;
    observed=inherit_spec?spec_observed_zero(parent.val_spec):e.observed_zero;
    difference=!e.prior_bytes.empty() || (inherit_spec?spec_prior_xor(parent.val_spec):e.prior_xor);
    support=e.emit_support && extent && (!e.raw_bytes.empty() || !e.dense_i64.empty() ||
                                        !e.sparse_sites.empty() || e.emit_values);
    octets=support && !e.raw_bytes.empty();
    placed=support && !octets && e.dense_i64.empty();
    if(octets) {
      length=std::min<U64>(extent,std::max(e.raw_bytes.size(),e.prior_bytes.size()));
      if(!explicit_bw) sign=false;
    } else if(support && !placed) length=std::min<U64>(extent,e.dense_i64.size());
    else if(placed || (!e.emit_support && e.emit_values)) {
      length=placed?e.sparse_sites.size():e.sparse_values.size();
    }
  }
  auto numbers() const {return placed || !support?e.sparse_values:e.dense_i64;}
  auto residual(size_t j,size_t count,U8 (&scratch)[64]) const ->tiles::Bytes {
    if(!difference) return e.raw_bytes.subspan(j,count);
    for(size_t k=0;k<count;++k) {
      auto i=j+k;
      scratch[k]=(i<e.raw_bytes.size()?e.raw_bytes[i]:0)^(i<e.prior_bytes.size()?e.prior_bytes[i]:0);
    }
    return {scratch,count};
  }
  U64 code(size_t i) const {
    if(octets) return (i<e.raw_bytes.size()?e.raw_bytes[i]:0)^(i<e.prior_bytes.size()?e.prior_bytes[i]:0);
    auto x=numbers();
    I64 v=i<x.size()?x[i]:0;
    if(plane==Sign) return v<0;
    if(plane!=Whole) return (magnitude(v)>>plane)&1;
    return sign?(observed?zigzag_std_encode(v):zigzag_nz_encode(v)):U64(v);
  }
  tiles::Vectors operands(Worker& w,bool packing) const {
    tiles::Vectors v{};
    auto x=numbers();
    const size_t fields=std::min(length,octets?e.raw_bytes.size():x.size());
    const size_t prior=octets?std::min(length,e.prior_bytes.size()):0;
    v.row_threads=grain*32;
    v.args.shape[0]=length;v.args.shape[1]=fields;v.args.shape[2]=prior;
    v.args.shape[3]=(octets?tiles::ByteField:0)|
        (sign && !octets?tiles::Zigzag:0)|(sign && !observed?tiles::OmitZero:0)|
        (U64(width)<<8)|(U64(plane)<<16);
    if(octets) v.input(w,0,e.raw_bytes.data(),fields);
    else v.set(w,0,x.data(),fields,tiles::TILE_I64,true);
    v.input(w,1,e.prior_bytes.data(),prior);
    v.set(w,2,rows,words,tiles::TILE_I64,packing);
    return v;
  }
  void inspect(size_t j) {
    const auto stop=std::min(words,(j+1)*grain);
    for(size_t k=j*grain;k<stop;++k) {
      const auto at=k*64,count=std::min<size_t>(64,length-at);
      auto& row=rows[k];
      row.mask=row.index=0;
      if(octets) {
        U8 bytes[64];
        row.mask=tiles::ballot(residual(at,count,bytes));
      } else {
        auto x=numbers();
        for(size_t s=0;s<count && at+s<x.size();++s) {
          auto v=x[at+s];
          row.mask|=U64(v!=0)<<s;
          row.index=std::max(row.index,sign?zigzag_std_encode(v):U64(v));
        }
      }
    }
  }
  tiles::MaskColumn* columns=nullptr;
  U32 height=0;
  template<class Ready>
  void project(Worker& w,Ready ready) {
    if(!support || !length) {ready(w);return;}
    height=pyramid_height(extent);
    columns=w.output.array<tiles::MaskColumn>(n*height);
    tiles::MaskProjection op{columns};
    for(size_t j=0;j<n;++j) {
      const auto lo=j*grain,hi=std::min(words,lo+grain);
      if(placed) {
        const size_t first=lo*64,count=std::min(length-first,(hi-lo)*64);
        const auto range=e.sparse_sites[first+count-1]-e.sparse_sites[first]+1;
        op.append(w.output,extent,height,count,tiles::ClaimSource::Ordinals,first*8,count,0,0,range);
      } else {
        op.append(w.output,extent,height,hi-lo,tiles::ClaimSource::Measured,lo*sizeof(Word),hi-lo,
                  64*lo,0,64*(hi-lo));
      }
    }
    tiles::Bytes raw=placed?tiles::Bytes{reinterpret_cast<const U8*>(e.sparse_sites.data()),length*8}:
                           tiles::Bytes{reinterpret_cast<const U8*>(rows),words*sizeof(Word)};
    op.run(w,raw,ready);
  }
  Summary occupied(Worker& w,size_t j) {
    const auto lo=j*grain,hi=std::min(words,lo+grain);
    Summary result{{},0,words,0,false};
    for(size_t k=lo;k<hi;++k) {
      auto& r=rows[k];
      const auto at=k*64,end=std::min(length,at+64);
      const auto all=tiles::Register::below(end-at);
      if(plane!=Whole) {r.mask=all;r.index=1;}
      if(placed || !support) {
        result.has_zero|=r.mask!=all;
        r.mask=all;
      }
      result.peak=std::max(result.peak,r.index);
      if(!r.mask || !e.emit_values) continue;
      result.first=std::min(result.first,k);
      r.index=result.count;
      result.count+=std::popcount(r.mask);
    }
    if(height) result.support=Placement{columns+j*height,height}.release(Plain{w.output});
    return result;
  }
  // A sub-byte field at global bit zero modulo eight owns the byte.
  // A jump always lands on a nonempty group. No atomic OR, padding
  // writes or temporary expansion, including across a word boundary.
  void pack(size_t j) const {
    const auto stop=std::min(words,(j+1)*grain);
    for(size_t k=j*grain;k<stop;++k) {
      const auto& r=rows[k];
      if(!r.mask) continue;
      if(octets && width==8) {
        U8 bytes[64];
        tiles::gather(destination+r.index,residual(k*64,std::min<size_t>(64,length-k*64),bytes),r.mask);
        continue;
      }
      auto bit=r.index*width;
      for(auto m=r.mask;m;m&=m-1,bit+=width) {
        if(bit&7) continue;
        auto* out=destination+bit/8;
        if(width>=8) {
          auto value=code(k*64+std::countr_zero(m));
          for(unsigned b=0;b<width;b+=8) out[b/8]=U8(value>>b);
        } else {
          U64 pending=m,t=k;
          unsigned value=0;
          for(unsigned b=0;b<8;b+=width) {
            if(!pending) {
              t=rows[t].next;
              if(t==words) break;
              pending=rows[t].mask;
            }
            value|=(unsigned(code(t*64+std::countr_zero(pending)))&((1u<<width)-1))<<b;
            pending&=pending-1;
          }
          *out=U8(value);
        }
      }
    }
  }
  void place(Worker& w,size_t count) {
    auto v=operands(w,true);
    auto bytes=tiles::ceil_div(width*count,8);
    v.threads=words*32;
    v.output(w,3,destination,bytes);
    v.map(w,{tiles::Kernel::Pack,length,bytes+words*sizeof(Word)+count*(octets?1:8),count*4},
          {n,0,0,1,grain*64},[this](Worker&,size_t j){pack(j);},[](Worker&){});
  }
  void emit(Worker& w,Node* root) {
    auto x=root->data;
    const bool valued=x.count!=0;
    if(sign && !octets) {
      observed|=x.has_zero;
      if(!observed && x.peak && plane==Whole) --x.peak;
    }
    if(octets) width=explicit_bw?e.bit_width:inherit_spec?spec_bit_width(inherited.val_spec):U8(8);
    else if(support || length) {
      width=min_power2_width(x.peak,valued);
      if(explicit_bw || inherit_spec)
        width=std::max(width,inherit_spec?spec_bit_width(inherited.val_spec):e.bit_width);
    } else if(explicit_bw) width=e.bit_width;
    else if(inherited.val_spec!=0xff) {
      width=spec_bit_width(inherited.val_spec);
      sign=spec_is_signed(inherited.val_spec);observed=spec_observed_zero(inherited.val_spec);
      difference=spec_prior_xor(inherited.val_spec);
    }
    auto spec=make_val_spec(width,sign,observed,difference);
    const bool typed=valued || explicit_bw || difference || (observed && !inherit_spec);
    U16 labels[sizeof(Header::data)];
    const auto at=wire.size();
    ScopeKey key=inherited.key;
    const Header h(inherited,extent,spec,U8(BIT_EXTENT|(typed?BIT_SPEC:0)),e.meta.size(),
                   disclosure_bits(support,valued,leaf,e.accum_support),record?&key:nullptr,labels);
    child=h.write(wire,e.meta);
    if(record) {
      record->put(SPAN_HEADER,at,at+h.size,labels[0]);
      for(U32 j=1;j<h.size;++j) record->trace.record(at+j,labels[j]);
      record->put(SPAN_META,at+h.size,wire.size(),key.before(FR_META));
      key.metadata(e.meta);
      child.key=key;
      if(!e.meta.empty()) child.tag=e.meta.size()<4?0:load_le32(e.meta.data());
    }
    const auto payload=wire.size();
    const auto masks=support?x.support.expose(Plain{w.output},extent,valued):tiles::ByteRun{};
    const auto base=payload+masks.size;
    wire.resize(base+tiles::ceil_div(width*x.count,8));
    masks.distribute(w,[out=wire.data()+payload](Worker& lane,size_t,size_t rank,tiles::Octets x) {
        tiles::transfer(lane,x.bytes,{out+rank,x.size()},{},0,[](Worker&){});
    },{nullptr,[](void*,Worker&,size_t){}});
    if(record) record->put(SPAN_SUPPORT,payload,base,key.before(FR_SUPPORT));
    if(!valued || !width) return;
    if(record) record->put(SPAN_VALUES,base,wire.size(),key.before(FR_VALUES),text_payload(spec,child.tag));
    destination=wire.data()+base;
    struct Ends {size_t rank,next;};
    tiles::descend(w,root,Ends{0,words},[](const Node& p,Ends x){
        Ends left{x.rank,p.right->count?p.right->data.first:x.next};
        return std::pair{left,Ends{x.rank+p.left->count,x.next}};
    },[this](Worker& lane,const Node* leaf,Ends x,tiles::To<size_t> end) {
        auto first=leaf->start*grain;
        for(auto i=std::min(first+grain,words);i>first;) {
            auto& r=rows[--i];
            if(!r.mask) continue;
            r.next=x.next;r.index+=x.rank;x.next=i;
        }
        end(lane,leaf->count);
    },tiles::To<size_t>{this,[](void* p,Worker& q,size_t count) {
        static_cast<SectionWriter*>(p)->place(q,count);
    }});
  }
  ScopeBindings write() {
    auto& team=tiles::Team::local();
    auto& w=team.begin();
    const auto item=octets?1:sizeof(U64);
    grain=std::max<size_t>(1,tiles::hardware().l1/(4*item*64));
    words=tiles::ceil_div(length,64);
    n=std::max<size_t>(1,tiles::ceil_div(words,grain));
    rows=w.output.array<Word>(words);
    auto launch=[this](Worker& w) {
      tiles::adjacent(w,{0,n},1,
        [this](Worker& q,tiles::Range r,tiles::To<Node*> done) {
          auto x=occupied(q,r.lo);
          done(q,q.output.make<Node>(nullptr,nullptr,r.lo,x.count,x));
        },[](Worker& q,Node* l,Node* r) {
          Summary x=l->data;
          x.support.merge(Plain{q.output},r->data.support);
          x.first=std::min(x.first,r->data.first);
          x.has_zero|=r->data.has_zero;
          x.count+=r->count;x.peak=std::max(x.peak,r->data.peak);
          return q.output.make<Node>(l,r,l->start,x.count,x);
        },tiles::To<Node*>{this,[](void* p,Worker& q,Node* root) {
          static_cast<SectionWriter*>(p)->emit(q,root);
        }});
    };
    auto gather=[this,launch](Worker& q){project(q,launch);};
    if(!length || plane!=Whole) gather(w);
    else {
      auto v=operands(w,false);
      v.threads=words*32;
      v.map(w,{tiles::Kernel::Presence,length,length*item+words*sizeof(Word),2*length},
          {n,0,0,1,grain*64*item},[this](Worker&,size_t j){inspect(j);},gather);
    }
    team.finish();
    return child;
  }
};

static inline ScopeBindings append_enclosure(const EnclosureSpec& enc,const ScopeBindings& parent,
                                            std::vector<U8>& wire,bool open_for_children=false,Written* log=nullptr) {
  const bool leaf=enc.children.empty() && !open_for_children;
  auto bindings=SectionWriter(enc,parent,wire,leaf,log).write();
  if(open_for_children) return bindings;
  for(const auto& ch:enc.children) append_enclosure(ch,bindings,wire,false,log);
  if(!leaf) {
    if(log) log->close(wire.size(),bindings.key);
    wire.push_back(kClose);
  }
  return parent;
}
static inline std::vector<U8> encode_enclosure(const EnclosureSpec& root,bool close_stream=false,Written* log=nullptr) {
  std::vector<U8> wire(kMagic,kMagic+4);
  if(log) log->begin();
  append_enclosure(root,{},wire,false,log);
  if(log) log->trace.record(wire.size(),ScopeKey{}.before(FR_BODY));
  if(close_stream) {
    if(log) log->close(wire.size(),{});
    wire.push_back(kClose);
  }
  return wire;
}
static inline std::vector<U8> encode_close() {return {kClose};}

// Convenience 1: raw bytes -> 1 self-closing leaf enclosure (or 0-extent leaf for empty bytes).
// Optional prior_bytes enables BIT_PRIOR_XOR differential lane pervasion.
static inline std::vector<U8> encode_bytes(
    std::span<const U8> src,
    U32 kind_tag = fourcc('B','Y','T','E'),
    std::span<const U8> prior_bytes = {},Written* log=nullptr) {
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
  return encode_enclosure(root,false,log);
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
    U32 kind_tag = fourcc('S','P','A','N'), bool retain_tags = false,Written* log=nullptr) {
  if (spans.empty()) return encode_bytes(src,kind_tag,{},log);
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
  if(log) log->begin();
  std::vector<ScopeBindings> frames{append_enclosure(root,{},wire,true,log)};
  open.clear();
  for (size_t i=0;i<spans.size();++i) {
    const auto& part=spans[i];
    const U32 parent=parents[i];
    while (!open.empty() && open.back()!=parent) {
      if(log) log->close(wire.size(),frames.back().key);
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
    auto scope=append_enclosure(e,frames.back(),wire,inner,log);
    if (inner) {open.push_back(U32(i)); frames.push_back(scope);}
  }
  if(log) for(size_t i=0;i<frames.size();++i)
    log->close(wire.size()+i,frames[frames.size()-1-i].key);
  wire.insert(wire.end(),frames.size(),kClose);
  return wire;
}

// Stable rank is (first significant plane descending, original ordinal).
// One inventory of occupied inputs serves every refinement. The next
// position in a refinement is fixed by the previously disclosed sites.
static inline void append_progressive_enclosure(std::vector<U8>& wire,U32 kind_tag,
    std::span<const U8> meta,std::span<const I64> dense,U8 min_plane=0) {
  using W=tiles::Worker;
  const auto grain=std::max<size_t>(64,tiles::hardware().l1/(sizeof(I64)*8*64)*64);
  const auto n=std::max<size_t>(1,tiles::ceil_div(dense.size(),grain));
  const tiles::Grid rows{n,0,0,1,grain*sizeof(I64)};
  auto& team=tiles::Team::local();
  auto& w=team.begin();
  // The rank order is literally (descending significance, source
  // tile). One ordinary rank projection supplies every scatter origin.
  auto* parts=w.output.array<size_t>(64*n+1);
  std::array<size_t,64> totals{},base{};
  auto slot=[n](unsigned bit,size_t j){return (63-bit)*n+j;};
  tiles::Storage store;
  U64* sites=nullptr;
  I64* values=nullptr;
  size_t active=0;
  tiles::Vectors pass{};
  pass.threads=32*n;
  pass.repeats=tiles::ceil_div(grain,512);
  pass.args.shape[0]=dense.size();
  pass.args.shape[1]=grain;
  pass.args.shape[2]=min_plane;
  pass.args.shape[3]=n;
  pass.set(w,0,dense.data(),dense.size(),tiles::TILE_I64,true);
  pass.set(w,1,parts,64*n+1,tiles::TILE_I64,false);
  auto each=[&](size_t j,auto emit) {
    const auto end=std::min(dense.size(),(j+1)*grain);
    for(size_t i=j*grain;i<end;i+=64) {
      auto bits=nonzero_mask_i64_64(dense.data()+i,std::min<size_t>(64,end-i));
      for(;bits;bits&=bits-1) {
        const auto site=i+std::countr_zero(bits);
        emit(site,std::bit_width(magnitude(dense[site]))-1);
      }
    }
  };
  auto publish=[&](W& lane,size_t count) {
    active=count;
    for(int bit=63;bit>=int(min_plane);--bit) {
      base[bit]=parts[slot(bit,0)];
      totals[bit]=parts[slot(bit,n)]-base[bit];
    }
    if(!active) return;
    sites=store.arena().array<U64>(active);
    values=store.arena().array<I64>(active);
    pass.set(lane,2,sites,active,tiles::TILE_I64,false);
    pass.set(lane,3,values,active,tiles::TILE_I64,false);
    pass.map(lane,{tiles::Kernel::Scatter,dense.size(),
             dense.size_bytes()+64*n*sizeof(size_t)+active*16,dense.size()*6},rows,
       [&](W&,size_t j) {
         std::array<size_t,64> local{};
         each(j,[&](size_t site,unsigned bit) {
           if(bit<min_plane) return;
           const auto at=parts[slot(bit,j)]+local[bit]++;
           sites[at]=site;
           values[at]=dense[site];
         });
       },[](W&){});
  };
  auto rank=[&](W& q) {tiles::ranks(q,64*n,parts,publish);};
  pass.map(w,{tiles::Kernel::Inventory,dense.size(),
           dense.size_bytes()+64*n*sizeof(size_t),dense.size()*4,!dense.empty()},rows,
     [&](W&,size_t j) {
       std::array<size_t,64> counts{};
       each(j,[&](size_t,unsigned bit){if(bit>=min_plane) ++counts[bit];});
       for(unsigned bit=0;bit<64;++bit) parts[slot(bit,j)]=counts[bit];
     },rank);
  team.finish();
  int top=63;
  while(top>=0 && !totals[top]) --top;
  const auto spec=make_val_spec(1,false);
  const auto scope=Header({},dense.size(),spec,BIT_EXTENT|BIT_SPEC,6+meta.size(),0).write(wire);
  U8 tag[4];
  store_le32(tag,kind_tag);
  wire.insert(wire.end(),tag,tag+4);
  wire.push_back(top<0?min_plane:U8(top));
  wire.push_back(min_plane);
  if(!meta.empty()) wire.insert(wire.end(),meta.begin(),meta.end());
  for(int p=top;p>=int(min_plane);--p) {
    auto disclose=[&](size_t lo,size_t count,bool initial) {
      if(!count) return;
      EnclosureSpec e;
      e.bit_width=0xfe;
      e.emit_support=e.accum_support=initial;
      if(initial) e.sparse_sites={sites+lo,count};
      e.sparse_values={values+lo,count};
      SectionWriter out(e,scope,wire,true,nullptr);
      out.plane=initial?U8(SectionWriter::Sign):U8(p);
      out.write();
    };
    disclose(0,base[p],false);
    disclose(base[p],totals[p],true);
  }
  wire.push_back(kClose);
}

static inline std::vector<U8> encode_progressive_bitplanes(
    U32 kind_tag, std::span<const U8> meta, std::span<const I64> dense, U8 min_plane = 0) {
  std::vector<U8> wire(kMagic, kMagic + 4);
  append_progressive_enclosure(wire, kind_tag, meta, dense, min_plane);
  return wire;
}

// Choose from complete releases. The final child remains available for
// prediction when there is more than one stage. A singleton can still
// have its enclosing close as a continuation.
inline size_t release_count(size_t n,double fraction) {
  if(!n || fraction<0) return 0;
  return std::clamp<size_t>(size_t(std::nearbyint(std::clamp(fraction,0.,1.)*n)),1,n>1?n-1:1);
}

// Each stage is a sibling, including empty stages. No mark or peak depends on a later stage.
static inline void append_stage_children(
    std::vector<U8>& wire, U32 kind_tag, std::span<const std::span<const I64>> stages,
    bool progressive, U8 min_plane, ScopeBindings parent_scope = {0, 0xFF, true},
    size_t release=0,size_t* cut=nullptr) {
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
    if(cut && release && !--release) *cut=wire.size();
  }
}

static inline std::vector<U8> encode_stages(
    U32 kind_tag, std::span<const U8> meta, std::span<const std::span<const I64>> stages,
    bool /*nest_chain*/ = false, bool progressive = false, U8 min_plane = 0,
    double release_fraction=-1,size_t* cut=nullptr) {
  std::vector<U8> wire(kMagic, kMagic + 4);
  Header({},0,0,BIT_EXTENT,4+meta.size(),disclosure_bits(false,false,stages.empty())).write(wire);
  U8 tag[4];
  store_le32(tag, kind_tag);
  wire.insert(wire.end(), tag, tag + 4);
  if (!meta.empty()) wire.insert(wire.end(), meta.begin(), meta.end());
  if(cut) *cut=0;
  append_stage_children(wire,kind_tag,stages,progressive,min_plane,{0,0xff,true},
                        release_count(stages.size(),release_fraction),cut);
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
    const bool explicit_bw = (bit_width != 0xFE && bit_width != 0xFF);
    U8 eff_spec = inh.val_spec;
    bool need_spec = false;
    if (explicit_bw || observed_zero || prior_xor) {
      const U8 bw = explicit_bw ? bit_width : (inh.val_spec != 0xFF ? spec_bit_width(inh.val_spec) : U8(8));
      eff_spec = make_val_spec(bw, is_signed, observed_zero, prior_xor);
      need_spec = (eff_spec != inh.val_spec);
    }
    const auto next=Header(inh,eff_ext,eff_spec,U8((has_extent?BIT_EXTENT:0)|
            (need_spec?BIT_SPEC:0)),meta.size(),0).write(wire_,meta);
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
    tiles::Planes<U64,kMaxLevels> live{};
    U64 base[kMaxLevels]{};
    U32 d=h-1;
    live.mask[d]=load_le64(wire.data()+p[d]);
    for(;;) {
      if(!live.mask[d]) {
        if(++d==h) return true;
        continue;
      }
      const U32 slot=std::countr_zero(live.mask[d]);
      live.mask[d]&=live.mask[d]-1;
      const U64 at=base[d]+(U64(slot)<<(6*d));
      const U64 word=load_le64(wire.data()+p[d-1]);
      p[d-1]+=8;
      if(d==1) {if(!emit(at,word)) return false;}
      else {--d;base[d]=at;live.mask[d]=word;}
    }
  }

  // Rank all support masks, including intermediate levels, at once.
  // Each tree has 1 + popcount(internal masks) words. This identity
  // maps a final child rank to the corresponding packed payload byte.
  bool read_byte_sections(std::span<const Span> sections,std::span<U8> out,
                          std::span<const U8> prior={}) const {
    using namespace tiles;
    auto& team=Team::local();
    Team::Scratch lifetime(team);
    auto& w=team.resume();
    Size n=0;
    for(const auto& s:sections) n+=s.kind==SPAN_SUPPORT;
    ByteTrees trees{wire,prior,out,w.output.array<ByteRoot>(n)};
    for(const auto& s:sections) if(s.kind==SPAN_SUPPORT) {
      const auto& e=enclosures[s.owner];
      if(e.extent>out.size()-trees.bytes || s.wire_hi>wire.size() ||
         !e.extent || (e.mark&BIT_ACCUM) || spec_is_signed(e.val_spec) ||
         spec_bit_width(e.val_spec)!=8 || s.data_hi-s.data_lo>wire.size()-s.wire_hi ||
         (s.data_hi!=s.data_lo && !(e.mark&BIT_VALUES))) return false;
      const auto shift=(pyramid_height(e.extent)-1)*6;
      const auto width=s.wire_hi-s.wire_lo;
      U64 mask=0;
      if(!shift) {
        if(width!=root_support_bytes(e.extent,e.mark)) return false;
        if(!width) mask=1;
        for(U64 k=0;k<width;++k) mask|=U64(wire[s.wire_lo+k])<<(k*8);
      }
      trees.add(e.extent,s.wire_lo,shift?width/8:1,s.wire_hi,mask,shift,spec_prior_xor(e.val_spec));
    }
    if(trees.bytes!=out.size()) return false;
    trees.run(w);
    team.finish();
    return true;
  }

  bool restore_byte_tree_into(std::span<U8> out) const {
    if(!is_strict_valid() || enclosures[0].extent!=out.size()) return false;
    for(const auto& e:enclosures)
      if((e.mark&BIT_SUPPORT) && spec_prior_xor(e.val_spec)) return false;
    return read_byte_sections(spans,out);
  }

  bool restore_byte_tree(std::vector<U8>& out,U64 extent) const {
    if (enclosures.empty() || enclosures[0].extent!=extent) return false;
    out.resize(extent);
    return restore_byte_tree_into(out);
  }

  // The parser guarantees strict site order within a support word
  // tree. A value-only frame can inherit several such trees. Preserve
  // their original order at a repeated address, even for a window.
  bool bound(U64 lo,U64 hi) const {
    return lo<=hi && hi<=sites.size() && hi<=values.size();
  }
  bool restore_enclosure_dense(U32 enc_idx, std::vector<I64>& dense,
                               U64 limit_bytes = kMaxDenseRestore) const {
    return read_window(enc_idx,0,kMaxExtent,dense,limit_bytes);
  }
  bool restore_enclosure_sparse(U32 enc_idx, std::vector<U64>& out_sites,
                                std::vector<I64>& out_values) const {
    if (enc_idx>=enclosures.size()) return false;
    const auto& e=enclosures[enc_idx];
    if(!bound(e.data_lo,e.data_hi)) return false;
    const auto count=size_t(e.data_hi-e.data_lo);
    out_sites.resize(count);out_values.resize(count);
    if(!count) return true;
    auto& team=tiles::Team::local();
    tiles::Team::Scratch scratch(team);
    auto& w=team.resume();
    auto copy=[&](const auto& src,auto& dst) {
      const auto n=count*8;
      tiles::transfer(w,{reinterpret_cast<const U8*>(src.data()+e.data_lo),n},
                        {reinterpret_cast<U8*>(dst.data()),n},{},0,[](tiles::Worker&){});
    };
    copy(sites,out_sites);
    copy(values,out_values);
    team.finish();
    return true;
  }
  bool read_window(U32 enc_idx, U64 lo, U64 hi, std::vector<I64>& out,
                   U64 limit_bytes = kMaxDenseRestore) const {
    if(enc_idx>=enclosures.size() || lo>hi) return false;
    const auto& e=enclosures[enc_idx];
    if(lo>=e.extent) {out.clear();return true;}
    hi=std::min(hi,e.extent);
    if(hi-lo>limit_bytes/sizeof(I64) || !bound(e.data_lo,e.data_hi)) return false;
    out.assign(size_t(hi-lo),0);
    if(out.empty() || e.data_lo==e.data_hi) return true;
    const bool sorted=e.mark&BIT_SUPPORT;
    auto begin=sites.begin()+e.data_lo,end=sites.begin()+e.data_hi;
    if(sorted) {
      begin=std::lower_bound(begin,end,lo);
      end=std::lower_bound(begin,end,hi);
    }
    const auto at=size_t(begin-sites.begin()),count=size_t(end-begin);
    if(!count) return true;
    auto& team=tiles::Team::local();
    tiles::Team::Scratch scratch(team);
    tiles::Bindings{{sites.data()+at,count},{values.data()+at,count},
        reinterpret_cast<U8*>(out.data()),size_t(lo),out.size(),true,false}.apply(team.resume(),sorted);
    team.finish();
    return true;
  }

  // Each sign group supplies a sorted site interval to later refinements.
  // Descriptors refer to the group's original slice. Intersections are
  // evaluated by the owners of the requested output intervals.
  bool restore_progressive_dense(U32 root_enc_idx, std::vector<I64>& dense,
                                 U64 limit_bytes = kMaxDenseRestore) const {
    if(root_enc_idx>=enclosures.size()) return false;
    const auto& root=enclosures[root_enc_idx];
    if(root.meta_hi>wire.size() || root.meta_hi-root.meta_lo<6) return false;
    const U8 top=wire[root.meta_lo+4];
    if(top>63 || root.extent>limit_bytes/sizeof(I64)) return false;
    dense.assign(size_t(root.extent),0);
    auto& team=tiles::Team::local();
    tiles::Team::Scratch scratch(team);
    auto& w=team.resume();
    using Step=tiles::Refinement;
    size_t end=root_enc_idx+1,groups=0;
    for(;end<enclosures.size();++end) {
      const auto& ch=enclosures[end];
      if(ch.parent==kNoParent || ch.parent<root_enc_idx) break;
      if(ch.parent!=root_enc_idx || !ch.complete) continue;
      if(!bound(ch.data_lo,ch.data_hi)) return false;
      groups+=bool(ch.mark&BIT_SUPPORT);
    }
    auto* runs=w.output.array<Step>(groups);
    auto schedule=[&](Step* data) {
      size_t count=0,n=0;
      auto append=[&](Step step){if(data) data[count]=step;++count;};
      int plane=top;
      bool seen=false;
      for(size_t i=root_enc_idx+1;i<end;++i) {
        const auto& ch=enclosures[i];
        if(ch.parent!=root_enc_idx || !ch.complete) continue;
        if(ch.mark&BIT_SUPPORT) {
          if(seen && !n) --plane;
          seen=true;
          if(plane<0) break;
          auto first=sites.begin()+ch.data_lo,last=sites.begin()+ch.data_hi;
          if(first!=last && last[-1]>=root.extent) last=std::lower_bound(first,last,root.extent);
          if(last!=first) {
            runs[n]={ch.data_lo,ch.data_lo,U64(last-first),U64(2*plane+1)};
            append(runs[n++]);
          }
        } else if(ch.mark&BIT_VALUES) {
          if(--plane<0) break;
          auto start=ch.data_lo;
          for(size_t j=0;j<n && start<ch.data_hi;++j) {
            const auto k=std::min(runs[j].count,ch.data_hi-start);
            append({runs[j].sites,start,k,U64(2*plane)});
            start+=k;
          }
        }
      }
      return count;
    };
    auto n=schedule(nullptr);
    if(!n) return true;
    auto* actions=w.output.array<Step>(n);
    schedule(actions);
    tiles::Refinements{sites,values,{actions,n},dense}.run(w);
    team.finish();
    return true;
  }

  // Byte leaves, nested disclosures, and lifted ranges all share the
  // same output address convention. A prior is visible to exactly the
  // differential sections. Different sections own disjoint outputs.
  void put(tiles::Worker& w,const Enclosure& e,U64 first,U64 last,
           std::span<U8> out,bool differential,std::span<const U8> prior,
           std::atomic<bool>* valid=nullptr) const {
    const auto n=size_t(last-first);
    const bool sorted=e.mark&BIT_SUPPORT;
    tiles::Bindings b{std::span(sites).subspan(first,n),std::span(values).subspan(first,n),
                      out.data(),0,out.size(),false,differential,valid};
    const auto prefix=std::min(prior.size(),out.size());
    if(differential && prefix)
      tiles::transfer(w,prior.first(prefix),out.first(prefix),{},0,
          [b,sorted](tiles::Worker& q){b.apply(q,sorted);});
    else b.apply(w,sorted);
  }
  bool restore_bytes(U32 root_enc_idx, std::vector<U8>& out,
                     std::span<const U8> prior = {},
                     U64 limit_bytes = kMaxDenseRestore) const {
    if(root_enc_idx>=enclosures.size()) return false;
    const auto& root=enclosures[root_enc_idx];
    const bool leaf=root.mark&BIT_LEAF;
    auto contributes=[&](const Enclosure& e) {
      return leaf || (e.extent && (e.mark&(BIT_SUPPORT|BIT_VALUES)));
    };
    bool trees=true;
    U64 total=0;
    size_t end=root_enc_idx;
    for(;end<enclosures.size();++end) {
      const auto& e=enclosures[end];
      if(end!=root_enc_idx && (leaf || e.parent==kNoParent || e.parent<root_enc_idx)) break;
      if(!e.complete || !e.intact) return false;
      if(!contributes(e)) continue;
      if(e.extent>limit_bytes-total) return false;
      total+=e.extent;
      trees&=(e.mark&BIT_SUPPORT) && !(e.mark&BIT_ACCUM) &&
             spec_bit_width(e.val_spec)==8 && !spec_is_signed(e.val_spec);
    }
    if(trees) {
      const auto stop=end<enclosures.size()?enclosures[end].span_idx:spans.size();
      out.resize(total);
      return read_byte_sections(std::span(spans).subspan(root.span_idx,stop-root.span_idx),out,prior);
    }
    for(size_t i=root_enc_idx;i<end;++i) {
      const auto& e=enclosures[i];
      if(contributes(e) && !bound(e.data_lo,e.data_hi)) return false;
    }
    out.assign(size_t(total),0);
    std::atomic<bool> valid{true};
    auto& team=tiles::Team::local();
    tiles::Team::Scratch scratch(team);
    auto& w=team.resume();
    size_t off=0;
    for(size_t i=root_enc_idx;i<end;++i) {
      const auto& e=enclosures[i];
      if(!contributes(e)) continue;
      put(w,e,e.data_lo,e.data_hi,std::span(out).subspan(off,e.extent),
          spec_prior_xor(e.val_spec),prior.subspan(std::min(off,prior.size())),&valid);
      off+=e.extent;
    }
    team.finish();
    return valid.load();
  }

  // Total outer-byte projection. Only the caller's requested prefix
  // becomes dense. Literal material stays literal at the lifted level.
  std::vector<U8> outer_bytes(U64 limit = kMaxDenseRestore) const {
    auto visit=[&](auto emit) {
      U64 size=0;
      for(const auto& s:spans) {
        if(size>=limit) break;
        U64 count=0;
        if(s.kind==SPAN_LITERAL) count=s.wire_hi-s.wire_lo;
        else if(s.owner<enclosures.size() && (s.kind==SPAN_VALUES ||
                (s.kind==SPAN_SUPPORT && s.data_lo==s.data_hi))) count=enclosures[s.owner].extent;
        count=std::min(count,limit-size);
        if(count) emit(s,size,count);
        size+=count;
      }
      return size;
    };
    std::vector<U8> out(visit([](const Span&,U64,U64){}),0);
    if(out.empty()) return out;
    auto& team=tiles::Team::local();
    tiles::Team::Scratch scratch(team);
    auto& w=team.resume();
    visit([&](const Span& s,U64 offset,U64 n) {
      auto target=std::span(out).subspan(offset,n);
      if(s.kind==SPAN_LITERAL) {
        tiles::transfer(w,std::span(wire).subspan(s.wire_lo,n),target,{},0,[](tiles::Worker&){});
      } else if(s.kind==SPAN_VALUES) {
        const U64 last=std::min<U64>(s.data_hi,std::min(sites.size(),values.size()));
        if(last>s.data_lo) put(w,enclosures[s.owner],s.data_lo,last,target,false,{});
      }
    });
    team.finish();
    return out;
  }
};

// ---------------------------------------------------------------------------
// 5. Defunctionalized POD Pushdown Transducer (Pure Void-Algebra + Q50)
// ---------------------------------------------------------------------------

static inline bool is_text_u8_enclosure(const Forest& f, U32 enc_idx) noexcept {
  if (enc_idx >= f.enclosures.size()) return false;
  const auto& e = f.enclosures[enc_idx];
  return e.meta_hi-e.meta_lo>=4 && e.meta_hi<=f.wire.size() &&
         text_payload(e.val_spec,load_le32(f.wire.data()+e.meta_lo));
}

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
  ScopeTrace* trace_=nullptr;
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
  bool touches_extent_=false;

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
      touches_extent_=true;
      if(bind_) level_bases_.assign(1, 0);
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

  // Only the final descendant of the final parent can meet a partial
  // right edge. Losing that branch makes every subsequent word full
  // width. Projecting the wire therefore needs no expanded addresses.
  U64 consume_support(Frame& f,std::span<const U8> words) {
    const U32 shift=U32(f.level)*6;
    const U64 n=words.size()/8;
    const U32 edge=U32(((f.extent-1)>>shift)&63);
    const bool last=touches_extent_ && n==f.rem;
    const U64 tail=last?tiles::Register::below(edge+1):UINT64_MAX;
    const bool child=f.level+1!=cur_height_;
    const auto count=tiles::ByteTrees::survey(words,tail,child,shift,
        bind_?level_bases_.data()+f.aux:nullptr,next_level_bases_);
    if(count>>63) return ~count+1;
    if(last) touches_extent_=(load_le64(words.data()+words.size()-8)>>edge)&1;
    leaf_count_+=count;
    f.aux+=n;f.rem-=n;
    return 0;
  }

  void finish_support_level() {
    Frame& f = stack_[sp_];
    if (f.level > 0 && leaf_count_) {
      if(bind_) {
        level_bases_.swap(next_level_bases_);
        next_level_bases_.clear();
      }
      --f.level;
      f.rem = std::exchange(leaf_count_,0);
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
  explicit Transducer(bool bind = true,ScopeTrace* trace=nullptr) : trace_(trace),bind_(bind) {
    out_.spans.push_back({0, 0, SPAN_STREAM, FLAG_INTACT, 0, 0, 0, 0, 0, 0});
    stack_[0] = {FR_ABSORB, 0, 0, 0, 0, kNoParent, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, false, false};
    stack_[1] = {FR_MAGIC,  0, 0, 0, 0, kNoParent, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, false, false};
    sp_ = 1;
  }

  // Strictly pre-action enclosing closure scope hash (depends ONLY on bytes consumed so far).
  U16 current_scope_u16() const noexcept {
    const Frame& f = stack_[sp_];
    return ScopeKey{f.scope_hash,sp_,f.val_spec}.before(f.kind);
  }

  // Bytes admissible under the already-decoded claim. Stop at each
  // support depth so the next rank count comes from its actual masks.
  U64 released_bytes() const noexcept {
    const auto& f=stack_[sp_];
    switch(f.kind) {
      case FR_VALUES: case FR_META: return f.rem;
      case FR_SUPPORT: return f.rem*(cur_height_==1?root_support_bytes(f.extent,f.mark):8)-acc_len_;
      case FR_ABSORB: return UINT64_MAX;
      default: return 0;
    }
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

private:
  size_t consume_loaded(std::span<const U8> chunk, bool stop_on_leaf) {
    const U32 initial_leaf = last_leaf_;
    const U8* in  = chunk.data();
    const U8* end = in + chunk.size();

    while (in < end) {
      if (stop_on_leaf && initial_leaf != last_leaf_) break;
      if(trace_) trace_->record(wire_pos_,current_scope_u16());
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
          child.scope_hash = ScopeKey{f.scope_hash,sp_,f.val_spec}.child(b).hash;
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
          ScopeKey key{f.scope_hash,sp_,f.val_spec};
          key.specify(spb);f.scope_hash=key.hash;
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
            ScopeKey key{f.scope_hash,sp_,f.val_spec};
            key.metadata({out_.wire.data()+f.meta_lo,size_t(f.meta_hi-f.meta_lo)});
            f.scope_hash=key.hash;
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
            const auto bad=consume_support(f,{in,size_t(batch*8)});
            const auto consumed=8*(bad?bad:batch);
            in+=consumed;wire_pos_+=consumed;
            if(bad) {unenclose_one_level(cur_sup_lo_,wire_pos_);goto next_outer;}
          }
          if (f.rem > 0 && in < end) {
            const U32 take = U32(std::min<U64>(wbytes - acc_len_, U64(end - in)));
            std::memcpy(acc_ + acc_len_, in, take);
            acc_len_ += take; in += take; wire_pos_ += take;
            if (acc_len_ == wbytes) {
              std::memset(acc_+wbytes,0,8-wbytes);
              acc_len_ = 0;
              if (consume_support(f,{acc_,8})) {
                unenclose_one_level(cur_sup_lo_,wire_pos_);break;
              }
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
