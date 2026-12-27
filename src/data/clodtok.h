// clodtok — dictionary spellings of the disclosures produced by ccctok.
#pragma once
#include "ccctok.h"
#include "tile.h"

namespace cca {
static constexpr U32 kMaxPieceLen = 128; // longest published ctok v3 content piece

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
  if (run.size() == 1)
    return run[0] == 's' || run[0] == 't' || run[0] == 'd' || run[0] == 'm';
  if (run.size() != 2) return false;
  return (run[0] == 'l' && run[1] == 'l') ||
         ((run[0] == 'r' || run[0] == 'v') && run[1] == 'e');
}

// Reversible UTF-8 content marking after Land (2026) / Claude 4.7 (0xF5..0xF9).
static inline void land_mark_into(std::span<const U8> s, bool capscode, std::vector<U8>& out) {
  out.clear();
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
}

static inline std::vector<U8> land_mark(std::span<const U8> s, bool capscode = true) {
  std::vector<U8> out;
  land_mark_into(s, capscode, out);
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
    U8 scratch[kMaxPieceLen + 4];
    std::span<const U8> s = chunk;
    if (pending_len > 0) {
      std::memcpy(scratch, pending, pending_len);
      std::memcpy(scratch + pending_len, chunk.data(), chunk.size());
      s = {scratch, pending_len + chunk.size()};
      pending_len = 0;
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

// CCV1 dictionary methods:
//   0 = Literal (byte atoms 0..255)
//   1 = PathPiece-L (longest-last min-count)
//   2 = MinGram (tropical (min, +) semiring)
//   3 = reversible marked content without caps lock (v4.7 convention)
//   4 = reversible marked content with caps lock (v3 convention)
struct Vocab {
  U8               method    = 0;
  U32              size      = 0;
  U32              max_len   = 1;
  std::vector<U8>  pool;
  std::vector<U32> off;
  std::vector<I64> scores;
  std::vector<U8>  numeric; // 1 iff all bytes in piece are ASCII digits '0'..'9'

  // A word is traversed in the direction of the semiring recurrence.
  // The first two symbols index a dense LUT. Descendants exist only
  // for observed extensions. Zero is never a compound dictionary ID.
  struct Edge {U32 child=0, sibling=0; U16 id=0; U8 label=0;};
  std::vector<U16> pairs;
  std::vector<Edge> arcs;
  // The immutable pair dispatch is installed at dictionary load. Each
  // cache group reads one copy. Deep, sparse edges stay shared.
  std::vector<U16> cache_pairs;
  const U16* table(size_t group) const {
    return group && group*pairs.size()<=cache_pairs.size()?
           cache_pairs.data()+(group-1)*pairs.size():pairs.data();
  }

  std::span<const U8> word(U32 id) const noexcept {
    return {pool.data() + off[id], off[id + 1] - off[id]};
  }
  static inline U32 pair_key(U8 a,U8 b) {return (U32(a)<<8)|b;}
  U32 extend(U32 parent,U8 c) const noexcept {
    auto j=arcs[parent].child;
    while(j && arcs[j].label!=c) j=arcs[j].sibling;
    return j;
  }
  bool load_ccv1(std::span<const U8> raw) {
    if (raw.size() < 9 || std::memcmp(raw.data(), "CCV1", 4) != 0) return false;
    const U8 m = raw[4];
    if (m > 4) return false;
    const U32 n = load_le32(raw.data() + 5);
    if (n < 256 || n > 65536) return false;

    std::vector<U8>  new_pool;
    std::vector<U32> new_off(n + 1, 0);
    std::vector<U64> saved(n);
    std::vector<I64> new_scores(n);
    U32 scale=1;
    std::vector<U8>  new_numeric(n, 0);
    U32 new_max_len = 1;

    size_t pos = 9;
    for (U32 i = 0; i < n; ++i) {
      if (pos + 12 > raw.size()) return false;
      const U32 len = load_le32(raw.data() + pos);
      const U64 bits=load_le64(raw.data()+pos+4);
      const U32 exponent=U32((bits>>52)&2047);
      pos+=12;
      if(pos+len>raw.size() || !len || len>kMaxPieceLen || exponent==2047) return false;
      saved[i]=bits;scale=std::max(scale,exponent);
      // Strictly validate byte atoms 0..255!
      if (i < 256 && (len != 1 || raw[pos] != U8(i))) return false;
      if (i >= 256 && len == 1) return false;
      new_off[i] = U32(new_pool.size());
      new_pool.insert(new_pool.end(), raw.data() + pos, raw.data() + pos + len);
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

    // CCV1 stores IEEE binary64 bits. Extract sign, exponent and significand
    // once. The largest magnitude needs at most 62 bits, so adding any
    // addressable number of these integer weights fits a signed 128-bit sum.
    for(U32 i=0;i<n;++i) {
      const U64 bits=saved[i];
      const U32 e=U32((bits>>52)&2047);
      const U32 shift=scale-std::max<U32>(1,e);
      const U64 mantissa=(bits&((U64(1)<<52)-1))|(U64(e!=0)<<52);
      const I64 weight=shift>=64?0:I64((mantissa<<9)>>shift);
      new_scores[i]=(bits>>63)?-weight:weight;
    }
    // Number the two-byte roots before any descendants. At most n-256
    // roots exist, even in a book with 65,536 entries.
    std::vector<U16> starts(65536);
    U32 roots=0;
    for(U32 id=256;id<n;++id) {
      auto* p=new_pool.data()+(m==1?new_off[id+1]-2:new_off[id]);
      auto& root=starts[m==1?pair_key(p[1],p[0]):pair_key(p[0],p[1])];
      if(!root) root=U16(++roots);
    }
    std::vector<Edge> nodes(roots+1);
    for (U32 id=256;id<n;++id) {
      const auto a=new_off[id], b=new_off[id+1];
      const auto at=[&](U32 k){return new_pool[m==1?b-1-k:a+k];};
      U32 i=starts[pair_key(at(0),at(1))];
      for(U32 k=2;k<b-a;++k) {
        const auto x=at(k);
        U32 j=nodes[i].child;
        while (j && nodes[j].label!=x) j=nodes[j].sibling;
        if (!j) {
          j=U32(nodes.size());
          nodes.push_back({0,nodes[i].child,0,x});
          nodes[i].child=j;
        }
        i=j;
      }
      if (nodes[i].id) return false;
      nodes[i].id=U16(id);
    }
    pairs=std::move(starts);
    arcs=std::move(nodes);
    const auto replicas=tiles::hardware().groups(tiles::hardware().workers)-1;
    cache_pairs.resize(replicas*pairs.size());
    for(size_t j=0;j<replicas;++j)
      std::copy(pairs.begin(),pairs.end(),cache_pairs.begin()+j*pairs.size());

    method      = m;
    size        = n;
    max_len     = new_max_len;
    pool        = std::move(new_pool);
    off         = std::move(new_off);
    scores      = std::move(new_scores);
    numeric     = std::move(new_numeric);
    credit.assign(size,0);
    for(U32 id=256;id<size;++id) {
      __int128 diff=scores[id];
      for(U8 b:word(id)) diff-=scores[b];
      credit[id]=diff;
    }
    return true;
  }

  // Measure a covering against spelling every byte literally. A literal
  // contributes exactly (0,0). A matching word v contributes |v|-1
  // saved positions and its score minus the scores of its own bytes.
  std::vector<__int128> credit;
  size_t grain=std::max<size_t>(2*kMaxPieceLen,tiles::option("CCCTOK_TILE_BYTES",
      std::bit_floor(std::max<size_t>(2*kMaxPieceLen,tiles::hardware().l1/8))));
  struct Piece {
    tiles::Bytes input;
    size_t role=0,dst=0,count=0;
    std::span<const U16> encoded{};
    std::span<tiles::View<U16>> fragments{};
    bool reversed=false;
    struct Source {
      size_t size;
      tiles::Bytes (*window)(const Source*,tiles::Arena&,size_t,size_t);
    };
    const Source* source=nullptr;
    size_t bytes() const {return source?source->size:input.size();}
    tiles::Bytes window(tiles::Arena& a,size_t begin,size_t end) const {
      if(source) return source->window(source,a,begin,end);
      return input.subspan(begin,end-begin);
    }
    tiles::View<U16> fragment(size_t i) const {
      auto x=fragments[i];
      return {dst+(reversed?count-x.rank-x.items.size():x.rank),x.items};
    }
    void scatter(tiles::Worker& w,U16* output) const {
      if(fragments.empty()) {
        if(count) std::memcpy(output+dst,encoded.data(),encoded.size_bytes());
      } else tiles::map_tiles(w,{fragments.size(),0,0,1,tiles::hardware().l1/4},
        [this,output](tiles::Worker&,size_t i) {
          auto z=fragment(i);
          if(!z.items.empty()) std::memcpy(output+z.rank,z.items.data(),z.items.size_bytes());
        },[](tiles::Worker&){});
    }
    template<class Sink> void emit(Sink sink) const {
      if(fragments.empty()) {tiles::emit(dst,encoded,sink);return;}
      for(size_t i=0;i<fragments.size();++i) {
        auto z=fragment(i);tiles::emit(z.rank,z.items,sink);
      }
    }
  };
  struct Scratch {
    std::vector<Piece> pieces;
    std::vector<U8> marked;
  };
  struct Gain {
    __int128 score;
    U64 saved;
    bool better(Gain b) const {
      return b.saved==UINT64_MAX || (saved!=UINT64_MAX &&
        (saved>b.saved || (saved==b.saved && score>b.score)));
    }
    Gain operator+(Gain b) const {
      if(saved==UINT64_MAX || b.saved==UINT64_MAX) return {0,UINT64_MAX};
      return {score+b.score,saved+b.saved};
    }
  };
  struct State {Gain gain; U32 out;};
  struct Matrix {
    Gain* weights;
    U32 rows,cols;
    Gain at(U32 i,U32 j) const {return weights?weights[i*cols+j]:Gain{};}
  };
  struct Step {U64 count;U32 next;};
  struct Route {
    Step* exits=nullptr;
    U32 size=0;
    Step only{};
    Step at(U32 i) const {return size>1?exits[i]:size?only:Step{0,i};}
    Step& operator[](U32 i) {return size>1?exits[i]:only;}
  };
  // A literal has zero gain. At an arbitrary entrance, the suffix
  // therefore has the state of the first winning compound at or after
  // it, or the appropriate boundary state. Ring slots are consumed
  // only by those winners. At most max_len subsequent starts are live.
  struct Cover {
    struct Entry {U16 offset,id;};
    struct Group {
      Group* next;
      size_t base;
      U32 count;
      // One 128-byte group. A high offset starts a new group even
      // when the previous group still has space. No interval limit.
      Entry entries[(128-2*sizeof(size_t)-sizeof(U32))/sizeof(Entry)];
    };
    Group* first=nullptr;
    void push(tiles::Arena& storage,size_t start,U16 id) {
      auto* p=first;
      if(!p || p->count==std::size(p->entries) || p->base-start>UINT16_MAX) {
        p=storage.array<Group>(1);
        p->next=first;p->base=start;p->count=0;first=p;
      }
      p->entries[p->count++]={U16(p->base-start),id};
    }
    template<class F> void each(F visit) const {
      for(auto* p=first;p;p=p->next) for(size_t k=p->count;k-->0;) {
        auto e=p->entries[k];
        visit(p->base-e.offset,e.id);
      }
    }
  };
  struct Ring {
    State* value;
    size_t* site;
    size_t mask,cursor=0;
    Ring(tiles::Arena& a,size_t n)
      :value(a.array<State>(n)),site(a.array<size_t>(n)),mask(n-1) {}
    void push(size_t i,State s) {
      cursor=(cursor-1)&mask;
      site[cursor]=i;value[cursor]=s;
    }
    State at(size_t i,size_t& slot) const {
      while(site[slot]<i) slot=(slot+1)&mask;
      return value[slot];
    }
  };
  struct Part {
    size_t start,end;
    U32 inputs,outputs;
    U16* words;
    Cover path;
    tiles::Arena work;
  };

  // A zero-dimensional matrix is the identity. A 1x1 cost can always
  // be divided out since no decision can distinguish two paths there.
  static Matrix compose(tiles::Worker&,tiles::Arena& dest,Matrix right,Matrix left) {
    if(!left.rows || !right.rows) return left.rows?left:right;
    Matrix c{nullptr,left.rows,right.cols};
    if(c.rows==1 && c.cols==1) return c;
    c.weights=dest.array<Gain>(c.rows*c.cols);
    for(U32 i=0;i<c.rows;++i) for(U32 k=0;k<c.cols;++k) {
      Gain v{0,UINT64_MAX};
      for(U32 j=0;j<left.cols;++j) {
        auto candidate=left.at(i,j)+right.at(j,k);
        if(candidate.better(v)) v=candidate;
      }
      c.weights[i*c.cols+k]=v;
    }
    return c;
  }
  static Route follow(tiles::Worker&,tiles::Arena& dest,Route left,Route right) {
    if(!left.size || !right.size) return left.size?left:right;
    Route a{left.size>1?dest.array<Step>(left.size):nullptr,left.size};
    for(U32 i=0;i<left.size;++i) {
      auto u=left.at(i),v=right.at(u.next);
      a[i]={u.count+v.count,v.next};
    }
    return a;
  }

  template<bool Reverse> struct Reader {
    const Vocab* book;
    tiles::Bytes bytes;
    size_t origin,extent;
    const U16* dispatch;
    U8 operator[](size_t i) const {return bytes[(Reverse?extent-i-1:i)-origin];}
    static Reader view(const Vocab* book,const Piece& piece,size_t k,tiles::Worker& worker) {
      auto& a=worker.temporary;
      const U16* dispatch=book->table(worker.group);
      const auto n=piece.bytes();
      if(!piece.source) return {book,piece.input,0,n,dispatch};
      const auto halo=size_t(book->max_len-1);
      auto lo=k?k*book->grain-halo:0;
      auto hi=std::min(n,(k+1)*book->grain+halo+tiles::hardware().line/2);
      if(Reverse) {auto end=n-lo;lo=n-hi;hi=end;}
      return {book,piece.window(a,lo,hi),lo,n,dispatch};
    }
    U16 root(size_t i) const {return dispatch[pair_key((*this)[i],(*this)[i+1])];}
    template<class F> [[gnu::always_inline]] void edges(size_t i,U32 j,F match) const {
      for(U32 n=2;j;++n) {
        const auto& e=book->arcs[j];
        if(e.id) match(e.id,n);
        if(!e.child || i+n>=extent) break;
        j=book->extend(j,(*this)[i+n]);
      }
    }
    U32 exits(size_t s) const {
      if(!book->method) return 1;
      U32 ports=1;
      for(size_t i=s-(book->max_len-1);i<s;++i)
        if(i+1<extent) edges(i,root(i),[&](U16,U32 n){if(i+n>s) ports=std::max(ports,U32(i+n-s+1));});
      return ports;
    }
    // Any token covering a seam begins within max_len-1 bytes before it.
    // Prefer a free cut. Otherwise retain every possible overshoot.
    std::pair<size_t,U32> seam(size_t k) const {
      if(!k) return {0,1};
      const auto b=k*book->grain;
      if(b>=extent) return {extent,1};
      size_t best=b;
      U32 count=book->max_len+1;
      const auto limit=std::min(extent,b+tiles::hardware().line/2);
      for(size_t s=b;s<limit;++s) {
        U32 ports=exits(s);
        if(ports<count) {count=ports;best=s;}
        if(count==1) break;
      }
      return {best,count};
    }
    Part span(size_t k) const {
      auto [a,m]=seam(k);
      auto [b,n]=seam(k+1);
      return {a,b,m,n,nullptr,{},{}};
    }

    // Look up independent pairs together. A missing edge neither writes
    // a DP cell nor allocates a literal action. Descending starts and
    // ascending lengths give the original recurrence and tie order.
    template<class F> void candidates(size_t lo,size_t hi,F visit) const {
      if(!book->method || book->max_len==1) return;
      hi=std::min(hi,extent-1);
      while(hi>=lo+8) {
        hi-=8;
        U16 key[8];
        U32 mask=0;
        for(U32 j=0;j<8;++j) {
          key[j]=root(hi+7-j);
          mask|=U32(key[j]!=0)<<j;
        }
        for(;mask;mask&=mask-1) {
          U32 j=std::countr_zero(mask);
          visit(hi+7-j,key[j]);
        }
      }
      while(hi>lo) {--hi;if(auto j=root(hi)) visit(hi,j);}
    }
    void reduce(Part& p,Ring& ring,Matrix suffix,U32 target,tiles::Arena* storage) const {
      for(U32 k=p.outputs;k-->0;) {
        Gain tail=target==UINT32_MAX ? suffix.at(k,0) :
          (k==target?Gain{}:Gain{0,UINT64_MAX});
        ring.push(p.end+k,{tail,k});
      }
      State best=ring.value[ring.cursor];
      const bool marked=book->method>=3;
      candidates(p.start,p.end,[&](size_t i,U16 root_id) {
        size_t slot=ring.cursor;
        U16 word=0;
        edges(i,root_id,[&](U16 id,U32 length) {
          State option=ring.at(i+length,slot);
          if(option.gain.saved==UINT64_MAX) return;
          option.gain.saved+=length-1;
          if(best.gain.saved!=UINT64_MAX && option.gain.saved<best.gain.saved) return;
          if constexpr(!Reverse) option.gain.score+=book->credit[id];
          if(best.gain.saved==option.gain.saved &&
             (option.gain.score<best.gain.score ||
              (option.gain.score==best.gain.score && marked && book->numeric[id]))) return;
          best=option;word=id;
        });
        if(!word) return;
        ring.push(i,best);
        if(storage) p.path.push(*storage,i,word);
      });
    }

    void trace(const Part& p,U32 entry,Step step,U16* out) const {
      size_t i=p.start+entry,j=0;
      auto literals=[&](size_t end) {
        if(i>=end) return;
        auto n=end-i;
        auto* src=bytes.data()+((Reverse?extent-end:i)-origin);
        auto* dst=out+(Reverse?step.count-j-n:j);
        std::copy_n(src,n,dst);
        i=end;j+=n;
      };
      p.path.each([&](size_t start,U16 id) {
        if(start<i) return;
        literals(start);
        out[Reverse?step.count-j-1:j]=id;
        ++j;i+=book->off[id+1]-book->off[id];
      });
      literals(p.end);
    }
    Matrix transfer(tiles::Worker& w,Part& p) const {
      auto mark=w.temporary.mark();
      Ring dp(w.temporary,book->window());
      p.work.enter(w.output);
      auto* costs=p.work.array<Gain>(p.inputs*p.outputs);
      for(U32 col=0;col<p.outputs;++col) {
        reduce(p,dp,{},col,nullptr);
        auto slot=dp.cursor;
        for(U32 row=0;row<p.inputs;++row)
          costs[row*p.outputs+col]=dp.at(p.start+row,slot).gain;
      }
      w.temporary.restore(mark);
      return {costs,p.inputs,p.outputs};
    }
    Route resolve(tiles::Worker& w,Part& p,Matrix right) const {
      auto mark=w.temporary.mark();
      Ring ring(w.temporary,book->window());
      const auto size=p.end-p.start;
      if(p.inputs>1) p.work.enter(w.output);
      reduce(p,ring,right,UINT32_MAX,p.inputs==1?&w.temporary:&p.work);
      Route steps{p.inputs>1?p.work.array<Step>(p.inputs):nullptr,p.inputs};
      auto slot=ring.cursor;
      for(U32 i=0;i<p.inputs;++i) {
        const auto v=ring.at(p.start+i,slot);
        const auto savings=v.gain.saved-right.at(v.out,0).saved;
        steps[i]={size+v.out-i-savings,v.out};
      }
      if(p.inputs==1) {
        p.words=w.destination.array<U16>(steps[0].count);
        trace(p,0,steps[0],p.words);
        p.path={};
      }
      w.temporary.restore(mark);
      return steps;
    }
  };

  // With both halos present, a cut with one exit is unconditional.
  // No continuation or neighbouring producer can change this spelling.
  tiles::Range interior(tiles::Bytes bytes,size_t group) const {
    const size_t h=max_len-1,n=bytes.size();
    if(!method || !h) return {0,n};
    const auto reach=tiles::hardware().line/2;
    if(n<2*(h+reach)+tiles::hardware().line) return {};
    auto find=[&](auto r) {
      size_t a=h,b=n-h;
      while(a<h+reach && r.exits(a)>1) ++a;
      if(a==h+reach) return tiles::Range{};
      while(b>n-h-reach && r.exits(b)>1) --b;
      if(b==n-h-reach) return tiles::Range{};
      return method==1?tiles::Range{n-b,n-a}:tiles::Range{a,b};
    };
    if(method==1) return find(Reader<true>{this,bytes,0,n,table(group)});
    return find(Reader<false>{this,bytes,0,n,table(group)});
  }
  size_t window() const {return std::bit_ceil(size_t(max_len)+1);}
  template<bool Backward,class Done>
  void schedule_role(tiles::Worker& origin,Piece& piece,Done done) const {
    using W=tiles::Worker;
    using R=Reader<Backward>;
    const size_t n=tiles::ceil_div(piece.bytes(),grain);
    auto* result=&piece;
    piece.fragments={};piece.reversed=Backward;
    if(n<=1) {
      if(n) {
        auto mark=origin.temporary.mark();
        auto reader=R::view(this,piece,0,origin);
        auto one=reader.span(0);
        auto step=reader.resolve(origin,one,{}).at(0);
        piece.count=step.count;
        piece.encoded={one.words,piece.count};
        origin.temporary.restore(mark);
      } else {piece.count=0;piece.encoded={};}
      done(origin);
      return;
    }
    // A cost summary can feed its left neighbour as soon as both
    // are published. Ready exit maps simultaneously flow to the right.
    auto* table=origin.output.make<tiles::Arena>();
    table->enter(origin.output);
    auto* parts=table->array<Part>(n);
    auto* routes=table->array<Route>(n);
    auto* views=origin.output.array<tiles::View<U16>>(n);
    result->fragments={views,n};
    auto* pending=table->make<size_t>(size_t(2));
    auto retire=[=](W& worker) {
      worker.arrived(*pending,[=](W& q) {
        for(size_t i=0;i<n;++i) parts[i].work.retire(q.output);
        table->retire(q.output);
        done(q);
      });
    };
    auto write=[=,this](W& lane,size_t i,Route prefix) {
      auto& p=parts[i];
      const auto enter=prefix.at(0),step=routes[i].at(enter.next);
      auto* words=p.words;
      if(p.inputs!=1) {
        words=lane.destination.array<U16>(step.count);
        auto mark=lane.temporary.mark();
        R::view(this,*result,i,lane).trace(p,enter.next,step,words);
        lane.temporary.restore(mark);
      }
      views[Backward?n-i-1:i]={enter.count,{words,step.count}};
      if(i+1==n) result->count=enter.count+step.count;
    };
    auto* offsets=tiles::ordered_scan(*table,origin,n,Route{},follow,write,retire);
    auto local=[=,this](W& w,size_t i,Matrix right) {
      if(parts[i].inputs==1 && parts[i].outputs==1) return;
      auto mark=w.temporary.mark();
      auto reader=R::view(this,*result,i,w);
      routes[i]=reader.resolve(w,parts[i],right);
      w.temporary.restore(mark);
      offsets->supply(w,i,routes[i]);
    };
    auto* costs=tiles::ordered_scan<true>(*table,origin,n,Matrix{},compose,local,retire);
    tiles::map_tiles(origin,{n,window()*sizeof(State),pairs.size()*sizeof(pairs[0]),1,grain*3},
      [=,this](W& w,size_t i) {
        auto mark=w.temporary.mark();
        auto reader=R::view(this,*result,i,w);
        auto& p=parts[i];
        p=reader.span(i);
        if(p.inputs==1 && p.outputs==1) {
          routes[i]=reader.resolve(w,p,{});
          offsets->supply(w,i,routes[i]);
          costs->supply(w,i,Matrix{nullptr,1,1});
        } else costs->supply(w,i,reader.transfer(w,p));
        w.temporary.restore(mark);
      },[](W&){});
  }
  template<class Done>
  void schedule(tiles::Worker& w,Piece& piece,Done done) const {
    if(method==1) schedule_role<true>(w,piece,done);
    else schedule_role<false>(w,piece,done);
  }

  // A physical range owns adjacent declarations. Its exits are scanned
  // as soon as all words in the range have a length. Each piece follows
  // the same tile recurrence as a seam in a coefficient disclosure.
  static size_t role_grain() {
    return std::max<size_t>(1,tiles::hardware().l1/(4*sizeof(Piece)));
  }
  template<class Send>
  void spell_views(std::span<Piece> pieces,size_t base,Send send,tiles::Team& team=tiles::Team::local(),
                   tiles::Pages* retained=nullptr) const {
    if(pieces.empty()) return;
    using W=tiles::Worker;
    const auto stride=role_grain();
    const auto n=tiles::ceil_div(pieces.size(),stride);
    auto& w=team.begin(retained);
    auto row=[=](size_t i){return pieces.subspan(i*stride,std::min(stride,pieces.size()-i*stride));};
    auto offsets=tiles::ordered_scan(w.output,w,n,size_t(0),
      [](W&,tiles::Arena&,size_t a,size_t b){return a+b;},
      [=](W& q,size_t i,size_t start) {
        for(auto& p:row(i)) {
          p.dst=base+start;start+=p.count;
        }
        send(q,row(i));
      },[](W&){});
    tiles::map_tiles(w,{n,window()*sizeof(State),pairs.size()*sizeof(pairs[0]),1,stride*sizeof(Piece)},
      [=,this](W& lane,size_t i) {
        auto run=row(i);
        auto* pending=lane.output.make<size_t>(run.size());
        auto completed=[=](W& q) {
          q.arrived(*pending,[=](W& worker) {
            size_t total=0;
            for(auto& p:run) total+=p.count;
            offsets->supply(worker,i,total);
          });
        };
        for(auto& p:run) schedule(lane,p,completed);
      },[](W&){});
    team.finish();
  }
  void spell(std::span<Piece> pieces,std::vector<U16>& ids) const {
    if(pieces.empty()) return;
    spell_views(pieces,ids.size(),[](tiles::Worker&,std::span<Piece>){});
    ids.resize(pieces.back().dst+pieces.back().count);
    auto& team=tiles::Team::local();
    auto& w=team.resume();
    auto* destination=ids.data();
    tiles::map_tiles(w,{pieces.size(),0,0,1,sizeof(Piece)},
      [=](tiles::Worker& q,size_t i) {
        pieces[i].scatter(q,destination);
      },[](tiles::Worker&){});
    team.finish();
  }
  std::vector<U16> tile(tiles::Bytes bytes) const {
    if(bytes.empty()) return {};
    std::vector<U16> ids;
    Piece p{bytes};
    spell({&p,1},ids);
    return ids;
  }
};

// Every emitted role is dictionary input. Container spans overlap their
// children and contribute nothing. Each physical role is a disclosure cut.
static inline bool spelling_span(const Span& s) noexcept {
  return s.kind != SPAN_STREAM && s.kind != SPAN_ENCLOSURE && s.wire_lo < s.wire_hi;
}

static inline bool marks_text(U8 method) noexcept { return method == 3 || method == 4; }

// Markers travel with their own word. In particular a byte pair that
// resembles EOW,BOW in an opaque span is just two ordinary octets there.
template<class Visit>
static inline void spelling_intervals(std::span<const U8> raw, bool is_text, U8 method,
                                      Vocab::Scratch& work, Visit&& visit) {
  if (raw.empty()) return;
  if (!is_text || !marks_text(method)) {
    visit(raw, false);
    return;
  }
  land_mark_into(raw, method == 4, work.marked);
  const std::span<const U8> text(work.marked);
  size_t start = 0;
  auto cut = [&](size_t end) {
    if (end > start) visit(text.subspan(start,end-start), true);
    start = end;
  };
  bool cased = false;
  for (size_t i = 0; i < text.size(); ++i) {
    const U8 b = text[i];
    if (b == kLandBow) cut(i-size_t(cased));
    if (b == kLandEow) cut(i+1);
    if (b == kLandEscape) ++i;
    cased = b == kLandShift || b == kLandCaps;
  }
  cut(text.size());
}

template<class Visit>
static inline void spelling_intervals(const Forest& f, const Span& s, U8 method,
                                      Vocab::Scratch& work, Visit&& visit) {
  if (!spelling_span(s)) return;
  const auto raw = std::span<const U8>(f.wire).subspan(s.wire_lo, s.wire_hi-s.wire_lo);
  const bool text = s.kind == SPAN_VALUES && marks_text(method) && is_text_u8_enclosure(f,s.owner);
  spelling_intervals(raw, text, method, work, visit);
}

// One complete, explicitly typed field, without ccctok framing.
static inline void append_content(std::span<const U8> raw, bool text, const Vocab& vocab,
                                  Vocab::Scratch& work, std::vector<U16>& ids) {
  work.pieces.clear();
  spelling_intervals(raw,text,vocab.method,work,[&](std::span<const U8> interval, bool) {
    work.pieces.push_back({interval});
  });
  vocab.spell(work.pieces,ids);
}

static inline void expand_content(std::span<const U16> ids, bool text, const Vocab& vocab,
                                  Vocab::Scratch& work, std::vector<U8>& raw) {
  const bool marked = text && marks_text(vocab.method);
  auto& buffer = marked ? work.marked : raw;
  buffer.clear();
  buffer.reserve(ids.size());
  for (U16 id : ids) {
    if (id < vocab.size) {
      const auto w = vocab.word(id);
      buffer.insert(buffer.end(),w.begin(),w.end());
    } else {
      buffer.push_back(U8(id));
      buffer.push_back(U8(id >> 8));
    }
  }
  if (marked) land_unmark(buffer,raw);
}

// A writer can supply its declarations directly. An external CCC wire
// supplies the identical intervals from the reader. Both use the same
// schedule, including structural words and the text marking operation.
template<class Roles,class Declare,class Finish>
static inline auto prepare_roles(std::span<const U8> wire,const Roles& spans,
                                          const Vocab& vocab,Declare declare,Finish finish) {
  Vocab::Scratch work;
  tiles::Storage stable;
  for(size_t i=0;i<spans.size();++i) {
    const auto& s=spans[i];
    if(s.kind==SPAN_STREAM || s.kind==SPAN_ENCLOSURE || s.wire_lo==s.wire_hi) continue;
    const auto bytes=wire.subspan(s.wire_lo,s.wire_hi-s.wire_lo);
    U8* copy=nullptr;
    spelling_intervals(bytes,s.kind==SPAN_VALUES && declare(s),vocab.method,work,[&](auto b,bool marked) {
      if(marked) {
        if(!copy) {
          copy=stable.arena().array<U8>(work.marked.size());
          tiles::copy_bytes(copy,work.marked.data(),work.marked.size());
        }
        b={copy+(b.data()-work.marked.data()),b.size()};
      }
      work.pieces.push_back({b,i});
    });
  }
  return finish(std::span<Vocab::Piece>(work.pieces));
}
template<class Roles,class Declare,class Report>
static inline std::vector<U16> spell_roles(std::span<const U8> wire,const Roles& spans,
                                          const Vocab& vocab,Declare declare,Report report) {
  return prepare_roles(wire,spans,vocab,declare,[&](auto pieces) {
    std::vector<U16> ids;
    vocab.spell(pieces,ids);
    size_t at=0,count=0;
    for(size_t i=0;i<spans.size();++i) {
      const auto before=count;
      while(at<pieces.size() && pieces[at].role==i) count+=pieces[at++].count;
      report(spans[i],before,count,std::span<const U16>(ids).subspan(before,count-before));
    }
    return ids;
  });
}
template<class Report>
static inline std::vector<U16> encode_ids(const Forest& f,const Vocab& v,Report report) {
  return spell_roles(f.wire,f.spans,v,[&](const Span& s){return is_text_u8_enclosure(f,s.owner);},
    [&](const Span& s,size_t lo,size_t hi,auto){report(s,lo,hi);});
}
template<class Report>
static inline std::vector<U16> encode_written(std::span<const U8> bytes,const Written& emitted,
                                             const Vocab& v,Report report) {
  return spell_roles(bytes,emitted.spans,v,[](const auto& r){return r.text;},report);
}
static inline std::vector<U16> encode_ids(const Forest& f, const Vocab& vocab) {
  return encode_ids(f,vocab,[](const Span&,size_t,size_t){});
}

// Every ID expands in the ordinary byte reader. Only a crossing of an
// actual cut is misplaced. At a completed span use the encoder's own rule
// to distinguish another spelling from another wire.
class IDTransducer {
  const Vocab* vocab_;
  Transducer tx_;
  bool audit_;
  U64 bad_ids_ = 0, bad_compounds_ = 0, noncanonical_spans_ = 0, tokens_pushed_ = 0;
  std::vector<U64> handoff_positions_;
  Vocab::Scratch work_;
  std::vector<U16> seen_, expected_;
  bool text_open_ = false;
  LandUnmarker unmarker_;
  std::vector<U8> decoded_, extra_;

  void completed(bool malformed) {
    if (!audit_ || !vocab_) return;
    const Span& s = tx_.last_leaf();
    if (s.kind != SPAN_LITERAL) {
      expected_.clear();
      const Forest& f=tx_.forest();
      append_content(std::span<const U8>(f.wire).subspan(s.wire_lo,s.wire_hi-s.wire_lo),
                     s.kind==SPAN_VALUES && is_text_u8_enclosure(f,s.owner),*vocab_,work_,expected_);
      if (malformed || expected_ != seen_) {
        ++noncanonical_spans_;
        tx_.mark_enclosure_noncanonical(s.parent ? s.owner : kNoParent);
      }
    }
    seen_.clear();
  }

  void apply_audit_flags(Forest& f) const noexcept {
    if (text_open_ && !unmarker_.done && unmarker_.produced >= unmarker_.count) {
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
  explicit IDTransducer(const Vocab* vocab, bool audit = true)
      : vocab_(vocab), tx_(audit), audit_(audit) {}

  U16 current_scope_u16() const noexcept { return tx_.current_scope_u16(); }
  bool awaiting_values() const noexcept { return tx_.in_values_frame(); }
  U64 wire_size() const noexcept { return tx_.forest().wire.size(); }
  U64 tokens_pushed() const noexcept { return tokens_pushed_; }
  U64 handoff_count() const noexcept { return handoff_positions_.size(); }
  const std::vector<U64>& handoff_positions() const noexcept { return handoff_positions_; }

  void push_id(U16 id) {
    ++tokens_pushed_;
    U8 raw[2];
    std::span<const U8> w;
    if (vocab_ && id < vocab_->size) w = vocab_->word(id);
    else {
      ++bad_ids_;
      tx_.mark_enclosure_noncanonical(tx_.current_enc_idx());
      store_le16(raw,id);
      w = raw;
    }
    if (audit_) seen_.push_back(id);
    // A noncanonical piece can straddle a role change. Consume its tail in
    // the new state, including when that state changes the meaning of F5..F9.
    U8 remainder[kMaxPieceLen + 4];
    while (!w.empty()) {
      if (!text_open_ && vocab_ && marks_text(vocab_->method) &&
          tx_.in_values_frame() && tx_.current_enclosure_is_text_u8()) {
        text_open_ = true;
        unmarker_.reset(tx_.current_values_rem());
      }
      if (text_open_) {
        decoded_.clear();
        extra_.clear();
        unmarker_.push(w, decoded_, extra_);
        tx_.feed(decoded_);
        if (!unmarker_.done) return;
        text_open_ = false;
        completed(unmarker_.malformed);
        if (extra_.empty()) return;
        std::memcpy(remainder, extra_.data(), extra_.size());
        w = {remainder,extra_.size()};
      } else {
        const auto before = tx_.last_leaf().wire_hi;
        const size_t used = tx_.consume(w,true);
        if (tx_.last_leaf().wire_hi != before) completed(false);
        w = w.subspan(used);
      }
      if (!w.empty()) ++bad_compounds_;
    }
  }

  void push_ids(std::span<const U16> ids) {
    for (U16 id : ids) push_id(id);
  }

  // Read the action before overwriting a possibly aliased scope destination.
  void push_scoped(std::span<const U16> ids,std::span<U16> scopes) {
    for(size_t i=0;i<ids.size();++i) {
      const auto id=ids[i];
      scopes[i]=current_scope_u16();
      push_id(id);
    }
  }

  Forest snapshot() const {
    Forest f = tx_.snapshot();
    apply_audit_flags(f);
    return f;
  }

  Forest commit_actor_handoff(bool emit_close = false) {
    if (emit_close) push_id(kClose);
    handoff_positions_.push_back(tokens_pushed_);
    return snapshot();
  }

  Forest finish() && {
    if (text_open_) {
      decoded_.clear();
      unmarker_.flush_pending(decoded_);
      tx_.feed(decoded_);
    }
    Forest f = std::move(tx_).finish();
    apply_audit_flags(f);
    return f;
  }
};

static inline Forest detokenize_ids(std::span<const U16> ids, const Vocab& vocab, bool bind_and_audit=true) {
  IDTransducer tx(&vocab,bind_and_audit);
  tx.push_ids(ids);
  return std::move(tx).finish();
}

// Stored actions use exactly the same pre-action scopes as fresh input.
// The destination may alias the actions (the command-line scope export).
static inline void replay_scopes(std::span<const U16> ids, std::span<U16> scopes, const Vocab& vocab) {
  IDTransducer tx(&vocab,false);
  tx.push_scoped(ids,scopes);
}

// Translate sparse boundaries to pre-action keys. A compound takes
// the state at its first octet, including inside a header.
template<class Key,class Emit> inline void scope_slice(SpanKind kind,U64& pos,
        std::span<const U16> run,const Vocab& v,Key key,bool text_end,U64 hi,Emit emit) {
    if(run.empty()) return;
    if(kind==SPAN_VALUES || kind==SPAN_SUPPORT || kind==SPAN_META || kind==SPAN_CLOSE) {
        const bool end=text_end && marks_text(v.method) && run.back()==kLandEow;
        if(run.size()>end) emit(run.size()-end,key(pos));
        if(end) emit(size_t(1),key(hi));
        return;
    }
    for(U16 id:run) {
        emit(size_t(1),key(pos));
        pos+=v.word(id).size();
    }
}
template<class Role,class Emit> inline void scope_runs(
    const Role& s,std::span<const U8> wire,std::span<const U16> run,
    const ScopeTrace& trace,const Vocab& v,bool text,Emit emit) {
    U64 pos=s.wire_lo;
    scope_slice(s.kind,pos,run,v,[&](U64 offset){return trace.at(offset);},
                text && s.wire_hi>s.wire_lo && wire[s.wire_hi-1]!=kLandEow,s.wire_hi,emit);
}

// Directory of rank views retained by a window. Each disclosure has
// one writer. The cursor owns just the ID pages and these descriptors.
struct ActionViews {
    using Size=tiles::Size;
    using Worker=tiles::Worker;
    using Storage=tiles::Storage;
    template<class T> using View=tiles::View<T>;
    template<class T> using List=tiles::List<T>;
    struct Part {View<U16> ids;Size depth;SpanKind kind;U16 scope;};
    Storage retained;
    std::span<List<Part>> segments;
    Size first=0,length=SIZE_MAX;
    Size group=0,part=0,offset=0;
    void open(Size n) {
        segments={retained.arena().array<List<Part>>(n),n};
        std::fill(segments.begin(),segments.end(),List<Part>{});
    }
    void add(Worker& w,Size index,Size depth,SpanKind kind,View<U16> z,U16 scope) {
        auto& span=segments[index];
        span.arena=&w.destination;
        auto lo=std::max(z.rank,first);
        auto hi=std::min(z.rank+z.items.size(),first+std::min(length,SIZE_MAX-first));
        if(lo<hi) span.push_back({{lo-first,z.items.subspan(lo-z.rank,hi-lo)},depth,kind,scope});
    }
    void write(std::span<U16> ids,std::span<U16> scopes) const {
        auto& team=tiles::Team::local();
        tiles::map_tiles(team.resume(),{segments.size()},[this,ids,scopes](Worker&,Size i) {
            for(auto entry:segments[i]) {
                auto z=entry.ids;
                std::memcpy(ids.data()+z.rank,z.items.data(),z.items.size_bytes());
                std::fill_n(scopes.data()+z.rank,z.items.size(),entry.scope);
            }
        },[](Worker&){});
        team.finish();
    }
    void read(std::span<U16> dst,std::span<U16> scopes={}) {
        while(!dst.empty()) {
            while(group<segments.size() && part==segments[group].size()) {++group;part=0;}
            if(group==segments.size()) tiles::extent_error("end of ID window");
            const auto& entry=segments[group][part];
            const auto view=entry.ids.items.subspan(offset);
            const auto n=std::min(dst.size(),view.size());
            std::memcpy(dst.data(),view.data(),n*sizeof(U16));
            if(!scopes.empty()) {
                std::fill_n(scopes.data(),n,entry.scope);
                scopes=scopes.subspan(n);
            }
            if(n==view.size()) {++part;offset=0;} else offset+=n;
            dst=dst.subspan(n);
        }
    }
};

template<class Source> struct ActionCursor {
    U64 position=0,pairs=0,source_bytes=0,prompt=0;
    U16 carry=0,key=0;
    ActionCursor(U64 n,U64 size,U64 release):pairs(n?n-1:0),source_bytes(size),prompt(release) {}
    void copy(std::span<U16> x,std::span<U16> y,std::span<U16> scopes,std::span<float> mask) {
        const size_t n=x.size();
        if(!n || n!=y.size() || n!=scopes.size() || n!=mask.size() || n>pairs-position)
            tiles::extent_error<std::invalid_argument>("mismatched window");
        auto& src=*static_cast<Source*>(this);
        if(!position) src.read({&carry,1},{&key,1});
        x.front()=carry;scopes.front()=key;
        src.read(y.first(n-1),scopes.subspan(1));
        src.read(y.last(1),{&key,1});
        std::copy_n(y.data(),n-1,x.data()+1);
        carry=y.back();
        const size_t skip=prompt>position+1?std::min<U64>(n,prompt-position-1):0;
        std::fill_n(mask.begin(),skip,0.f);
        std::fill(mask.begin()+skip,mask.end(),1.f);
        position+=n;
    }
};

// Only an externally supplied wire needs interpretation. Its roles and
// sparse boundary trace expire as soon as the scoped ID views are placed.
struct WireWindow:ActionCursor<WireWindow> {
    ActionViews directory;
    size_t count=0;
    WireWindow(std::span<const U8> wire,const Vocab& v,U64 size,size_t release):
            ActionCursor(0,size,0) {
        ScopeTrace trace;
        Transducer reader(false,&trace);
        reader.feed(wire);
        trace.record(wire.size(),reader.current_scope_u16());
        auto f=std::move(reader).finish();
        prepare_roles(wire,f.spans,v,[&](const Span& s){return is_text_u8_enclosure(f,s.owner);},
            [&](std::span<Vocab::Piece> pieces) {
                const auto stride=Vocab::role_grain();
                directory.open(tiles::ceil_div(pieces.size(),stride));
                v.spell_views(pieces,0,[&](tiles::Worker& lane,std::span<Vocab::Piece> row) {
                    auto group=size_t(row.data()-pieces.data())/stride;
                    for(auto& p:row) {
                        const auto& s=f.spans[p.role];
                        const auto* next=&p+1;
                        const bool last=next==pieces.data()+pieces.size() || next->role!=p.role;
                        if(release && last && s.wire_hi==release) prompt=p.dst+p.count;
                        const bool text=last && s.kind==SPAN_VALUES && is_text_u8_enclosure(f,s.owner);
                        U64 origin=s.wire_lo;
                        p.emit([&](auto z){
                            size_t pos=0;
                            scope_slice(s.kind,origin,z.items,v,
                                [&](U64 offset){return trace.at(offset);},
                                text && z.rank+z.items.size()==p.dst+p.count &&
                                    wire[s.wire_hi-1]!=kLandEow,
                                s.wire_hi,[&](size_t n,U16 key) {
                                    directory.add(lane,group,SIZE_MAX,s.kind,
                                        {z.rank+pos,z.items.subspan(pos,n)},key);
                                    pos+=n;
                                });
                        });
                    }
                },tiles::Team::local(),&directory.retained.pages());
                if(!pieces.empty()) count=pieces.back().dst+pieces.back().count;
            });
        pairs=count?count-1:0;
    }
    void read(std::span<U16> ids,std::span<U16> scopes){directory.read(ids,scopes);}
};

static inline std::pair<std::vector<U16>,std::vector<U16>> encode_to_ids_with_scopes(
    std::span<const U8> wire,const Vocab& vocab,size_t release=0,size_t* prompt=nullptr) {
    WireWindow row(wire,vocab,wire.size(),release);
    std::vector<U16> ids(row.count),scopes(row.count);
    row.directory.write(ids,scopes);
    if(prompt) *prompt=row.prompt;
    return {std::move(ids),std::move(scopes)};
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
