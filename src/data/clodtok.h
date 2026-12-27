// clodtok — dictionary spellings of the disclosures produced by ccctok.
#pragma once
#include "ccctok.h"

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
//   3 = reversible marked content without caps lock (v4.7 convention)
//   4 = reversible marked content with caps lock (v3 convention)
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
    if (m > 4) return false;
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

  // Only the traceback scales with the marked interval. All candidate
  // distances live in a window one wider than the largest dictionary word.
  struct Scratch {
    std::array<TropicalCost, kMaxPieceLen + 1> window;
    std::vector<U16> choice;
    std::vector<U8> marked;
  };

  void append(std::span<const U8> s, Scratch& work, std::vector<U16>& ids) const {
    const size_t n = s.size();
    if (!n) return;
    if (!method || size <= 256 || n == 1) {
      ids.insert(ids.end(), s.begin(), s.end());
      return;
    }
    auto& dp = work.window;
    auto& choice = work.choice;
    choice.resize(n);
    constexpr size_t W = kMaxPieceLen + 1;
    if (method == 1) {
      dp[0].count = 0;
      for (size_t i = 1; i <= n; ++i) {
        const U8 b = s[i-1];
        U32 best = dp[(i-1)%W].count + 1;
        U16 id = b;
        if (i >= 2 && has_suffix_pair(s[i-2], b)) {
          const U32 L = U32(std::min<size_t>(suffix_max[b], i));
          for (U32 k = 2; k <= L; ++k) {
            const U32 count = dp[(i-k)%W].count + 1;
            if (count > best) continue;
            const U32 candidate = lookup(s.data() + i-k, k);
            if (candidate == UINT32_MAX) continue;
            best = count;
            id = U16(candidate);
          }
        }
        dp[i%W].count = best;
        choice[i-1] = id;
      }
      size_t j = ids.size() + dp[n%W].count;
      ids.resize(j);
      for (size_t i = n; i;) {
        const U16 id = choice[i-1];
        ids[--j] = id;
        i -= off[id+1] - off[id];
      }
      return;
    }

    const bool digit_ties = method == 3 || method == 4;
    dp[n%W] = TropicalCost::one();
    for (size_t i = n; i-- > 0;) {
      const U8 b = s[i];
      TropicalCost best = dp[(i+1)%W].otimes(scores[b]);
      U16 id = b;
      if (i+1 < n && has_prefix_pair(b, s[i+1])) {
        const U32 L = U32(std::min<size_t>(prefix_max[b], n-i));
        U64 h = hash_step(0x9e3779b97f4a7c15ULL, b);
        for (U32 k = 2; k <= L; ++k) {
          h = hash_step(h, s[i+k-1]);
          const auto tail = dp[(i+k)%W];
          if (tail.count + 1 > best.count) continue;
          const U32 candidate = lookup_hashed(s.data()+i, k, hash_finish(h,k));
          if (candidate == UINT32_MAX) continue;
          const auto cost = tail.otimes(scores[candidate]);
          if (cost.count == best.count && (cost.score < best.score ||
              (digit_ties && cost.score == best.score && numeric[candidate]))) continue;
          best = cost;
          id = U16(candidate);
        }
      }
      dp[i%W] = best;
      choice[i] = id;
    }
    for (size_t i = 0; i < n;) {
      const U16 id = choice[i];
      ids.push_back(id);
      i += off[id+1] - off[id];
    }
  }

  std::vector<U16> tile(std::span<const U8> s) const {
    Scratch work;
    std::vector<U16> ids;
    append(s, work, ids);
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
  spelling_intervals(raw,text,vocab.method,work,[&](std::span<const U8> interval, bool) {
    vocab.append(interval,work,ids);
  });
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

static inline void append_spelling(const Forest& f, const Span& s, const Vocab& vocab,
                                   Vocab::Scratch& work, std::vector<U16>& ids) {
  spelling_intervals(f,s,vocab.method,work,[&](std::span<const U8> interval, bool) {
    vocab.append(interval, work, ids);
  });
}

static inline std::vector<U16> encode_ids(const Forest& f, const Vocab& vocab) {
  std::vector<U16> ids;
  ids.reserve(f.wire.size());
  Vocab::Scratch work;
  for (const auto& s : f.spans) append_spelling(f,s,vocab,work,ids);
  return ids;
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
      append_spelling(tx_.forest(),s,*vocab_,work_,expected_);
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
  for (size_t i=0;i<ids.size();++i) {
    const auto id=ids[i];
    scopes[i]=tx.current_scope_u16();
    tx.push_id(id);
  }
}

// Encode CCA3 wire into IDs and the pre-action enclosing closure scope of each ID.
static inline std::pair<std::vector<U16>, std::vector<U16>> encode_to_ids_with_scopes(
    std::span<const U8> wire,
    const Vocab& vocab) {
  Transducer intervals(false);
  intervals.feed(wire);
  std::vector<U16> ids = encode_ids(std::move(intervals).finish(), vocab);
  std::vector<U16> scopes(ids.size(), 0);
  replay_scopes(ids,scopes,vocab);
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
