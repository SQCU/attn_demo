// clodtok — dictionary spellings of the disclosures produced by ccctok.
#pragma once
#include "tile_engram.h"
#include "clodtok_tiles.h"

namespace cca {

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

// The open-ended form uses the same carry, case and escape states.
static inline bool land_unmark(std::span<const U8> s,std::vector<U8>& out) {
  out.clear();out.reserve(s.size());
  LandUnmarker reader;
  reader.reset(UINT64_MAX);
  std::vector<U8> tail;
  reader.push(s,out,tail);
  const auto valid=!reader.pending_len || reader.pending[0]!=kLandEscape;
  reader.flush_pending(out);
  return valid && tail.empty();
}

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
                                      clodtok::Scratch& work, Visit&& visit) {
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
                                      clodtok::Scratch& work, Visit&& visit) {
  if (!spelling_span(s)) return;
  const auto raw = std::span<const U8>(f.wire).subspan(s.wire_lo, s.wire_hi-s.wire_lo);
  const bool text = s.kind == SPAN_VALUES && marks_text(method) && is_text_u8_enclosure(f,s.owner);
  spelling_intervals(raw, text, method, work, visit);
}

// One complete, explicitly typed field, without ccctok framing.
static inline void append_content(std::span<const U8> raw, bool text, const Vocab& vocab,
                                  clodtok::Scratch& work, std::vector<U16>& ids) {
  work.pieces.clear();
  spelling_intervals(raw,text,vocab.method,work,[&](std::span<const U8> interval, bool) {
    work.pieces.push_back({interval});
  });
  clodtok::append(vocab,work.pieces,ids);
}

static inline void expand_content(std::span<const U16> ids, bool text, const Vocab& vocab,
                                  clodtok::Scratch& work, std::vector<U8>& raw) {
  const bool marked = text && marks_text(vocab.method);
  auto& buffer = marked ? work.marked : raw;
  clodtok::Expansion{ids,&vocab}.apply(work.directory,buffer);
  if (marked) land_unmark(buffer,raw);
}

// A writer can supply its declarations directly. An external CCC wire
// supplies the identical intervals from the reader. Both use the same
// schedule, including structural words and the text marking operation.
template<class Roles,class Declare,class Finish>
static inline auto prepare_roles(std::span<const U8> wire,const Roles& spans,
                                          const Vocab& vocab,Declare declare,Finish finish) {
  clodtok::Scratch work;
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
  return finish(std::span<clodtok::Interval>(work.pieces));
}
template<class Roles,class Declare,class Report>
static inline std::vector<U16> spell_roles(std::span<const U8> wire,const Roles& spans,
                                          const Vocab& vocab,Declare declare,Report report) {
  return prepare_roles(wire,spans,vocab,declare,[&](auto pieces) {
    std::vector<U16> ids;
    clodtok::append(vocab,pieces,ids);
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
  clodtok::Scratch work_;
  std::vector<U16> seen_, expected_;
  ScopeTrace keys_;
  bool text_open_ = false;
  LandUnmarker unmarker_;
  std::vector<U8> decoded_, extra_, expanded_;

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

  // Word-width views and contiguous batches enter through the same
  // release function. The offsets are for the raw expansion, before
  // text case and escape controls. A partial word keeps its own scope.
  template<class Observe>
  void push_spans(std::span<const U16> ids,Observe observe) {
    if(ids.empty()) return;
    const clodtok::Expansion x{ids,vocab_};
    constexpr size_t W=clodtok::Expansion::width;
    auto& d=work_.directory;
    x.apply(d,expanded_);
    const auto bytes=std::span<const U8>(expanded_);
    size_t p=0,i=0,next=0;
    auto next_bad=[&](size_t after) {
      for(size_t j=after/W;j<d.malformed.size();++j) {
        U32 bits=d.malformed[j];
        if(j==after/W) bits&=UINT32_MAX<<(after%W);
        if(bits) return j*W+size_t(std::countr_zero(bits));
      }
      return ids.size();
    };
    size_t bad=next_bad(0);
    while(p<bytes.size()) {
      const bool start=p==next;
      const auto first=i;
      const U16 scope=current_scope_u16();
      const auto at=wire_size();
      const bool values=awaiting_values();
      size_t edge=start?p+x.length(ids[i]):next;
      const bool invalid=start && i==bad;
      if(invalid) {
        ++bad_ids_;
        tx_.mark_enclosure_noncanonical(tx_.current_enc_idx());
        bad=next_bad(i+1);
      }
      if(!text_open_ && vocab_ && marks_text(vocab_->method) &&
          tx_.in_values_frame() && tx_.current_enclosure_is_text_u8()) {
        text_open_=true;
        unmarker_.reset(tx_.current_values_rem());
      }
      bool complete=false,malformed=false;
      if(text_open_) {
        decoded_.clear();extra_.clear();
        unmarker_.push(bytes.subspan(p,edge-p),decoded_,extra_);
        tx_.feed(decoded_);
        p=edge-extra_.size();
        if(unmarker_.done) {
          text_open_=false;
          complete=true;malformed=unmarker_.malformed;
        }
      } else {
        // Claims disclose a fixed-size run. Stop at an unknown control
        // byte or an invalid ID, which must be interpreted in context.
        if(start && !invalid) {
          auto count=std::min<U64>(bytes.size()-p,tx_.released_bytes());
          size_t limit=p+count;
          if(bad!=ids.size()) limit=std::min(limit,d.ranks[bad/W]);
          edge=std::max(edge,limit);
          // A partial last word is consumed in the next frame only
          // when a genuine role boundary lies inside that word.
        }
        const auto before=tx_.last_leaf().wire_hi;
        p+=tx_.consume(bytes.subspan(p,edge-p),true);
        complete=tx_.last_leaf().wire_hi!=before;
      }
      if(start) {
        if(i+W<=ids.size() && d.ranks[i/W+1]<=p) {
          const size_t group=std::upper_bound(d.ranks.begin()+i/W,d.ranks.end(),p)-d.ranks.begin()-1;
          i=std::min(ids.size(),group*W);
          next=d.ranks[group];
        }
        // Also account for an action which closed a pending text word
        // without consuming a byte. Its remainder belongs to the parent.
        while(i<ids.size() && (next<p || i==first)) next+=x.length(ids[i++]);
        tokens_pushed_+=i-first;
        if(audit_) seen_.insert(seen_.end(),ids.begin()+first,ids.begin()+i);
        observe(first,i-first,scope,at,values);
      }
      if(complete) completed(malformed);
      if(p<next && complete) ++bad_compounds_;
    }
  }
  void push_scoped(std::span<const U16> ids,std::span<U16> scopes) {
    keys_.changes.clear();
    push_spans(ids,[this,scopes](size_t first,size_t,U16 scope,U64,bool) {
      if(!scopes.empty()) keys_.record(first,scope);
    });
    if(!scopes.empty()) keys_.expand(scopes.first(ids.size()));
  }
  void push_id(U16 id) {push_scoped({&id,1},{});}
  void push_ids(std::span<const U16> ids) {push_scoped(ids,{});}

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
        tiles::map_tiles(team.resume(),{segments.size()},[this,ids,scopes](Worker& w,Size i) {
            for(auto entry:segments[i]) {
                auto z=entry.ids;
                tiles::actions(w,z.items,ids.subspan(z.rank,z.items.size()),
                               scopes.subspan(z.rank,z.items.size()),entry.scope,[](Worker&){});
            }
        },[](Worker&){});
        team.finish();
    }
    template<class F> void consume(Size count,F emit) {
        Size i=0;
        while(i<count) {
            while(group<segments.size() && part==segments[group].size()) {++group;part=0;}
            if(group==segments.size()) tiles::extent_error("end of ID window");
            const auto& entry=segments[group][part];
            const auto view=entry.ids.items.subspan(offset);
            const auto n=std::min(count-i,view.size());
            emit(i,view.first(n),entry.scope);
            if(n==view.size()) {++part;offset=0;} else offset+=n;
            i+=n;
        }
    }
    void read(std::span<U16> dst,std::span<U16> scopes={}) {
        auto& team=tiles::Team::local();
        tiles::Team::Scratch frame(team);
        consume(dst.size(),[&](Size i,auto ids,U16 key) {
            const Size n=ids.size();
            tiles::actions(team.resume(),ids,dst.subspan(i,n),
                           scopes.empty()?scopes:scopes.subspan(i,n),key,[](Worker&){});
        });
        team.finish();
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
        auto* parts=src.parts();
        if(!position) {
            if(parts) parts->consume(1,[&](size_t,auto view,U16 k){carry=view[0];key=k;});
            else src.read({&carry,1},{&key,1});
        }
        x.front()=carry;scopes.front()=key;
        const size_t skip=prompt>position+1?std::min<U64>(n,prompt-position-1):0;
        if(!parts) {
            src.read(y.first(n-1),scopes.subspan(1));
            src.read(y.last(1),{&key,1});
        }
        auto& team=tiles::Team::local();
        tiles::Team::Scratch frame(team);
        auto publish=[&](size_t i,auto view,U16 k) {
            const auto len=view.size(),m=std::min(len,n-i-1);
            tiles::targets(team.resume(),view,k,x.subspan(i+1,m),y.subspan(i,len),
                           scopes.subspan(i+1,m),mask.subspan(i,len),skip>i?skip-i:0);
            if(i+len==n) key=k;
        };
        if(parts) parts->consume(n,publish);
        else publish(0,y,key);
        team.finish();
        carry=y.back();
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
            [&](std::span<clodtok::Interval> pieces) {
                const auto stride=clodtok::role_grain();
                directory.open(tiles::ceil_div(pieces.size(),stride));
                clodtok::assign(v,pieces,0,[](size_t)->U16*{return nullptr;},[&](tiles::Worker& lane,std::span<clodtok::Interval> row) {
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
    ActionViews* parts(){return &directory;}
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

    tiles::engram::keys(std::array{x0,x1,x2,x3,s0,s1,s2,e1,e2},[&](U32 h,U64 v) {
        if(h<12) out.serial[h]=v;
        else if(h<20) out.enclosure[h-12]=v;
        else out.mixed[h-20]=v;
        if(num_buckets) out.buckets[h]=U32(std::has_single_bit(num_buckets)?
                                           v&(num_buckets-1):v%num_buckets);
    });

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

// A leaf names the cache slots touched in 32 steps. Each internal
// word is the union of two adjacent words. Search only earlier leaves,
// then the last matching slot within a leaf. A different tag in the
// same slot displaces all older values, exactly as in a streaming step.
struct EngramMap {
    const U16 *ids,*scopes;
    size_t n,leaves;
    U64* tree;
    U64 buckets;
    U64 *serial,*enclosure,*mixed;
    U32* output;
    size_t earlier(size_t pos,U64 bit) const {
        auto i=leaves+(pos>>5);
        while(i>1) {
            if((i&1) && (tree[i-1]&bit)) {
                --i;
                while(i<leaves) i=2*i+bool(tree[2*i+1]&bit);
                return (i-leaves+1)<<5;
            }
            i>>=1;
        }
        return 0;
    }
    void entry(size_t i) const {
        const auto tag=scopes[i];
        const U32 slot=tag&63u;
        const U64 bit=U64(1)<<slot;
        U64 history[2]={0x30001,0x30002};
        size_t count=0;
        for(auto p=i;p && count<2;) {
            if(!(p&31)) {p=earlier(p,bit);if(!p) break;}
            const auto prev=scopes[--p];
            if((prev&63u)!=slot) continue;
            if(prev!=tag) break;
            history[count++]=ids[p];
        }
        const std::array<U64,9> x{ids[i],i?ids[i-1]:0x10001ULL,
            i>=2?ids[i-2]:0x10002ULL,i>=3?ids[i-3]:0x10003ULL,
            tag,i?scopes[i-1]:0x20001ULL,i>=2?scopes[i-2]:0x20002ULL,
            history[0],history[1]};
        tiles::engram::keys(x,[&](U32 h,U64 v) {
            if(h<12) serial[12*i+h]=v;
            else if(h<20) enclosure[8*i+h-12]=v;
            else mixed[4*i+h-20]=v;
            output[24*i+h]=buckets?U32(std::has_single_bit(buckets)?v&(buckets-1):v%buckets):0;
        });
    }
    void emit(tiles::Worker& w) const {
        using namespace tiles;
        Vectors v{};
        v.set(w,0,ids,n,TILE_I16,true);
        v.set(w,1,scopes,n,TILE_I16,true);
        v.set(w,2,tree,2*leaves,TILE_I64,true);
        v.set(w,3,serial,12*n,TILE_I64,false);
        v.set(w,4,enclosure,8*n,TILE_I64,false);
        v.set(w,5,mixed,4*n,TILE_I64,false);
        v.set(w,6,output,24*n,TILE_I32,false);
        v.args.shape[0]=n;v.args.shape[1]=leaves;v.args.shape[2]=buckets;
        v.threads=n;v.row_threads=1;
        v.map(w,{Kernel::Engram,n,292*n,768*n},{n,0,0,32,292},
              [op=*this](Worker&,Size i){op.entry(i);},[](Worker&){});
    }
    void summarize(tiles::Worker& w,tiles::Size base) const {
        using namespace tiles;
        const auto group=std::min<Size>(32,base);
        const bool input=base==leaves;
        Vectors v{};
        v.set(w,0,scopes,n,TILE_I16,true);
        v.set(w,1,tree,2*leaves,TILE_I64,false);
        v.args.shape[0]=n;v.args.shape[1]=base;v.args.shape[2]=input;
        v.threads=align(base,32);
        v.map(w,{Kernel::ScopeIndex,base,16*base+(input?2*n:0),base+(input?n:0)},
            {base/group,0,0,1,group*64},
            [=,op=*this](Worker&,Size j) {
                U64* p=op.tree;
                auto k=base+j*group;
                if(input) for(Size i=0;i<group;++i) {
                    auto first=(j*group+i)*32;
                    U64 m=0;
                    for(auto t=first;t<std::min(op.n,first+32);++t)
                        m|=U64(1)<<(op.scopes[t]&63);
                    p[k+i]=m;
                }
                for(auto size=group;size>1;size>>=1,k>>=1)
                    for(Size i=0;i<size;i+=2) p[(k+i)>>1]=p[k+i]|p[k+i+1];
            },[op=*this,base,group](Worker& q) {
                if(base==group) op.emit(q);
                else op.summarize(q,base/group);
            });
    }
};

static inline void engram_extract_into(EngramBatchKeys& out,
    std::span<const U16> ids,std::span<const U16> scopes,U64 num_buckets) {
  const size_t T = std::min(ids.size(), scopes.size());
  out.serial_keys.resize(T * kEngramSerialHeads);
  out.enclosure_keys.resize(T * kEngramEnclosureHeads);
  out.mixed_keys.resize(T * kEngramMixedHeads);
  out.buckets_24head.resize(T * kEngramTotalHeads);

  if(T) {
    auto& team=tiles::Team::local();
    tiles::Team::Scratch scratch(team);
    auto& lane=team.resume();
    const auto blocks=std::bit_ceil(tiles::ceil_div(T,32));
    EngramMap op{ids.data(),scopes.data(),T,blocks,lane.output.array<U64>(2*blocks),
                 num_buckets,out.serial_keys.data(),out.enclosure_keys.data(),
                 out.mixed_keys.data(),out.buckets_24head.data()};
    op.summarize(lane,blocks);
    team.finish();
  }
}

static inline EngramBatchKeys engram_extract_keys(
    std::span<const U16> ids,std::span<const U16> scopes,U64 num_buckets = 131072) {
  EngramBatchKeys out;
  engram_extract_into(out,ids,scopes,num_buckets);
  return out;
}

} // namespace cca
