// clodtok dictionary fitting. Source acquisition stays outside this code.
// The only training examples are complete ccctok documents. A cut removes
// the adjacency edge in both the BPE seed and every subsequent DP pass.
#pragma once

#include "clodtok.h"
#include <numeric>
#include <queue>
#include <stdexcept>
#include <thread>

namespace cca::clodtok {
using Bytes = std::span<const U8>;
struct FitOptions {
  U8 method;
  U32 size, max_length;
  double overshoot;
  U32 iterations;
  double floor;
  U32 min_pair_freq, workers;
  U64 byte_limit;
};

struct Source {
  double weight;
  std::vector<Bytes> documents;
};

struct Sample {
  U32 offset, length;
  U16 source;
  U8 role;
  bool marked;
};

struct SourceStats {
  U64 documents = 0, wire_bytes = 0, atoms = 0, tokens = 0;
  U64 first = 0, end = 0;
  double weight = 0;
};

struct Corpus {
  std::vector<U8> atoms;
  std::vector<Sample> samples;
  std::vector<SourceStats> sources;
  std::array<U64, 9> wire_by_role{};

  Bytes interval(const Sample& s) const {
    return {atoms.data() + s.offset, s.length};
  }

  Corpus(std::span<const Source> input, const FitOptions& opt) {
    if (input.empty() || input.size() > UINT16_MAX)
      throw std::invalid_argument("expected one or more weighted training sources");
    clodtok::Scratch scratch;
    double weight_sum = 0;
    for (const Source& group : input) {
      const U16 source = U16(sources.size());
      SourceStats st;
      if (!std::isfinite(group.weight) || group.weight <= 0)
        throw std::invalid_argument("invalid clodtok source weight");
      st.first = samples.size();
      for (Bytes wire : group.documents) {
        if (wire.size() > opt.byte_limit - st.wire_bytes) break;
        Transducer reader(false);
        reader.feed(wire);
        const Forest f = std::move(reader).finish();
        if (!f.is_strict_valid()) throw std::invalid_argument("incomplete or malformed ccctok training document");
        U64 cursor = 0;
        for (const auto& s : f.spans) {
          if (!spelling_span(s)) continue;
          if (s.wire_lo != cursor) throw std::logic_error("ccctok interval partition");
          cursor = s.wire_hi;
          wire_by_role[s.kind] += s.wire_hi - s.wire_lo;
          spelling_intervals(f,s,opt.method,scratch,[&](Bytes bytes, bool marked) {
            if (bytes.size() >= UINT32_MAX - atoms.size())
              throw std::length_error("clodtok fit exceeds the 32-bit seed arena");
            samples.push_back({U32(atoms.size()), U32(bytes.size()), source, U8(s.kind), marked});
            atoms.insert(atoms.end(), bytes.begin(), bytes.end());
            st.atoms += bytes.size();
          });
        }
        if (cursor != wire.size()) throw std::logic_error("incomplete ccctok interval coverage");
        ++st.documents;
        st.wire_bytes += wire.size();
      }
      if (!st.atoms) throw std::invalid_argument("no complete document fits the source byte budget");
      st.end = samples.size();
      st.weight = group.weight;
      weight_sum += st.weight;
      sources.push_back(st);
    }
    if (!std::isfinite(weight_sum)) throw std::invalid_argument("nonfinite source weight sum");
    for (auto& group : sources) group.weight /= weight_sum;
  }
};

struct Piece {
  U8 bytes[kMaxPieceLen];
  U8 length;
  double score;
};

using Book = std::vector<Piece>;

static inline std::vector<U8> serialize(const Book& book, U8 method) {
  if (method > 4 || book.size() < 256 || book.size() > 65536)
    throw std::invalid_argument("invalid CCV1 book");
  const size_t n = book.size();
  std::vector<U8> out;
  std::atomic<bool> invalid{false};
  tiles::with_scratch([&](tiles::Team& team, tiles::Worker& w) {
    auto* off = w.output.array<tiles::Size>(n + 1);
    const tiles::Grid grid{n, 0, 0, std::max<size_t>(1, tiles::ceil_div(n, std::max<size_t>(1, team.size()) * 4)), sizeof(Piece)};
    tiles::map_tiles(w, grid, [&](tiles::Worker&, tiles::Size i) {
      const auto& p = book[i];
      if (!p.length || p.length > kMaxPieceLen || !std::isfinite(p.score) ||
          (i < 256 && (p.length != 1 || p.bytes[0] != U8(i))) || (i >= 256 && p.length == 1)) {
        invalid.store(true, std::memory_order_relaxed);
        off[i] = 0;
        return;
      }
      off[i] = 12 + p.length;
    }, [&](tiles::Worker& q) {
      if (invalid.load(std::memory_order_relaxed)) return;
      tiles::ranks(q, n, off, [&](tiles::Worker& lane, tiles::Size total) {
        out.resize(9 + total);
        std::memcpy(out.data(), "CCV1", 4);
        out[4] = method;
        store_le32(out.data() + 5, U32(n));
        tiles::map_tiles(lane, grid, [&](tiles::Worker&, tiles::Size i) {
          const auto& p = book[i];
          const size_t base = 9 + off[i];
          store_le32(out.data() + base, p.length);
          std::memcpy(out.data() + base + 4, &p.score, 8);
          std::memcpy(out.data() + base + 12, p.bytes, p.length);
        }, [](tiles::Worker&) {});
      });
    });
  });
  if (invalid.load(std::memory_order_relaxed))
    throw std::invalid_argument("invalid CCV1 entry");
  return out;
}

// Per-source counts are integers. Balance the token distributions once,
// in source order, independently of parallel traversal and merge order.
struct Counts {
  size_t width;
  std::vector<U64> bins;
  Counts(size_t n, size_t groups): width(n), bins(n*groups) {}
  U64* row(size_t s) { return bins.data()+s*width; }

  void reduce_from(const Counts& local, size_t lanes, size_t g, tiles::Team& team) {
    auto* dst = row(g);
    tiles::Team::Scratch scratch(team);
    auto& w = team.resume();
    const tiles::Grid vgrid{width, 0, 0, std::max<size_t>(1, tiles::ceil_div(width, std::max<size_t>(1, lanes) * 4)), 64};
    tiles::map_tiles(w, vgrid, [&](tiles::Worker&, tiles::Size i) {
      U64 sum = 0;
      for (size_t l = 0; l < lanes; ++l) sum += local.bins[l * width + i];
      dst[i] = sum;
    }, [](tiles::Worker&) {});
    team.finish();
  }
  void score(Book& book, const Corpus& c, double floor, tiles::Team& team) {
    const size_t V = book.size(), G = c.sources.size();
    std::vector<double> inv_totals(G, 0.0);
    for (size_t g = 0; g < G; ++g) {
      const auto* histogram = row(g);
      const U64 total = std::accumulate(histogram, histogram + V, U64(0));
      inv_totals[g] = c.sources[g].weight / double(total);
    }
    tiles::Team::Scratch scratch(team);
    auto& w = team.resume();
    const tiles::Grid grid{V, 0, 0, std::max<size_t>(1, tiles::ceil_div(V, std::max<size_t>(1, team.size()) * 4)), 64};
    tiles::map_tiles(w, grid, [&](tiles::Worker&, tiles::Size i) {
      double m = 0.0;
      for (size_t g = 0; g < G; ++g) m += inv_totals[g] * double(row(g)[i]);
      book[i].score = std::log(m > 0 ? m : floor);
    }, [](tiles::Worker&) {});
    team.finish();
  }
};

// Intrusive occurrence lists. Updating a merge touches at most three old
// edges and two new ones. Every new edge has the newest piece at one end,
// so two direct tables suffice to intern it. No V by V table is needed.
class Seed {
  static constexpr U32 none = UINT32_MAX;
  struct Node {
    U32 left, right, prev, next, pair;
    U16 id, source;
  };
  struct Pair {
    U32 key = 0, first = none, revision = 0;
    bool dirty = false;
  };
  struct Candidate {
    double mass;
    U32 key, pair, revision;
    bool operator<(const Candidate& b) const noexcept {
      return mass != b.mass ? mass < b.mass : key > b.key;
    }
  };
  const Corpus& c;
  const FitOptions& opt;
  const size_t groups;
  Book book;
  std::vector<Node> row;
  std::vector<Pair> pairs;
  std::vector<U32> counts, dirty, occurrences, left_slot, right_slot;
  std::vector<double> weights;
  std::priority_queue<Candidate> queue;

  void touch(U32 p) {
    if (!pairs[p].dirty) {
      pairs[p].dirty = true;
      dirty.push_back(p);
    }
  }

  void publish() {
    for (const U32 p : dirty) {
      Pair& pair = pairs[p];
      pair.dirty = false;
      ++pair.revision;
      if (pair.first == none) continue;
      U64 n = 0;
      double mass = 0;
      for (size_t g=0; g<groups; ++g) {
        const auto k = counts[size_t(p)*groups+g];
        n += k;
        mass += weights[g] * double(k);
      }
      if (n >= opt.min_pair_freq)
        queue.push({mass,pair.key,p,pair.revision});
    }
    dirty.clear();
  }

  void link(U32 pos) {
    if (pos == none || row[pos].right == none) return;
    Node& x = row[pos];
    const U32 a = x.id, b = row[x.right].id;
    if (book[a].length + book[b].length > opt.max_length) return;
    const U32 key = (a<<16) | b;
    U32 p;
    if (a < 256 && b < 256) {
      p = (a<<8) | b;
      pairs[p].key = key;
    } else {
      U32& slot = a >= b ? left_slot[b] : right_slot[a];
      if (slot == none || pairs[slot].key != key) {
        slot = U32(pairs.size());
        pairs.push_back({key});
        counts.resize(counts.size()+groups);
      }
      p = slot;
    }
    x.pair = p;
    x.prev = none;
    x.next = pairs[p].first;
    if (x.next != none) row[x.next].prev = pos;
    pairs[p].first = pos;
    ++counts[size_t(p)*groups+x.source];
    touch(p);
  }

  void unlink(U32 pos) {
    if (pos == none || row[pos].pair == none) return;
    Node& x = row[pos];
    const U32 p = x.pair;
    if (x.prev == none) pairs[p].first = x.next;
    else row[x.prev].next = x.next;
    if (x.next != none) row[x.next].prev = x.prev;
    --counts[size_t(p)*groups+x.source];
    x.pair = none;
    touch(p);
  }

  void merge(const Candidate best) {
    const U32 a = best.key>>16, b = best.key&65535;
    const U16 id = U16(book.size());
    Piece w{};
    w.length = U8(book[a].length + book[b].length);
    std::memcpy(w.bytes,book[a].bytes,book[a].length);
    std::memcpy(w.bytes+book[a].length,book[b].bytes,book[b].length);
    book.push_back(w);

    occurrences.clear();
    for (U32 k = pairs[best.pair].first; k != none; k = row[k].next) occurrences.push_back(k);
    // Only aa can overlap itself. The leftmost non-overlapping convention
    // is independent of the order in which adjacent lists were spliced.
    if (a == b) std::sort(occurrences.begin(),occurrences.end());
    for (const U32 k : occurrences) {
      Node& x = row[k];
      if (x.pair != best.pair) continue;
      const U32 victim = x.right;
      unlink(x.left);
      unlink(k);
      unlink(victim);
      x.id = id;
      x.right = row[victim].right;
      if (x.right != none) row[x.right].left = k;
      row[victim].right = row[victim].left = none;
      link(x.left);
      link(k);
    }
    publish();
  }

public:
  Seed(const Corpus& corpus, const FitOptions& options, U32 capacity)
    : c(corpus), opt(options), groups(c.sources.size()), book(256),
      row(c.atoms.size()), pairs(65536), counts(65536*groups),
      left_slot(capacity,none), right_slot(capacity,none) {
    book.reserve(capacity);
    for (U32 i=0; i<256; ++i) {
      book[i].length = 1;
      book[i].bytes[0] = U8(i);
    }
    for (const auto& source : c.sources)
      weights.push_back(source.weight / double(source.atoms));
    for (const Sample& s : c.samples) {
      const U32 end = s.offset+s.length;
      for (U32 i=s.offset; i<end; ++i) {
        row[i] = {i == s.offset ? none : i-1, i+1 == end ? none : i+1,
                  none,none,none,c.atoms[i],s.source};
        if (i > s.offset) link(i-1);
      }
    }
    publish();
    while (book.size() < capacity && !queue.empty()) {
      const Candidate best = queue.top();
      queue.pop();
      if (pairs[best.pair].revision == best.revision) merge(best);
    }
  }

  Book finish(tiles::Team& team, bool score_seed) && {
    if (!score_seed) return std::move(book);
    const size_t V = book.size(), lanes = team.size();
    Counts result(V, groups);
    Counts local(V, lanes);
    for (size_t g = 0; g < groups; ++g) {
      const auto& source = c.sources[g];
      const size_t n = source.end - source.first;
      if (!n) continue;
      std::fill(local.bins.begin(), local.bins.end(), 0);
      {
        tiles::Team::Scratch scratch(team);
        auto& w = team.resume();
        const tiles::Grid grid{n, 0, 0, std::max<size_t>(1, tiles::ceil_div(n, lanes * 4)), 64};
        tiles::map_tiles(w, grid, [&](tiles::Worker& lane, tiles::Size idx) {
          const Sample& s = c.samples[source.first + idx];
          U64* histogram = local.row(lane.id);
          for (U32 k = s.offset; k != none; k = row[k].right) ++histogram[row[k].id];
        }, [](tiles::Worker&) {});
        team.finish();
      }
      result.reduce_from(local, lanes, g, team);
    }
    result.score(book, c, opt.floor, team);
    return std::move(book);
  }
};

struct RoleStats {
  U64 atoms = 0, intervals = 0, ids = 0, compounds = 0, marker_compounds = 0;
  void add(const RoleStats& s) {
    atoms += s.atoms;
    intervals += s.intervals;
    ids += s.ids;
    compounds += s.compounds;
    marker_compounds += s.marker_compounds;
  }
};

struct FitResult {
  std::vector<U8> ccv;
  U32 seed_size = 0;
  std::vector<SourceStats> sources;
  std::array<U64, 9> wire_by_role{};
  std::array<RoleStats, 9> by_role{};
  U32 unique_controls = 0, shared_controls = 0;
};

static inline void recount(Corpus& c, const FitOptions& opt, Book& book, FitResult* report,tiles::Team& team) {
  Vocab vocab;
  if (!vocab.load_entries(opt.method, U32(book.size()), [&](U32 i, std::span<const U8>& bytes, U64& bits) {
    const auto& p = book[i];
    bytes = {p.bytes, p.length};
    std::memcpy(&bits, &p.score, sizeof(bits));
    return true;
  })) throw std::logic_error("unreadable clodtok seed");
  const size_t n = c.sources.size();
  Counts counts(book.size(),n);
  const size_t lanes=team.size();
  Counts local(book.size(),lanes);
  std::vector<std::array<RoleStats,9>> stats(lanes);
  std::vector<U16> roles(report?lanes*book.size():0);
  // Count the production views directly. Each worker owns one histogram.
  // A refill is a physical cache boundary and never divides a spelling.
  std::vector<clodtok::Interval> pieces;
  const auto budget=tiles::hardware().share*lanes;
  for(size_t g=0;g<n;++g) {
    auto& source=c.sources[g];
    std::fill(local.bins.begin(),local.bins.end(),0);
    for(size_t j=source.first;j<source.end;) {
      pieces.clear();
      size_t bytes=0;
      do {
        auto s=c.interval(c.samples[j]);
        pieces.push_back({s,j++});
        bytes+=s.size()+sizeof(clodtok::Interval);
      } while(j<source.end && bytes<budget);
      clodtok::assign(vocab,pieces,0,[](size_t)->U16*{return nullptr;},[&](tiles::Worker& lane,std::span<clodtok::Interval> span) {
        auto* histogram=local.row(lane.id);
        for(const auto& p:span) {
          const auto& s=c.samples[p.role];
          auto& r=stats[lane.id][s.role];
          r.atoms+=s.length;++r.intervals;r.ids+=p.count;
          p.emit([&](auto view) {
            for(U16 id:view.items) {
              ++histogram[id];
              if(!report || id<256) continue;
              ++r.compounds;
              roles[lane.id*book.size()+id]|=U16(1u<<s.role);
              if(s.marked) {
                const auto word=vocab.word(id);
                r.marker_compounds+=std::any_of(word.begin(),word.end(),[](U8 b) {
                  return kLandBow<=b && b<=kLandCaps;
                });
              }
            }
          });
        }
      },team);
    }
    counts.reduce_from(local, lanes, g, team);
    source.tokens = std::accumulate(counts.row(g), counts.row(g) + book.size(), U64(0));
  }
  if (!report) {
    counts.score(book,c,opt.floor,team);
    return;
  }
  for (const auto& r : stats)
    for (size_t k=0; k<r.size(); ++k) report->by_role[k].add(r[k]);
  constexpr unsigned values = 1u<<SPAN_VALUES;
  std::atomic<U32> uniq{0}, shared{0};
  {
    tiles::Team::Scratch scratch(team);
    auto& w=team.resume();
    const size_t span=book.size()-256;
    const tiles::Grid grid{span,0,0,std::max<size_t>(1,tiles::ceil_div(span,std::max<size_t>(1,lanes)*4)),64};
    tiles::map_tiles(w,grid,[&](tiles::Worker&,tiles::Size idx){
      const size_t id=idx+256;
      U16 kinds=0;
      for(size_t g=0;g<lanes;++g) kinds|=roles[g*book.size()+id];
      if(kinds & ~values) {
        uniq.fetch_add(1,std::memory_order_relaxed);
        if(kinds & values) shared.fetch_add(1,std::memory_order_relaxed);
      }
    },[](tiles::Worker&){});
    team.finish();
  }
  report->unique_controls += uniq.load(std::memory_order_relaxed);
  report->shared_controls += shared.load(std::memory_order_relaxed);
  report->ccv = serialize(book, opt.method);
  report->sources = c.sources;
  report->wire_by_role = c.wire_by_role;
}

// BPE is only the candidate generator. Each hard-EM iteration solves
// (minimum positions, maximum score, deterministic tie) again from atoms.
// Prune once. The last pass measures the frozen book without refitting it.
static inline FitResult fit(std::span<const Source> sources, const FitOptions& opt) {
  if ((opt.method != 2 && !marks_text(opt.method)) ||
      opt.size < 256 || opt.size > 65536 || !opt.max_length || opt.max_length > kMaxPieceLen ||
      !std::isfinite(opt.overshoot) || opt.overshoot < 1.0 ||
      !(opt.floor > 0 && opt.floor < 1) || !opt.min_pair_freq || !opt.workers)
    throw std::invalid_argument("invalid clodtok fit configuration");
  Corpus data(sources,opt);
  const U32 target = U32(std::min(65536.,std::ceil(opt.size*opt.overshoot)));
  tiles::Team team(opt.workers);
  Book book = Seed(data,opt,target).finish(team, opt.iterations == 0);
  FitResult result;
  result.seed_size = U32(book.size());
  for (U32 i=0; i<opt.iterations; ++i) recount(data,opt,book,nullptr,team);
  if (book.size() > opt.size) {
    std::vector<U32> order(book.size()-256);
    std::iota(order.begin(),order.end(),256u);
    std::stable_sort(order.begin(),order.end(),[&](U32 a,U32 b){return book[a].score>book[b].score;});
    order.resize(opt.size-256);
    std::sort(order.begin(),order.end());
    size_t dst = 256;
    for (const U32 id : order) book[dst++] = book[id];
    book.resize(opt.size);
  }
  recount(data,opt,book,&result,team);
  return result;
}
} // namespace cca::clodtok
