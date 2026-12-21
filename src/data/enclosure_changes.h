#pragma once
#include "enclosure_cursor.h"

namespace enclosure {
struct Entry {
  U site;
  I value;
  bool operator==(const Entry&) const = default;
};
using List = std::vector<Entry>;

struct Alternatives {
  U positive, negative;
  U size() const { return positive+negative; }
  U index(I v) const {
    if (v == 0 || (v > 0 ? U(v) > positive : -U(v) > negative))
      throw invalid_argument("value is inherited or outside the alphabet");
    const U k = (v > 0 ? U(v) : -U(v))-1;
    return v > 0 ? k+std::min(k,negative) : k+std::min(k+1,positive);
  }
  I at(U rank) const {
    const U half = std::min(positive,negative);
    if (rank < 2*half) return (rank&1 ? -1 : 1)*I(1+rank/2);
    return positive > negative ? I(rank-half+1) : -I(rank-half)-1;
  }
};

// A dyadic interval for a large gap or magnitude. The last interval
// contains exactly the remaining possibilities. No padding alternatives.
inline Flow tail(Cursor& io, Role role, U count, U& value) {
  U lower = 0;
  if (count > 256) {
    U k = co_await io.ask(role,std::bit_width(count),std::bit_width(value+1)-1);
    U span = U(1)<<k;
    lower = span-1;
    count = std::min(span,count-lower);
  }
  value = lower + (co_await io.ask(role,count,io.writing ? value-lower : 0));
}

struct Flat {};

// One changes loop for a set of paths, metadata records, byte differences,
// or signed coefficients. The output entries are the only occupied sites.
// With a nested body, the entry opens that body before advancing the cursor.
template<class Body = Flat>
Flow changes(Cursor& io, Role role, U limit, Alternatives alternatives,
             List& live, bool required = false, Body enter = {}) {
  const U weight = alternatives.size();
  const bool store = io.writing || role!=Value || io.collect_values;
  U i = 0, j = 0;
  U last_start = 0, last_stop = 0, last_recent = 0;
  while (i < limit && weight) {
    const U first_digit = io.id_count;
    const U remaining = limit-i;
    const bool optional = j || !required;
    const bool present = io.writing && j < live.size();
    if (io.writing && !optional && !present)
      throw invalid_argument("an opened scope needs a change");
    U gap = 0, alt = 0;
    if (present) {
      gap = live[j].site-i;
      if (gap >= remaining) throw invalid_argument("non-increasing or out-of-range site");
      alt = alternatives.index(live[j].value);
    }
    // Within one digit, 1 + gap*weight + alternative is the paper rank.
    // Larger rectangles first distinguish nearby sites and small alternatives.
    // Their two final classes cover the tails. The tails have exact inverses.
    const bool direct = remaining <= (256-U(optional))/weight;
    const U g = direct ? remaining : std::min<U>(remaining,16);
    const U w = direct ? weight : std::min<U>(weight,15);
    U rank = co_await io.ask(role,U(optional)+g*w,
        present ? U(optional)+std::min(gap,g-1)*w+std::min(alt,w-1) : 0);
    if (optional && !rank) break;
    rank -= U(optional);
    const U row = rank/w, col = rank%w;
    if (row+1 == g && remaining > g) {
      if (present) gap -= row;
      co_await tail(io,role,remaining-row,gap);
      gap += row;
    } else gap = row;
    if (col+1 == w && weight > w) {
      if (present) alt -= col;
      co_await tail(io,role,weight-col,alt);
      alt += col;
    } else alt = col;
    Entry event{i+gap,alternatives.at(alt)};
    if (role == Value && j < io.trace_limit)
      io.trace.emplace_back(io.section,first_digit,io.id_count,event.site,event.value,io.recent);
    if (role == Value && io.trace_last) {
      last_start = first_digit;
      last_stop = io.id_count;
      last_recent = io.recent;
    }
    if (!io.writing && store) live.push_back(event);
    if constexpr (!std::is_same_v<Body,Flat>) co_await enter(event);
    i = event.site+1;
    ++j;
  }
  if ((required && !j) || (store && j != live.size()))
    throw invalid_argument("unused or contradictory source facts");
  // The optional seal is outside this span. The last occupied value
  // may be separated from it by an arbitrarily long inherited suffix.
  if (role == Value && io.trace_last && j > io.trace_limit)
    io.trace.emplace_back(io.section,last_start,last_stop,live.back().site,live.back().value,last_recent);
}

inline Flow override_field(Cursor& io, const Bytes& inherited, Bytes& field, U max_size) {
  const U old = inherited.size();
  U n = io.writing ? field.size() : 0;
  if (io.writing && (max_size ? n > max_size : n != old))
    throw invalid_argument("metadata field size outside its schema");
  bool resized = max_size && (!old || (co_await io.ask(Layout,2,n != old)));
  if (resized) {
    // Exclude the existing size. An empty inherited field must become nonempty.
    if (io.writing) n -= n > old;
    co_await tail(io,Layout,max_size,n);
    n += n >= old;
  } else n = old;

  List delta;
  if (io.writing) {
    for (U j = 0; j < n; ++j) {
      uint8_t d = uint8_t(field[j]-(j < old ? inherited[j] : 0));
      if (d) delta.push_back({j,int8_t(d)});
    }
  }
  co_await changes(io,Layout,n,{127,128},delta,!resized);
  io.header_counts[3] += delta.size();
  io.header_counts[4] += resized;
  if (!io.writing) {
    field = inherited;
    field.resize(n);
    for (auto [j,d] : delta) field[j] = char(uint8_t(field[j]+d));
  }
}

inline Flow metadata(Cursor& io, const Headers& inherited,
                     const std::vector<U>& limits, Headers& fields) {
  List edits;
  if (io.writing) {
    if (fields.size() != inherited.size())
      throw invalid_argument("header contradicts the selected layout");
    for (U j = 0; j < fields.size(); ++j) {
      if (fields[j] != inherited[j]) edits.push_back({j,1});
    }
  } else fields = inherited;
  auto enter = [&](Entry e) {
    return override_field(io,inherited[e.site],fields[e.site],limits.at(e.site));
  };
  co_await changes(io,Route,inherited.size(),{1,0},edits,false,enter);
  io.header_counts[0] += fields.size();
  io.header_counts[1] += edits.size();
  for (const auto& f : fields) io.header_counts[2] += f.size();
}

inline Flow literal(Cursor& io, U count, Bytes& text) {
  for (U i = 0; i < count; ++i) {
    U b = co_await io.ask(Text,256,io.writing ? uint8_t(text.at(i)) : 0);
    if (!io.writing) text.push_back(char(b));
  }
}
}  // namespace enclosure
