#pragma once
#include "enclosure_fields.h"

// Observation only. Use the ordinary section reader and its existing event
// trace. Join the two sorted cursors with at most one feed of trace per side.
namespace enclosure {
using Tokens = std::span<const uint8_t>;
using Mark = std::tuple<U,U,U,U,I>;

struct Visits {
  Session io{false,false};
  Tokens ids;
  size_t offset, index = 0;

  Visits(const Session& chart, Tokens tape, size_t start) : ids(tape), offset(start) {
    io.shape = chart.shape;
    io.version = chart.version;
    io.staged = chart.staged;
    io.octets = start;
    io.collect_values = false;
    io.trace_limit = UINT64_MAX;
    io.run(io.body());
  }
  bool next(Mark& mark) {
    while (index == io.trace.size()) {
      if (io.ready()) return false;
      if (offset == ids.size()) throw invalid_argument("incomplete coefficient body");
      io.trace.clear();
      index = 0;
      offset += io.read(ids.subspan(offset,std::min<size_t>(4096,ids.size()-offset)));
    }
    const auto& [section,start,end,site,value,recent] = io.trace[index++];
    mark = {section,start,end,site,value};
    return true;
  }
};

// Both sides have the same published layout, section order and header
// length. A section/site pair therefore resolves the identical typed role.
// Each window is measured at the last digit of a committed choice. No byte
// from the next question is read into that choice's key.
struct Neighborhoods {
  // left, right, common, in prefix, same value, same spelling, same final
  // digit, serial 2/3/4, mixed (parent, lag 2, final), serial 3 before.
  using Counts = std::array<U,12>;
  using Example = std::tuple<Mark,Mark>;
  std::vector<Counts> counts;
  std::vector<Example> examples;
  size_t prefix;

  Neighborhoods(const Session& chart, Tokens a, Tokens b, size_t header, bool shared_history)
      : counts(chart.shape.size()), prefix(std::ranges::mismatch(a,b).in1-a.begin()) {
    if (prefix < header) throw invalid_argument("coefficient comparison needs the same header");
    Visits left(chart,a,header), right(chart,b,header);
    Mark x{},y{};
    bool l=left.next(x), r=right.next(y);
    bool gap_example=false, suffix_example=false, recovery_example=false;
    while (l || r) {
      auto [s,i,j,u,v] = x;
      auto [t,k,m,w,z] = y;
      if (!r || (l && std::tie(s,u)<std::tie(t,w))) {
        ++counts[s][0];
        l=left.next(x);
      } else if (!l || std::tie(t,w)<std::tie(s,u)) {
        ++counts[t][1];
        r=right.next(y);
      } else {
        auto& [n1,n2,both,initial,value,spelling,last,s2,s3,s4,mixed,before] = counts[s];
        ++n1; ++n2; ++both;
        const bool in_prefix = shared_history && j==m && j<=prefix;
        initial += in_prefix;
        value += v==z;
        // Empty spans are forced choices. There is no lookup step for one.
        if (i<j && k<m) {
          const bool identical = j-i==m-k && std::equal(a.begin()+i,a.begin()+j,b.begin()+k);
          spelling += identical;
          const bool same = a[j-1]==b[m-1];
          last += same;
          const size_t n=std::min(j,m);
          const bool two = same && n>=2 && a[j-2]==b[m-2];
          const bool lag2 = n>=3 && a[j-3]==b[m-3];
          const bool three = two && lag2;
          s2 += two;
          s3 += three;
          s4 += three && n>=4 && a[j-4]==b[m-4];
          mixed += same && lag2;
          before += std::min(i,k)>=3 && std::equal(a.begin()+i-3,a.begin()+i,b.begin()+k-3);
          if (!in_prefix && v==z) {
            bool& observed = !identical ? gap_example : (!three ? suffix_example : recovery_example);
            if (!observed) {
              examples.emplace_back(x,y);
              observed=true;
            }
          }
        }
        l=left.next(x);
        r=right.next(y);
      }
    }
    if (left.offset!=a.size() || right.offset!=b.size())
      throw invalid_argument("trailing bytes after coefficient section list");
  }
};
} // namespace enclosure
