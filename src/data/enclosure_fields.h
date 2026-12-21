#pragma once
#include "enclosure_changes.h"
#include <memory>
#include <tuple>

namespace enclosure {
struct Relation {
  List entries;
};
using Rows = std::shared_ptr<Relation>;
using Sections = std::vector<Rows>;
using Shape = std::vector<std::tuple<U,U,U,unsigned>>;
using Boundary = std::pair<U,U>; // section, exclusive byte offset

struct Session : Cursor {
  using Cursor::Cursor;
  Headers base, fields;
  Sections rows;
  Shape shape;
  std::vector<Boundary> published;
  std::vector<Support> masks;
  std::array<U,5> header_counts{}; // fields, changed, octets, edits, resized
  U meta_end = 0, support_end = 0, trace_limit = 0;
  bool closed = false, collect_values = true, trace_last = false;
  std::vector<std::tuple<U,U,U,U,I,U>> trace;

  // Only the generic field vector is inherited. The sender and receiver
  // agree on no source-specific tables or defaults.
  Flow envelope(bool first) {
    if (first) {
      for (auto b : std::array<uint8_t,3>{'C','L',1})
        if (co_await byte(b) != b) throw invalid_argument("unknown closure wire version");
    }
    const U tag = co_await byte(!closed);
    if (tag>1) throw invalid_argument("unknown publication");
    closed = !tag;
    if (closed) co_return;
    const U count = co_await number(fields.size());
    if (!writing) fields = base;
    fields.resize(count);
    base.resize(count);
    Support changes;
    if (writing)
      for (size_t j=0;j<count;++j)
        if (fields[j]!=base[j]) changes.append(j);
    co_await changes.transfer(*this,count);
    header_counts[0] = count;
    header_counts[1] = changes.size;
    std::vector<Support> edits(changes.size);
    size_t i=0;
    for (auto run : changes.runs) {
      for (U j=run.first;j<run.stop();++j) {
        auto& value=fields[j];
        const auto& inherited=base[j];
        const U n = co_await number(value.size());
        auto& delta=edits[i++];
        if (writing) {
          for (U k=0;k<n;++k)
            if (value[k]!=(k<inherited.size() ? inherited[k] : 0)) delta.append(k);
        } else value.resize(n);
        co_await delta.transfer(*this,n);
        if (n==inherited.size() && !delta.size)
          throw invalid_argument("unchanged metadata field");
        header_counts[3] += delta.size;
        header_counts[4] += n!=inherited.size();
      }
    }
    meta_end = octets;
    i=0;
    for (auto run : changes.runs) {
      for (U j=run.first;j<run.stop();++j) {
        auto& value=fields[j];
        const auto& inherited=base[j];
        for (auto span : edits[i++].runs) {
          for (U k=span.first;k<span.stop();++k) {
            uint8_t before = k<inherited.size() ? inherited[k] : 0;
            uint8_t change = co_await byte(uint8_t(value[k])^before);
            if (!change) throw invalid_argument("redundant metadata octet");
            if (!writing) value[k]=char(change^before);
          }
        }
      }
    }
    for (const auto& f : fields) header_counts[2]+=f.size();
    base.clear();
  }

  Flow body() {
    Support occupied;
    masks.resize(shape.size());
    if (writing) {
      if (rows.size()!=shape.size()) throw invalid_argument("section count");
      for (U j=0;j<rows.size();++j)
        if (!rows[j]->entries.empty()) occupied.append(j);
    } else {
      for (size_t j=0;j<shape.size();++j) rows.push_back(std::make_shared<Relation>());
    }
    co_await occupied.transfer(*this,shape.size());
    for (auto run : occupied.runs) {
      for (U j=run.first;j<run.stop();++j) {
        auto& mask=masks[j];
        if (writing) for (auto e : rows[j]->entries) mask.append(e.site);
        co_await mask.transfer(*this,std::get<0>(shape[j]));
        if (!mask.size) throw invalid_argument("empty occupied section");
      }
    }

    // This offset is independent of all values, including their byte widths.
    support_end = octets;
    for (auto run : occupied.runs) {
      for (U j=run.first;j<run.stop();++j) {
        const auto [extent,p,m,encoding]=shape[j];
        const Alternatives alphabet{p,m};
        auto& list=rows[j]->entries;
        if (!writing && collect_values) list.reserve(std::min<U>(masks[j].size,65536));
        const size_t section_begin=trace.size();
        U i=0;
        for (auto span : masks[j].runs) {
          for (U site=span.first;site<span.stop();++site,++i) {
            const U begin=octets;
            I v=writing ? list[i].value : 0;
            if (encoding==2) {
              if (v < -128 || v>127) throw invalid_argument("invalid byte");
              v=int8_t(co_await byte(uint8_t(v)));
              if (!v) throw invalid_argument("inherited octet");
            } else {
              // encoding 1 distinguishes an observed zero from an absent site.
              const bool observe_zero=encoding==1;
              U rank=writing && (!observe_zero || v) ? alphabet.index(v)+observe_zero : 0;
              const U last=observe_zero ? alphabet.size() : alphabet.size()-1;
              rank=last ? co_await number(rank) : 0;
              if (rank>last) throw invalid_argument("coefficient outside declared bounds");
              v=observe_zero && !rank ? 0 : alphabet.at(rank-observe_zero);
            }
            if (!writing && collect_values) list.push_back({site,v});
            if (trace_limit && (trace_last ? i+1==masks[j].size :
                                trace.size()-section_begin<trace_limit))
              trace.emplace_back(j,begin,octets,site,v,recent);
          }
        }
        published.emplace_back(j,octets);
      }
    }
  }
};
} // namespace enclosure
