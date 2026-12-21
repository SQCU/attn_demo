#pragma once
#include "enclosure_changes.h"
#include <memory>
#include <tuple>
#include <variant>

namespace enclosure {
struct Relation {
  List entries;
};
using Rows = std::shared_ptr<Relation>;
using Sections = std::vector<Rows>;
using Shape = std::vector<std::tuple<U,U,U,unsigned>>;
using Boundary = std::pair<U,U>; // section, exclusive byte offset

// Ordinary source strings and explicitly indexed byte fields have distinct
// types. Both use exactly the same sparse edits on the wire. An indexed
// field stays sparse across parsing, comparison, inheritance and replay.
using Indexed = std::pair<U,Rows>;
using Meta = std::variant<Bytes,Indexed>;
using Fields = std::vector<Meta>;
constexpr U indexed = U(1)<<63;

inline U extent(const Meta& f) {
  if (auto s=std::get_if<Bytes>(&f)) return s->size();
  const auto& [n,r]=std::get<Indexed>(f);
  if (n>=indexed || !r || (!r->entries.empty() && r->entries.back().site>=n))
    throw invalid_argument("invalid sparse header extent");
  return n|indexed;
}

inline const List& bindings(const Meta& f) {
  static const List empty;
  if (auto p=std::get_if<Indexed>(&f)) return p->second->entries;
  return empty;
}

inline Rows xor_fields(const List& before,const List& diff,U n) {
  auto result=std::make_shared<Relation>();
  auto i=before.begin(),j=diff.begin();
  while (i!=before.end() || j!=diff.end()) {
    const U site=std::min(i==before.end() ? n : i->site,j==diff.end() ? n : j->site);
    if (site>=n) break;
    I v=0;
    if (i!=before.end() && site==i->site) v=i++->value;
    if (j!=diff.end() && site==j->site) {
      if (!j->value || j->value < -128 || j->value>127)
        throw invalid_argument("header bindings must be nonzero signed octets");
      v^=j++->value;
    }
    if (v) result->entries.push_back({site,v});
    if (j!=diff.end() && j->site<=site) throw invalid_argument("duplicate metadata site");
  }
  return result;
}

struct Session : Cursor {
  using Cursor::Cursor;
  Fields base, fields;
  Sections rows;
  Shape shape;
  std::vector<Boundary> published;
  std::vector<Support> masks;
  Support changes;
  std::vector<Support> edits;
  std::array<U,5> header_counts{}; // fields, changed, octets, edits, resized
  U meta_end = 0, support_end = 0, complete_sections = 0, trace_limit = 0;
  bool closed = false, collect_values = true, trace_last = false;
  std::vector<std::tuple<U,U,U,U,I,U>> trace;

  // Only the generic field vector is inherited. The sender and receiver
  // agree on no source-specific tables or defaults.
  Flow envelope(bool first) {
    if (first) {
      for (auto b : std::array<uint8_t,3>{'C','L',2})
        if (co_await byte(b,"signature",octets) != b) throw invalid_argument("unknown closure wire version");
    }
    const U tag = co_await byte(!closed,"publication");
    if (tag>1) throw invalid_argument("unknown publication");
    closed = !tag;
    if (closed) co_return;
    within("header");
    const U count = co_await number(fields.size(),"count");
    if (!writing) fields = base;
    fields.resize(count);
    base.resize(count);
    if (writing) {
      for (size_t j=0;j<count;++j) {
        if (extent(fields[j])!=extent(base[j]) ||
            (fields[j].index() ? bindings(fields[j])!=bindings(base[j]) : fields[j]!=base[j]))
          changes.append(j);
      }
    }
    within("fields");
    co_await changes.transfer(*this,count);
    header_counts[0] = count;
    header_counts[1] = changes.size;
    edits.resize(changes.size);
    std::vector<Rows> updates(changes.size);
    size_t i=0;
    for (auto run : changes.runs) {
      for (U j=run.first;j<run.stop();++j) {
        auto& value=fields[j];
        const auto& inherited=base[j];
        within("edits",j);
        const U size = co_await number(extent(value),"extent");
        const U n = size & ~indexed;
        auto& update=updates[i];
        auto& delta=edits[i++];
        if (size&indexed) {
          if (writing) {
            update=xor_fields(bindings(inherited),bindings(value),n);
            for (auto e:update->entries) delta.append(e.site);
          } else {
            update=std::make_shared<Relation>();
            value=Indexed{n,update};
          }
        } else {
          const auto* prior=std::get_if<Bytes>(&inherited);
          if (writing) {
            const auto& s=std::get<Bytes>(value);
            for (U k=0;k<n;++k)
              if (s[k]!=(prior && k<prior->size() ? (*prior)[k] : 0)) delta.append(k);
          } else {
            if (!prior) value=Bytes{};
            std::get<Bytes>(value).resize(n);
          }
        }
        co_await delta.transfer(*this,n);
        if (size==extent(inherited) && !delta.size)
          throw invalid_argument("unchanged metadata field");
        header_counts[3] += delta.size;
        header_counts[4] += size!=extent(inherited);
      }
    }
    meta_end = octets;
    i=0;
    for (auto run : changes.runs) {
      for (U j=run.first;j<run.stop();++j) {
        auto& value=fields[j];
        const auto& inherited=base[j];
        auto& update=updates[i];
        const auto* prior=std::get_if<Bytes>(&inherited);
        auto* s=std::get_if<Bytes>(&value);
        size_t pos=0;
        within("header",j);
        for (auto span : edits[i++].runs) {
          for (U k=span.first;k<span.stop();++k) {
            const uint8_t before = prior && k<prior->size() ? (*prior)[k] : 0;
            uint8_t change = co_await byte(!writing ? 0 : s ? uint8_t((*s)[k])^before
                                                          : uint8_t(update->entries[pos++].value),"xor",k);
            if (!change) throw invalid_argument("redundant metadata octet");
            if (!writing) {
              if (s) (*s)[k]=char(change^before);
              else update->entries.push_back({k,int8_t(change)});
            }
          }
        }
        if (!s && !writing) {
          auto& [n,rows]=std::get<Indexed>(value);
          rows=xor_fields(bindings(inherited),update->entries,n);
        }
      }
    }
    for (const auto& f : fields) header_counts[2]+=extent(f)&~indexed;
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
    within("sections");
    co_await occupied.transfer(*this,shape.size());
    for (auto run : occupied.runs) {
      for (U j=run.first;j<run.stop();++j) {
        auto& mask=masks[j];
        if (writing) for (auto e : rows[j]->entries) mask.append(e.site);
        within("sites",j);
        co_await mask.transfer(*this,std::get<0>(shape[j]));
        if (!mask.size) throw invalid_argument("empty occupied section");
      }
    }

    // This offset is independent of all values, including their byte widths.
    support_end = octets;
    for (auto run : occupied.runs) {
      for (U j=run.first;j<run.stop();++j) {
        complete_sections = j;  // includes any intervening known omissions
        const auto [extent,p,m,encoding]=shape[j];
        const Alternatives alphabet{p,m};
        auto& list=rows[j]->entries;
        within("value",j);
        if (!writing && collect_values) list.reserve(std::min<U>(masks[j].size,65536));
        U i=0;
        for (auto span : masks[j].runs) {
          for (U site=span.first;site<span.stop();++site,++i) {
            const U begin=octets;
            I v=writing ? list[i].value : 0;
            if (encoding==2) {
              if (v < -128 || v>127) throw invalid_argument("invalid byte");
              v=int8_t(co_await byte(uint8_t(v),"octet",site));
              if (!v) throw invalid_argument("inherited octet");
            } else {
              // encoding 1 distinguishes an observed zero from an absent site.
              const bool observe_zero=encoding==1;
              U rank=writing && (!observe_zero || v) ? alphabet.index(v)+observe_zero : 0;
              const U last=observe_zero ? alphabet.size() : alphabet.size()-1;
              rank=last ? co_await number(rank,"rank",site) : 0;
              if (rank>last) throw invalid_argument("coefficient outside declared bounds");
              v=observe_zero && !rank ? 0 : alphabet.at(rank-observe_zero);
            }
            if (!writing && collect_values) list.push_back({site,v});
            if (trace_limit && (trace_last ? i+1==masks[j].size : i<trace_limit))
              trace.emplace_back(j,begin,octets,site,v,recent);
          }
        }
        published.emplace_back(j,octets);
      }
    }
    complete_sections=shape.size();
  }
};
} // namespace enclosure
