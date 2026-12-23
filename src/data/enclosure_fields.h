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
using Shape = std::vector<std::tuple<U,U,U,unsigned,U>>; // N, +, -, scalar, joint depth
using Boundary = std::pair<U,U>; // section, exclusive byte offset
using Stage = std::array<U,5>; // first, stop, start, support end, end (zero while pending)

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

// A sealed device projection supplies two byte fragments per 32 occupied
// sites. The regular stage traversal still owns the count, every boundary,
// and the order in which the two fragments become visible.
struct PreparedField {
  const uint32_t* tags=nullptr;
  const char* heads=nullptr;
  const char* ranks=nullptr;
  template<bool values>
  void write(Cursor& io,const List& list,U extent) const {
    auto& w=io.wire;
    const auto start=w.size();
    size_t at=start;
    const size_t groups=(list.size()+31)/32;
    for (size_t j=0;j<groups;++j) {
      auto tag=tags[j];
      if constexpr (!values) {
        if (tag>>22) throw invalid_argument("invalid occupied site or value");
        if (tag>>16) {
          if (w.size()-at<32*20) w.resize(at+16384);
          Support::emit_heads(list,extent,j*32,std::min(list.size(),(j+1)*32),io,
                              [&](uint8_t x){w[at++]=char(x);});
          continue;
        }
      }
      // Device rows have a multiple of sixteen bytes of owned storage.
      // Carry the short final store into scratch space. Only the length
      // from the prefix sum publishes bytes or advances the cursor.
      const auto n=(tag>>(values ? 8 : 0))&255;
      if (!n) continue;
      constexpr unsigned span=values ? 160 : 64;
      if (w.size()-at<span) w.resize(at+16384);
      auto src=(values ? ranks : heads)+j*span;
      for (unsigned k=0;k<n;k+=16) std::memcpy(w.data()+at+k,src+k,16);
      at+=n;
    }
    io.emitted(start,at);
  }
};

struct PreparedBody {
  std::vector<PreparedField> columns;
  virtual void ready()=0;
};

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
  Storage fragment_owner;
  Fields base, fields;
  Sections rows;
  Shape shape;
  std::vector<Boundary> published;
  // An octet column already owns these exact CL3 bytes. The retained
  // writer can splice that immutable storage into its logical string.
  // Only callers asking for a flat wire need to concatenate the spans.
  std::vector<std::pair<U,std::shared_ptr<const Octets>>> splices;
  std::vector<Stage> stages;
  std::vector<Support> masks;
  Support changes;
  std::vector<Support> edits;
  std::array<U,5> header_counts{}; // fields, changed, octets, edits, resized
  U meta_end = 0, known_sections = 0, complete_sections = 0, trace_limit = 0;
  bool staged = true, closed = false, collect_values = true, trace_last = false;
  std::vector<std::tuple<U,U,U,U,I,U>> trace;

  // All committed value intervals, including zero-byte entailed values.
  // Markers in published reset the position after each support stage.
  template<class Visit>
  void value_spans(Visit visit) const {
    U start=0;
    for (auto [j,end] : published) {
      if (j<shape.size()) visit(j,start,end);
      start=end;
    }
  }

  // One ordered traversal for a writer, a retaining reader, or an
  // unretained reader supplied with the immutable expanded spelling.
  template<class Visit>
  void fragments(std::string_view bytes,Visit visit) const {
    size_t at=0,offset=0;
    auto leaf=splices.begin();
    auto stored=[&](U j,U end) {
      if (end<offset || end-offset>bytes.size()-at)
        throw invalid_argument("incomplete retained spelling");
      if (end!=offset) visit(j,offset,bytes.substr(at,end-offset));
      at+=end-offset;
      offset=end;
    };
    value_spans([&](U j,U a,U b) {
      stored(none,a);
      if (leaf==splices.end() || leaf->first!=j) stored(j,b);
      else {
        visit(j,offset,leaf->second->body());
        offset=b;
        ++leaf;
      }
    });
    stored(none,octets);
    if (at!=bytes.size() || leaf!=splices.end())
      throw invalid_argument("unplaced retained spelling");
  }

  // Only the generic field vector is inherited. The sender and receiver
  // agree on no source-specific tables or defaults.
  Flow envelope(bool first, bool can_close) {
    if (first) {
      for (auto b : std::array<uint8_t,2>{'C','L'})
        co_await byte(b,"signature",{b,b},octets);
      version = co_await byte(3,"signature",{2,3},octets);
    }
    const U tag = co_await byte(closed ? 0 : staged ? 2 : 1,"publication",
                                {U(!can_close),version-1});
    closed = !tag;
    staged = tag==2;
    if (closed) co_return;
    within("header");
    const U count = co_await number(fields.size(),"count",{4,UINT64_MAX});
    if (effects) {
      effects->allowance.take(count,2*sizeof(Meta)+sizeof(Support)+sizeof(Rows));
      for (const auto& f:base)
        if (auto p=std::get_if<Bytes>(&f)) effects->allowance.take(p->size());
    }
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
        const U old=extent(inherited);
        const U minimum=old==0 || j==1 || j==2;
        const U size = co_await number(extent(value),"extent",{minimum,j<4 ? indexed-1 : UINT64_MAX});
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
            delta.size=changed_runs(reinterpret_cast<const uint8_t*>(s.data()),n,
                prior ? reinterpret_cast<const uint8_t*>(prior->data()) : nullptr,
                0,prior ? prior->size() : 0,
                [&](size_t k,size_t len){delta.runs.push_back({k,len});});
          } else {
            if (!prior) value=Bytes{};
            auto& current=std::get<Bytes>(value);
            if (effects && n>current.size()) effects->allowance.take(n-current.size());
            current.resize(n);
          }
        }
        try {
          co_await delta.transfer(*this,n,size==old);
        } catch (Unenclose u) {
          delta.lift(*this,u);
        }
        header_counts[3] += delta.size;
        header_counts[4] += size!=old;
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
        const auto& edit=edits[i++];
        for (auto span : edit.runs) {
          for (U k=span.first;k<span.stop();++k) {
            const uint8_t before = prior && k<prior->size() ? (*prior)[k] : 0;
            uint8_t change;
            try {
              change=co_await byte(!writing ? 0 : s ? uint8_t((*s)[k])^before
                                              : uint8_t(update->entries[pos++].value),"xor",{1,255},k);
            } catch (Unenclose) {continue;}
            if (!writing) {
              if (s) (*s)[k]=char(change^before);
              else update->entries.push_back({k,int8_t(change)});
            }
          }
        }
        if (edit.detached!=none) {
          effects->terms[edit.detached].payload=effects->origin+octets;
          try {co_await byte(0,"xor",{1,255});} catch (Unenclose) {}
          effects->terms[edit.detached].end=effects->origin+octets;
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

  const Support& mask_with_runs(size_t j) {
    auto& mask=masks.at(j);
    mask.expose();
    if (writing && mask.size && mask.runs.empty()) {
      Support exposed;
      for (auto e:rows.at(j)->entries) exposed.append(e.site);
      mask.runs.swap(exposed.runs);
    }
    return mask;
  }

  Flow sites(U j,U lower,PreparedBody* prepared) {
    auto& mask=masks[j];
    const U extent=std::get<0>(shape[j]);
    within("sites",j);
    if (writing) {
      const auto& entries=rows[j]->entries;
      if (retain && !trace_limit && version==3 && (entries.size()>=64 || entries.octets())) {
        mask.size=co_await number(entries.size(),"count",{lower,extent});
        if (prepared && prepared->columns[j].tags) {
          prepared->ready();
          prepared->columns[j].write<false>(*this,entries,extent);
        } else Support::write_heads(entries,extent,*this);
        co_return;
      }
      if (entries.size()>=4096) {
        size_t count=1;
        for (size_t i=1;i<entries.size();++i)
          count+=entries[i].site!=entries[i-1].site+1;
        mask.runs.reserve(count);
      }
      for (auto e : entries) mask.append(e.site);
    }
    const auto& [n,p,m,kind,depth]=shape[j];
    const bool defer=!effects && !retain && !trace_limit && collect_values && n<=UINT32_MAX &&
                     (kind==2 || (kind==0 && p>=64 && m>=64));
    try {
      co_await mask.transfer(*this,extent,lower,defer);
    } catch (Unenclose u) {
      mask.lift(*this,u);
    }
  }

  Flow placement(U first,U stop,PreparedBody* prepared) {
    // A publicly named single section can signal absence with its own
    // count. Only an already occupied parent entails a positive count.
    if (staged && stop-first==1) {
      co_await sites(first,0,prepared);
      co_return;
    }
    Support occupied;
    if (writing) for (U j=first;j<stop;++j)
      if (!rows[j]->entries.empty()) occupied.append(j-first);
    within("sections",first);
    try {co_await occupied.transfer(*this,stop-first);}
    catch (Unenclose) {
      for (U j=first;j<stop;++j) masks[j].unbound=true;
    }
    for (auto run : occupied.runs)
      for (U j=run.first;j<run.stop();++j) {
        masks[first+j].unbound=false;
        co_await sites(first+j,1,prepared);
      }
  }

  Flow values(U j,PreparedBody* prepared) {
    const auto& [extent,p,m,encoding,depth]=shape[j];
    const Alternatives alphabet{p,m};
    const bool observe_zero=encoding==1;
    const U last=observe_zero ? alphabet.size() : alphabet.size()-1;
    auto value=[&](U rank) -> I {
      return observe_zero && !rank ? 0 : alphabet.at(rank-observe_zero);
    };
    auto rank_of=[&](I v) -> U {
      return observe_zero && !v ? 0 : alphabet.index(v)+observe_zero;
    };
    auto& list=rows[j]->entries;
    within("value",j);
    if (writing && !trace_limit) {
      // Placement has already established list order and cardinality.
      // No address or trace consumer requires a second walk over runs.
      if (prepared && prepared->columns[j].tags) {
        prepared->columns[j].write<true>(*this,list,extent);
      } else if (retain && encoding==2 && list.octets()) {
        splices.emplace_back(j,list.owned_octets());
        auto values=list.octets()->body();
        const auto tail=std::min<size_t>(values.size(),3);
        octets+=values.size()-tail;
        for (size_t i=values.size()-tail;i<values.size();++i) observe(uint8_t(values[i]));
      } else if (retain && list.size()>=64 && (encoding==2 || last)) {
        const size_t width=encoding==2 ? 1 : (std::bit_width(last)+6)/7;
        // Reserve output space for a strip of occupied values only. The
        // high bound on width limits transient slack to 16 KiB.
        for (size_t first=0;first<list.size();) {
          const size_t start=wire.size(),count=std::min(list.size()-first,16384/width);
          wire.resize(start+count*width);
          char* dest=wire.data()+start;
          list.visit([&](const auto& items) {
            if (encoding==2) {
              for (size_t i=first;i<first+count;++i) {
                auto v=items[i].value;
                if (!v || v < -128 || v>127)
                  throw invalid_argument("invalid byte");
                *dest++=char(v);
              }
            } else {
              for (size_t i=first;i<first+count;++i)
                spell_to(rank_of(items[i].value),{0,last},false,[&](uint8_t b){*dest++=char(b);});
            }
          });
          emitted(start,dest-wire.data());
          first+=count;
        }
      } else if (encoding==2) {
        for (auto e:list) {
          if (!e.value || e.value < -128 || e.value>127) throw invalid_argument("invalid byte");
          emit(uint8_t(e.value));
        }
      } else {
        for (auto e:list) {
          const U rank=rank_of(e.value);
          if (last) spell(rank,{0,last});
        }
      }
      co_return;
    }
    const bool batch=!writing && collect_values && !trace_limit && (encoding==2 || last);
    auto& mask=masks[j];
    if (effects && encoding!=2 && !last) {
      // Each run already entails its one possible value. Keep it as
      // a run even if the announced cardinality is enormous.
      if (mask.detached!=none) {
        auto& term=effects->terms[mask.detached];
        term.payload=term.end=effects->origin+octets;
      }
      co_return;
    }
    if (batch && (!effects || (encoding==2 && !mask.unbound)) && !at_cut() && available>=mask.size && mask.size>=16 &&
        (extent<=UINT32_MAX || mask.runs.back().stop()-1<=UINT32_MAX) && mask.size<=UINT32_MAX) {
      if (encoding==2) {
        if (!std::memchr(incoming,0,mask.size)) {
          Octets col;
          mask.place(col);
          col.capture(incoming,mask.size,fragment_owner);
          list.take(std::move(col));
          advance_terminals(incoming+mask.size);
          co_return;
        }
        if (!effects) throw invalid_argument("invalid byte");
      }
      if (!observe_zero && p>=64 && m>=64 && encoding!=2) {
        // A one-byte rank in this alphabet is an interleaved sign and
        // magnitude. For a large symmetric alphabet every terminal up
        // through digit four is independent of the quotient upper bound.
        auto& out=list.narrow();
        out.resize(mask.size);
        const bool large=std::min(p,m)>=(1u<<28) && std::endian::native==std::endian::little;
        auto take=[&]<bool several>() {
          auto dst=out.data();
          auto stop=dst+out.size();
          auto pos=incoming;
          const auto* end=pos+available;
          auto four=[&](const uint8_t* heads,U& base) {
#if defined(__aarch64__) && defined(__AARCH64EL__)
            if constexpr (!several) {
              if (stop-dst<16 || end-pos<16) return false;
              uint64_t words;
              std::memcpy(&words,heads,8);
              // Four terminal gaps, each followed by one to four ranks.
              if (words&0xfc80fc80fc80fc80ull) return false;
              auto codes=vld1q_u8(pos);
              if (vmaxvq_u8(codes)>=128) return false;
              constexpr U ones=0x0001000100010001ull;
              U lengths=words>>8 & (3*ones);
              unsigned key=unsigned((lengths*0x0001000400100040ull)>>48);
              unsigned n=4+unsigned((lengths*ones)>>48);
              // Inclusive prefix of (gap+1). Each lane fits 16 bits.
              // Site i is base+i-1 plus the prefix at the run of i.
              U prefix=((words&(127*ones))+ones)*ones;
              auto run_gaps=vcreate_u8(prefix);
              static constexpr auto shuffle=[] {
                std::array<std::array<uint8_t,32>,256> table{};
                for (unsigned k=0;k<256;++k) {
                  size_t j=0;
                  for (unsigned r=0;r<4;++r)
                    for (unsigned w=1+((k>>(2*r))&3);w;--w) {
                      table[k][j++]=2*r;
                      table[k][j++]=2*r+1;
                    }
                }
                return table;
              }();
              auto emit=[&](unsigned i,uint8x8_t digits) {
                auto indices=vld1q_u8(shuffle[key].data()+i*2);
                auto gaps=vreinterpretq_u16_u8(vqtbl1q_u8(vcombine_u8(run_gaps,run_gaps),indices));
                auto x=vmovl_u8(digits);
                auto sign=vsubq_u16(vdupq_n_u16(0),vandq_u16(x,vdupq_n_u16(1)));
                auto a=vaddq_u16(vshrq_n_u16(x,1),vdupq_n_u16(1));
                auto values=vreinterpretq_s16_u16(vsubq_u16(veorq_u16(a,sign),sign));
                auto write=[&](unsigned j,uint16x4_t gap,int16x4_t v) {
                  constexpr uint32x4_t offset={0,1,2,3};
                  auto start=vaddq_u32(offset,vdupq_n_u32(uint32_t(base)+j-1));
                  uint32x4x2_t rows{vaddw_u16(start,gap),vreinterpretq_u32_s32(vmovl_s16(v))};
                  vst2q_u32(reinterpret_cast<uint32_t*>(dst+j),rows);
                };
                write(i,vget_low_u16(gaps),vget_low_s16(values));
                if (i+4<n) write(i+4,vget_high_u16(gaps),vget_high_s16(values));
              };
              emit(0,vget_low_u8(codes));
              if (n>8) emit(8,vget_high_u8(codes));
              dst+=n;
              pos+=n;
              base+=n+(prefix>>48);
              return true;
            }
#endif
            return false;
          };
          if (!mask.visit([&](Run run) {
            U site=run.first;
#if defined(__aarch64__) && defined(__AARCH64EL__)
            // Decode four small signed ranks ahead. Only the prefix
            // belonging to this run commits. A later run overwrites the
            // speculative lanes, and all four reads belong to this value
            // section (one or more bytes per remaining site).
            if constexpr (!several) while (site<run.stop() && stop-dst>=4 && end-pos>=4) {
              uint32_t word;
              std::memcpy(&word,pos,4);
              if (word&0x80808080u) break;
              const auto x=vmovl_u16(vget_low_u16(vmovl_u8(vcreate_u8(word))));
              auto v=vaddq_u32(vshrq_n_u32(x,1),vdupq_n_u32(1));
              auto sign=vsubq_u32(vdupq_n_u32(0),vandq_u32(x,vdupq_n_u32(1)));
              v=vsubq_u32(veorq_u32(v,sign),sign);
              constexpr uint32x4_t offsets={0,1,2,3};
              uint32x4x2_t values{vaddq_u32(vdupq_n_u32(uint32_t(site)),offsets),v};
              vst2q_u32(reinterpret_cast<uint32_t*>(dst),values);
              U n=std::min<U>(run.stop()-site,4);
              dst+=n;pos+=n;site+=n;
            }
#endif
            if constexpr (several) while (site<run.stop() && end-pos>=4) {
              uint32_t word;
              std::memcpy(&word,pos,4);
              const unsigned k=std::countr_zero(~word&0x80808080u)>>3;
              if (k==4) break;
              const uint32_t rank=unpack(word,k);
              if (k && rank<(1u<<(7*k))) throw invalid_argument("redundant terminal");
              int v=1+int(rank>>1);
              *dst++={uint32_t(site++),(rank&1) ? -v : v};
              pos+=k+1;
            }
            for (;site<run.stop();++site) {
              if (pos==end) return false;
              uint32_t b=*pos;
              if (b<128) {
                int v=1+int(b>>1);
                *dst++={uint32_t(site),(b&1) ? -v : v};
                ++pos;
              } else {
                U rank;
                unsigned n=continued(pos,end,last,rank);
                if (!n) return false;
                I v=alphabet.at(rank);
                if (v!=int32_t(v)) return false;
                *dst++={uint32_t(site),int32_t(v)};
                pos+=n;
              }
            }
            return true;
          },four)) return false;
          advance_terminals(pos);
          return true;
        };
        if (large ? take.template operator()<true>() : take.template operator()<false>()) co_return;
        out.clear();
      }
    }
    mask.expose();
    if (!writing && collect_values) {
      // One input byte per occupied octet, irrespective of the declared
      // ambient extent. A partial fragment need not fund future arrivals.
      const U limit=encoding==2 || alphabet.size()>(encoding==0 ? 1u : 0u)
                     ? available : 65536;
      list.reserve(std::min<U>(masks[j].size,limit));
    }
    // No intervening observer needs the three-byte history until a trace,
    // a nonterminal digit or a pause. Accumulate only contiguous terminals
    // whose rank is within this section's declared bounds.
    size_t buffered=0;
    U i=0;
    for (auto span : masks[j].runs) {
      for (U site=span.first;site<span.stop();++site,++i) {
        if (batch && buffered<available && !at_cut()) {
          uint8_t b=incoming[buffered];
          if (encoding==2 ? b!=0 : b<128 && b<=last) {
            list.emplace_back(site,encoding==2 ? int8_t(b) : value(b));
            ++buffered;
            continue;
          }
          if (!effects && encoding!=2 && b>=128) {
            U rank;
            if (unsigned n=continued(incoming+buffered,incoming+available,last,rank)) {
              list.emplace_back(site,value(rank));
              buffered+=n;
              continue;
            }
          }
        }
        if (buffered) {
          advance_terminals(incoming+buffered);
          buffered=0;
        }
        const U begin=octets;
        I v=writing ? list[i].value : 0;
        try {
          if (encoding==2) {
            if (v < -128 || v>127) throw invalid_argument("invalid byte");
            v=int8_t(co_await byte(uint8_t(v),"octet",{1,255},site));
          } else {
            U rank=writing ? rank_of(v) : 0;
            if (last) rank=co_await number(rank,"rank",{0,last},site);
            v=value(rank);
          }
        } catch (Unenclose) {continue;}
        if (!writing && collect_values) list.push_back({site,v});
        if (trace_limit && (trace_last ? i+1==masks[j].size : i<trace_limit))
          trace.emplace_back(j,begin,octets,site,v,recent);
      }
    }
    if (buffered) advance_terminals(incoming+buffered);
    if (mask.detached!=none) {
      // The pointer no longer authorizes a scatter. Its one bounded
      // value still belongs to this literal tuple, even across reads.
      effects->terms[mask.detached].payload=effects->origin+octets;
      try {
        if (encoding==2) co_await byte(0,"octet",{1,255});
        else co_await number(0,"rank",{0,last});
      } catch (Unenclose) {}
      effects->terms[mask.detached].end=effects->origin+octets;
    }
  }

  Flow body(PreparedBody* prepared=nullptr) {
    masks.resize(shape.size());
    if (writing) {
      if (rows.size()!=shape.size()) throw invalid_argument("section count");
    } else {
      for (size_t j=0;j<shape.size();++j) rows.push_back(std::make_shared<Relation>());
    }
    // The schedule is a function of the declaration alone. Never consult
    // a subsequent stage's occupancy to spell or close the current one.
    U first=0;
    do {
      U stop=shape.size();
      if (staged && first<stop) {
        stop=first+1;
        while (stop<shape.size() && std::get<4>(shape[stop])==std::get<4>(shape[first])) ++stop;
      }
      const U start=octets;
      co_await placement(first,stop,prepared);
      stages.push_back({first,stop,start,octets,0});
      known_sections=stop;
      published.emplace_back(shape.size(),octets); // support marker, outside section ordinals
      for (U j=first;j<stop;++j) {
        if (masks[j].size) co_await values(j,prepared);
        complete_sections=j+1;
        published.emplace_back(j,octets);
      }
      stages.back()[4]=octets;
      first=stop;
    } while (first<shape.size());
  }
};
} // namespace enclosure
