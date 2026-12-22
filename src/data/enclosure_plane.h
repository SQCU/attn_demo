// A compiled view of already-declared frontiers. The map concerns the
// source's physical offsets only. It never changes CL3 rank or disclosure.
#pragma once
#include "enclosure_order.h"

namespace enclosure {
struct Plane {
  Index shape;
  std::vector<Frontier> parts;
  bool identity=false;
  U stride=0,extent=0;
  struct Slot { uint8_t part=64,rank=0; };
  std::array<Slot,256> local{};
  // Inverse images of occupied ranks in the first repetition. At most 256
  // entries total. No axis-sized state for the repeated outer product.
  std::vector<std::vector<uint8_t>> inverse;

  Plane(Index dims,std::vector<Frontier> frontiers)
      : shape(std::move(dims)),parts(std::move(frontiers)) {
    if (std::ranges::find(shape,0)!=shape.end())
      throw invalid_argument("invalid source extent");
    for (auto& f:parts)
      if (shape.size()!=f.end.size()) throw invalid_argument("source rank");
    if (parts.empty() || parts.size()>64) return;
    size_t common=shape.size();
    U width=parts[0].lanes;
    for (const auto& f:parts) {
      if (f.lanes!=width) return;
      bool empty=false;
      for (size_t a=0;a<shape.size();++a) {
        if (f.end[a]>shape[a]) return;
        empty|=f.prev[a]==f.origin[a];
      }
      size_t a=0;
      while (a<common && !f.origin[a] && f.end[a]==shape[a] &&
             (empty || f.prev[a]==shape[a])) ++a;
      common=a;
    }
    extent=width;
    for (U d:shape) {
      if (d>UINT64_MAX/extent) return;
      extent*=d;
    }
    if (parts.size()==1 && common==shape.size() && parts[0].size==extent) {
      identity=true;
      return;
    }
    for (size_t a=common;a<shape.size();++a) width*=shape[a];
    if (width>local.size()) return;
    const U repetitions=extent/width;
    inverse.resize(parts.size());
    for (size_t j=0;j<parts.size();++j) {
      const auto& f=parts[j];
      const U count=f.size/repetitions;
      if (!count || count*repetitions!=f.size || count>width) return;
      for (U k=0;k<count;++k) {
        const auto [x,lane]=f.address(k);
        U pos=0;
        for (size_t a=0;a<shape.size();++a) pos=pos*shape[a]+x[a];
        pos=pos*f.lanes+lane;
        if (pos>=width || local[pos].part!=64) return;
        local[pos]={uint8_t(j),uint8_t(k)};
        inverse[j].push_back(uint8_t(pos));
      }
    }
    stride=width;
  }

  Sections gather(const Rows& src) const {
    Sections out;
    if (identity || stride) {
      if (!src->entries.empty() && src->entries.back().site>=extent)
        throw invalid_argument("source row outside axis product");
      if (identity) return {src};
      for (size_t j=0;j<parts.size();++j) out.push_back(std::make_shared<Relation>());
      if (auto* column=src->entries.octets(); column && extent<=UINT32_MAX) {
        // Store only contiguous pieces of each received byte run. A
        // missing column contributes neither a value nor a locator.
        std::vector<Octets> columns(parts.size());
        Index end(parts.size());
        auto values=column->body();
        column->each([&](U pos,size_t start,size_t n) {
          U block=pos/stride,offset=pos%stride;
          for (size_t i=0;i<n;++i) {
            const auto [s,r]=local[offset];
            if (s!=64) {
              U site=block*inverse[s].size()+r;
              auto& col=columns[s];
              if (col.values.empty() || end[s]!=site)
                col.slices.push_back({uint32_t(site),uint32_t(col.values.size())});
              col.values+=values[start+i];
              end[s]=site+1;
            }
            if (++offset==stride) {++block; offset=0;}
          }
        });
        for (size_t i=0;i<parts.size();++i)
          if (!columns[i].values.empty()) out[i]->entries.take(std::move(columns[i]));
        return out;
      }
      if (src->entries.compact() && std::has_single_bit(stride) && src->entries.size()>=4096) {
        const auto* a=src->entries.narrow_data();
        unsigned shift=std::countr_zero(stride), mask=unsigned(stride-1);
        std::array<size_t,65> counts[4]{};
        for (size_t i=0;i<src->entries.size();++i)
          ++counts[i&3][local[a[i].site&mask].part];
        NarrowEntry* cursor[64];
        uint32_t widths[64];
        for (size_t j=0;j<parts.size();++j) {
          auto& entries=out[j]->entries.narrow();
          entries.resize(counts[0][j]+counts[1][j]+counts[2][j]+counts[3][j]);
          cursor[j]=entries.data();
          widths[j]=uint32_t(inverse[j].size());
        }
        for (size_t i=0;i<src->entries.size();++i) {
          auto [site,v]=a[i];
          auto [s,r]=local[site&mask];
          if (s!=64) *cursor[s]++={(site>>shift)*widths[s]+r,v};
        }
        return out;
      }
      if (src->entries.size()>=4096) {
        // Count occupied ranks only. Four interleaved counters break the
        // read-modify-write chain on a dominant frequency band.
        std::array<size_t,65> counts[4]{};
        size_t k=0;
        for (auto e:src->entries) ++counts[k++&3][local[e.site%stride].part];
        for (size_t j=0;j<parts.size();++j)
          out[j]->entries.reserve(counts[0][j]+counts[1][j]+counts[2][j]+counts[3][j]);
      }
      for (auto [pos,v]:src->entries) {
        U block=pos/stride;
        const auto [s,r]=local[pos-block*stride];
        if (s!=64) out[s]->entries.push_back({block*inverse[s].size()+r,v});
      }
    } else {
      for (auto& f:parts) out.push_back(f.import_rows(*src,shape));
    }
    return out;
  }

  Rows scatter(const Sections& src) const {
    if (src.size()!=parts.size()) throw invalid_argument("source section count");
    size_t total=0;
    for (size_t j=0;j<src.size();++j) {
      auto& entries=src[j]->entries;
      if (!entries.empty() && entries.back().site>=parts[j].size)
        throw invalid_argument("source row outside frontier");
      total+=entries.size();
    }
    if (identity) return src.front();
    Collector out;
    out.entries.reserve(total);
    if (!stride) {
      for (size_t j=0;j<src.size();++j) if (!src[j]->entries.empty()) {
        Frontier::Export visitor{{src[j]->entries},shape,out.entries};
        parts[j].run(visitor);
      }
      return out.finish();
    }
    // Merge only occupied repetitions. A bit names a local position whose
    // payload has actually arrived, and a real zero can occupy that position.
    const bool small=extent-1<=UINT32_MAX &&
        std::ranges::all_of(src,[](const auto& row){return row->entries.compact();});
    auto merge=[&]<bool narrow,size_t Words>() {
      using It=std::conditional_t<narrow,const NarrowEntry*,List::Cursor>;
      struct Head {
        It it,end;
        const uint8_t* position;
        U width,block;
      };
      std::vector<Head> heads;
      U first=UINT64_MAX;
      for (size_t j=0;j<src.size();++j) if (!src[j]->entries.empty()) {
        auto& a=src[j]->entries;
        U n=inverse[j].size(),g=a.front().site/n;
        first=std::min(first,g);
        if constexpr (narrow)
          heads.push_back({a.narrow_data(),a.narrow_data()+a.size(),inverse[j].data(),n,g});
        else
          heads.push_back({a.begin(),a.end(),inverse[j].data(),n,g});
      }
      using Value=std::conditional_t<narrow,int32_t,I>;
      Value values[64*Words];
      size_t cursor=0;
      if constexpr (narrow) out.entries.narrow().resize(total);
      while (first!=UINT64_MAX) {
        U mask[Words]={},block=first;
        first=UINT64_MAX;
        for (auto& h:heads) {
          if (h.block==block) {
            U start=block*h.width;
            do {
              unsigned x=h.position[h.it->site-start];
              U& word=mask[Words==1?0:x/64];
              U bit=U(1)<<(x%64);
              if (word&bit) throw invalid_argument("duplicate occupied site");
              word|=bit;
              values[x]=h.it++->value;
            } while (h.it!=h.end && h.it->site-start<h.width);
            h.block=h.it==h.end ? UINT64_MAX : h.it->site/h.width;
          }
          first=std::min(first,h.block);
        }
        for (unsigned w=0;w<Words;++w) for (U bits=mask[w];bits;bits&=bits-1) {
          unsigned x=w*64+std::countr_zero(bits);
          if constexpr (narrow)
            out.entries.narrow()[cursor++]={uint32_t(block*stride+x),values[x]};
          else out.entries.emplace_back(block*stride+x,values[x]);
        }
      }
    };
    auto run=[&]<bool narrow>() {
      if (stride<=64) merge.template operator()<narrow,1>();
      else merge.template operator()<narrow,4>();
    };
    if (small) run.template operator()<true>();
    else run.template operator()<false>();
    auto result=std::make_shared<Relation>();
    result->entries.swap(out.entries);
    return result;
  }
};
} // namespace enclosure
