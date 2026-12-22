// Acquisition and restoration of a repeated 8x8 suffix. The rank of a
// frequency in a section comes from the same Plane as general gather.
// No intermediate array of physical (block*64+frequency, value) pairs.
#pragma once
#include "enclosure_plane.h"

namespace enclosure {
struct FrequencyMap {
  static constexpr unsigned bands=4;
  const Plane& plane;
  U mask[bands]{};
  unsigned width[bands]{};
  uint8_t rank[64]{};

  explicit FrequencyMap(const Plane& p):plane(p) {
    if (p.stride!=64 || p.inverse.size()!=bands)
      throw invalid_argument("expected complete 8x8 spectral declaration");
    for (unsigned j=0;j<bands;++j) {
      width[j]=unsigned(p.inverse[j].size());
      for (auto x:p.inverse[j]) {
        mask[j]|=U(1)<<x;
        rank[x]=p.local[x].rank;
      }
    }
  }
};

struct FrequencyWriter:FrequencyMap {
  Sections columns;
  explicit FrequencyWriter(const Plane& p):FrequencyMap(p) {
    for (unsigned j=0;j<bands;++j)
      columns.push_back(std::make_shared<Relation>());
  }

  template<class Value>
  void put(U block,U present,Value value) {
    // One dispatch per block. The handles and widths for all four
    // sections remain independent, even when one has no occupied sites.
    auto put_band=[&](unsigned j) {
      U bits=present&mask[j];
      if (!bits) return;
      auto& row=columns[j]->entries;
      U offset=block*width[j];
      if (offset+width[j]<=uint64_t(UINT32_MAX)+1 && row.compact()) {
        auto& v=row.narrow();
        auto append=[&]() {
          unsigned x=std::countr_zero(bits);
          v.emplace_back(uint32_t(offset)+rank[x],value(x));
          bits&=bits-1;
        };
        append();
        while (bits) append();
      } else {
        do {
          unsigned x=std::countr_zero(bits);
          row.emplace_back(offset+rank[x],value(x));
          bits&=bits-1;
        } while (bits);
      }
    };
    put_band(0);put_band(1);put_band(2);put_band(3);
  }
};

// A reader can use the native frequency coordinate or a fixed permutation
// (e.g. a different scan). Each frontier is advanced independently.
struct FrequencyReader:FrequencyMap {
  struct Lane {
    const List* entries;
    const NarrowEntry* compact;
    size_t at,size;
    const uint8_t* position;
  };
  Lane lanes[bands];
  size_t count=0;
  bool narrow=true;

  FrequencyReader(const Plane& p,const Sections& columns):FrequencyMap(p) {
    if (columns.size()!=bands) throw invalid_argument("incomplete frequency plane");
    for (unsigned j=0;j<bands;++j) {
      const auto& list=columns[j]->entries;
      lanes[j]={&list,list.compact()?list.narrow_data():nullptr,0,list.size(),p.inverse[j].data()};
      narrow&=list.compact();
      count+=list.size();
    }
  }

  template<class Emit>
  void each(size_t blocks,Emit put) const {
    for (unsigned j=0;j<bands;++j) {
      auto& head=lanes[j];
      const auto& list=*head.entries;
      size_t n=width[j];
      if (!list.empty() && list.back().site>=blocks*n)
        throw invalid_argument("frequency outside component");
      list.visit([&](const auto& rows) {
        for (size_t i=0;i<rows.size();++i) {
          auto [pos,value]=rows[i];
          size_t block=pos/n;
          put(block,head.position[pos-block*n],value);
        }
      });
    }
  }

  template<class Emit>
  void block(U index,Emit put) {
    auto retrieve=[&]<bool small>(unsigned j) {
      auto& head=lanes[j];
      U start=index*width[j];
      auto consume=[&](const auto& entries) {
        size_t at=head.at;
        while (at<head.size) {
          auto [site,value]=entries[at];
          if (site>=start+width[j]) break;
          if (site<start) throw invalid_argument("unplaced transform coefficient");
          put(head.position[site-start],value);
          ++at;
        }
        head.at=at;
      };
      if constexpr (small) consume(head.compact);
      else consume(*head.entries);
    };
    if (narrow) {
      retrieve.template operator()<true>(0);
      retrieve.template operator()<true>(1);
      retrieve.template operator()<true>(2);
      retrieve.template operator()<true>(3);
    } else {
      for (unsigned j=0;j<bands;++j) retrieve.template operator()<false>(j);
    }
  }
  // Interleaved vertical subsampling exposes several increasing rows
  // concurrently. A cursor for one row can jump over the others.
  void advance(U index) {
    for (unsigned j=0;j<bands;++j) {
      auto& lane=lanes[j];
      lane.at=lane.entries->seek(lane.at,index*width[j]);
    }
  }
  bool done() const {
    for (auto& h:lanes) if (h.at<h.size) return false;
    return true;
  }
};
} // namespace enclosure
