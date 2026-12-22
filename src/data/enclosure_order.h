#pragma once
#include "enclosure_fields.h"
#include <optional>

// A section is an ordered product minus the preceding inner product.
// Count its suffixes directly, using only the axes the source declared.
namespace enclosure {
using Index = std::vector<U>;
using Intervals = std::vector<std::pair<U,U>>;
using Region = std::vector<Intervals>;

struct Collector {
  List entries;
  Rows finish() {
    auto result = std::make_shared<Relation>();
    auto& out = result->entries;
    out.swap(entries);
    // Independent acquisition strips may intersect overlapping rank intervals.
    auto earlier=[](Entry a,Entry b) { return a.site<b.site; };
    if (!std::is_sorted(out.begin(),out.end(),earlier))
      std::sort(out.begin(),out.end(),earlier);
    return result;
  }
};

struct Frontier {
  Index origin, end, prev, outer, inner;
  U lanes, size;

  Frontier(Index first, Index last, Index previous, U width)
      : origin(std::move(first)), end(std::move(last)), prev(std::move(previous)),
        outer(end.size()), inner(end.size()), lanes(width) {
    if (!width || origin.empty() || origin.size()!=end.size() || prev.size()!=end.size())
      throw invalid_argument("empty or inconsistent product");
    U n=width, k=width;
    for (size_t a=end.size();a-->0;) {
      if (origin[a]>=end[a] || prev[a]<origin[a] || prev[a]>end[a] ||
          end[a]-origin[a]>UINT64_MAX/n)
        throw invalid_argument("invalid finite axis or product exceeds the site alphabet");
      outer[a]=n;
      inner[a]=k;
      n*=end[a]-origin[a];
      k*=prev[a]-origin[a];
    }
    size=n-k;
  }

  bool contains(const Index& x) const {
    if (x.size()!=end.size()) return false;
    bool fresh=false;
    for (size_t a=0;a<x.size();++a) {
      if (x[a]<origin[a] || x[a]>=end[a]) return false;
      fresh |= x[a]>=prev[a];
    }
    return fresh;
  }

  U rank(const Index& x,U lane) const {
    if (!contains(x) || lane>=lanes) throw invalid_argument("address outside frontier");
    U j=lane;
    bool overlap=true;
    for (size_t a=0;a<x.size();++a) {
      j+=(x[a]-origin[a])*outer[a];
      if (overlap) j-=(std::min(x[a],prev[a])-origin[a])*inner[a];
      overlap &= x[a]<prev[a];
    }
    return j;
  }

  std::pair<Index,U> address(U ordinal) const {
    if (ordinal>=size) throw invalid_argument("site outside frontier");
    Index x(end.size());
    bool overlap=true;
    for (size_t a=0;a<end.size();++a) {
      const U stride=outer[a]-inner[a];
      const U n=overlap ? (prev[a]-origin[a])*stride : 0;
      if (ordinal<n) {
        x[a]=origin[a]+ordinal/stride;
        ordinal%=stride;
      } else {
        ordinal-=n;
        x[a]=(overlap ? prev[a] : origin[a])+ordinal/outer[a];
        ordinal%=outer[a];
        overlap=false;
      }
    }
    return {std::move(x),ordinal};
  }

  // There are at most two spans of equally sized child blocks per axis.
  // Skip the excluded prefix, unrequested strips and unoccupied blocks.
  template<class Visitor>
  void walk(Index& x,size_t a,U first,bool overlap,Visitor& v) const {
    const U middle=overlap ? prev[a] : origin[a];
    const U step=outer[a]-inner[a];
    auto span=[&](U lo,U hi,U start,U width,bool inside) {
      if (!width || lo>=hi) return;
      const U base=lo;
      if constexpr (requires {v.strip;}) {
        lo=std::max(lo,v.strip.start[a]);
        hi=std::min(hi,v.strip.stop[a]);
        if (lo>=hi) return;
        // Only strip visitors use a physical stride identical to the
        // width at the last axis. Collapse its clipped contiguous range.
        if (a+1==x.size()) {
          U offset=start+(lo-base)*width,length=(hi-lo)*width;
          if constexpr (requires {v.cursor;})
            if (!v.visit(offset,length)) return;
          x[a]=lo;
          v.leaf(x,offset,length);
          return;
        }
      }
      while (lo<hi) {
        U offset=start+(lo-base)*width;
        if constexpr (requires {v.cursor;}) {
          if (!v.visit(offset,(hi-lo)*width)) break;
          U skip=(v.source[v.cursor].site-offset)/width;
          lo+=skip;
          offset+=skip*width;
        }
        x[a]=lo++;
        if (a+1==x.size()) v.leaf(x,offset,width);
        else walk(x,a+1,offset,inside,v);
      }
    };
    span(origin[a],middle,first,step,true);
    span(middle,end[a],first+(middle-origin[a])*step,outer[a],false);
  }

  template<class Visitor>
  void run(Visitor& v) const {
    Index x(origin.size());
    walk(x,0,0,true,v);
  }

  struct Occupied {
    const List& source;
    size_t cursor=0;
    bool visit(U first,U length) {
      if (cursor<source.size() && source[cursor].site<first) {
        cursor=std::lower_bound(source.begin()+cursor,source.end(),first,
            [](Entry e,U k){ return e.site<k; })-source.begin();
      }
      return cursor<source.size() && source[cursor].site-first<length;
    }

  };

  struct Strip {
    Index start,stop,stride;
    Strip(const Index& offset,const Index& shape,U width,size_t count)
        : start(offset),stop(offset),stride(offset.size()) {
      if (offset.size()!=shape.size()) throw invalid_argument("strip axes");
      U n=width;
      for (size_t a=offset.size();a-->0;) {
        if (!shape[a] || shape[a]>UINT64_MAX/n || shape[a]>UINT64_MAX-offset[a])
          throw invalid_argument("strip extent");
        stop[a]+=shape[a];
        stride[a]=n;
        n*=shape[a];
      }
      if (n!=count) throw invalid_argument("strip lane count");
    }

    U offset(const Index& x) const {
      U j=0;
      for (size_t a=0;a<x.size();++a) j+=(x[a]-start[a])*stride[a];
      return j;
    }
  };

  struct Gather {
    const Strip& strip;
    std::span<const I> data;
    List& out;
    bool observed;

    void leaf(const Index& x,U first,U width) {
      auto row=data.subspan(strip.offset(x),width);
      for (U j=0;j<width;++j) if (observed || row[j]) out.push_back({first+j,row[j]});
    }
  };

  struct Scatter : Occupied {
    const Strip& strip;
    std::span<I> data;

    void leaf(const Index& x,U first,U width) {
      U j=strip.offset(x);
      do {
        auto [site,value]=source[cursor++];
        data[j+site-first]=value;
      } while (cursor<source.size() && source[cursor].site-first<width);
    }
  };

  // Source-format ordinals (e.g. a library returning sparse rows). They
  // are never used as the wire rank unless the declared axis is linear.
  Rows import_rows(const Relation& r,const Index& shape) const {
    Collector out;
    Index x(shape.size());
    for (auto [pos,value]:r.entries) {
      U j=pos/lanes;
      for (size_t a=shape.size();a-->0;) {
        x[a]=j%shape[a];
        j/=shape[a];
      }
      if (j) throw invalid_argument("source row outside axis product");
      if (contains(x)) out.entries.push_back({rank(x,pos%lanes),value});
    }
    return out.finish();
  }

  struct Export : Occupied {
    const Index& shape;
    List& out;
    void leaf(const Index& x,U first,U width) {
      U j=0;
      for (size_t a=0;a<x.size();++a) j=j*shape[a]+x[a];
      do {
        auto [site,value]=source[cursor++];
        out.push_back({j*width+(site-first),value});
      } while (cursor<source.size() && source[cursor].site-first<width);
    }
  };

  // A request is a union of products of intervals. No per-pixel or
  // full-domain mask. Every selected original lane keeps its ordinal.
  struct Projection : Occupied {
    const std::vector<Region>& regions;
    std::optional<unsigned> drop;
    bool observed;
    List& out;
    bool keep(const Index& x) const {
      for (const auto& region:regions) {
        size_t a=0;
        for (;a<x.size();++a) {
          const auto& allowed=region[a];
          if (!std::any_of(allowed.begin(),allowed.end(),[&](auto r) {
                return r.first<=x[a] && x[a]<r.second; })) break;
        }
        if (a==x.size()) return true;
      }
      return false;
    }
    void leaf(const Index& x,U first,U width) {
      bool protected_site=keep(x);
      do {
        auto [site,v]=source[cursor++];
        if (!protected_site && !drop) continue;
        if (!protected_site) {
          U m=v<0 ? -U(v) : U(v);
          m=*drop>=64 ? 0 : (m>>*drop)<<*drop;
          v=v<0 ? I(-m) : I(m);
        }
        if (v || observed) out.push_back({site,v});
      } while (cursor<source.size() && source[cursor].site-first<width);
    }
  };

  Rows project(const Relation& source,const std::vector<Region>& regions,
               std::optional<unsigned> drop,bool observed) const {
    for (const auto& r:regions)
      if (r.size()!=end.size()) throw invalid_argument("region rank");
    auto out=std::make_shared<Relation>();
    if (!regions.empty() || drop) {
      Projection visitor{{source.entries},regions,drop,observed,out->entries};
      run(visitor);
    }
    return out;
  }
};
} // namespace enclosure
