#pragma once
#include "enclosure_fields.h"

// Execute the events of the existing product schedule on one coefficient
// frontier. A prefix is a box. Its population excludes the previous box.
// Nothing here knows the meanings of the axes, the root or the value lanes.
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
    // Independent acquisition strips may intersect the same Morton subtree.
    auto earlier=[](Entry a,Entry b) { return a.site<b.site; };
    if (!std::is_sorted(out.begin(),out.end(),earlier))
      std::sort(out.begin(),out.end(),earlier);
    return result;
  }
};

struct Frontier {
  using Event = std::pair<size_t,U>;
  Index origin, end, prev;
  std::vector<Event> events;
  U lanes, size;

  Frontier(Index first, Index last, Index previous, std::vector<Event> steps, U width)
      : origin(std::move(first)), end(std::move(last)), prev(std::move(previous)),
        events(std::move(steps)), lanes(width) {
    if (!width || origin.empty() || origin.size()!=end.size() || prev.size()!=end.size())
      throw invalid_argument("empty or inconsistent product");
    U n=width;
    for (size_t i=0;i<end.size();++i) {
      if (origin[i]>=end[i] || prev[i]<origin[i] || prev[i]>end[i] ||
          end[i]-origin[i]>UINT64_MAX/n)
        throw invalid_argument("invalid finite axis or product exceeds the site alphabet");
      n*=end[i]-origin[i];
    }
    for (auto [a,w]:events)
      if (a>=end.size() || !w) throw invalid_argument("invalid schedule event");
    size = population(origin,end);
  }

  U population(const Index& lo, const Index& hi) const {
    U outer=lanes, inner=lanes;
    for (size_t a=0;a<lo.size();++a) {
      outer*=hi[a]-lo[a];
      inner*=lo[a]<prev[a] ? std::min(hi[a],prev[a])-lo[a] : 0;
    }
    return outer-inner;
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

  // The same counted binary split for rank, inverse and bounded blocks.
  U split(Index& lo, Index& hi, size_t a, U w) const {
    const U top=hi[a];
    hi[a]=lo[a]+std::min(top-lo[a],w);
    const U left=population(lo,hi);
    hi[a]=top;
    return left;
  }

  U rank(const Index& x, U lane) const {
    if (!contains(x) || lane>=lanes) throw invalid_argument("address outside frontier");
    Index lo=origin,hi=end;
    U first=lane;
    for (auto [a,w]:events) {
      if (w>=hi[a]-lo[a]) continue;
      if (x[a]<lo[a]+w) hi[a]=lo[a]+w;
      else {
        first+=split(lo,hi,a,w);
        lo[a]+=w;
      }
    }
    return first;
  }

  std::pair<Index,U> address(U ordinal) const {
    if (ordinal>=size) throw invalid_argument("site outside frontier");
    Index lo=origin,hi=end;
    for (auto [a,w]:events) {
      if (w>=hi[a]-lo[a]) continue;
      const U left=split(lo,hi,a,w);
      if (ordinal<left) hi[a]=lo[a]+w;
      else {
        ordinal-=left;
        lo[a]+=w;
      }
    }
    return {std::move(lo),ordinal};
  }

  // Walk only intervals intersecting the acquisition strip. An inverse
  // also skips entire empty subtrees. Each leaf is one typed location.
  template<class Visitor>
  void walk(Index& lo, Index& hi, size_t event, U first, U length,
            Visitor& v) const {
    if (!length || !v.visit(first,length)) return;
    for (;event<events.size();++event) {
      auto [a,w]=events[event];
      U b=lo[a], e=hi[a];
      if (w>=e-b) continue;
      U mid=b+w;
      hi[a]=mid;
      const U left=population(lo,hi);
      if (v.intersects(a,b,mid)) walk(lo,hi,event+1,first,left,v);
      hi[a]=e;
      lo[a]=mid;
      if (v.intersects(a,mid,e)) walk(lo,hi,event+1,first+left,length-left,v);
      lo[a]=b;
      return;
    }
    v.leaf(lo,first,lanes);
  }

  template<class Visitor>
  void run(Visitor& v) const {
    Index lo=origin,hi=end;
    for (size_t a=0;a<lo.size();++a)
      if (!v.intersects(a,lo[a],hi[a])) return;
    walk(lo,hi,0,0,size,v);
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
    bool intersects(size_t,U,U) const { return true; }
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
    bool intersects(size_t a,U b,U e) const { return b<stop[a] && e>start[a]; }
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
    bool visit(U,U) const { return true; }
    bool intersects(size_t a,U b,U e) const { return strip.intersects(a,b,e); }
    void leaf(const Index& x,U first,U width) {
      auto row=data.subspan(strip.offset(x),width);
      for (U j=0;j<width;++j) if (row[j]) out.push_back({first+j,row[j]});
    }
  };

  struct Scatter : Occupied {
    const Strip& strip;
    std::span<I> data;
    bool intersects(size_t a,U b,U e) const { return strip.intersects(a,b,e); }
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
    unsigned drop;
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
        if (!protected_site) {
          U m=v<0 ? -U(v) : U(v);
          m=drop>=64 ? 0 : (m>>drop)<<drop;
          v=v<0 ? I(-m) : I(m);
        }
        if (v) out.push_back({site,v});
      } while (cursor<source.size() && source[cursor].site-first<width);
    }
  };

  Rows project(const Relation& source,const std::vector<Region>& regions,unsigned drop) const {
    for (const auto& r:regions)
      if (r.size()!=end.size()) throw invalid_argument("region rank");
    auto out=std::make_shared<Relation>();
    if (!regions.empty() || drop<64) {
      Projection visitor{{source.entries},regions,drop,out->entries};
      run(visitor);
    }
    return out;
  }
};
} // namespace enclosure
