// Internal storage for occupied site/value pairs. The public byte view
// and indexing semantics always use the complete 64-bit pair.
#pragma once
#include "enclosure_cursor.h"
#include "enclosure_block.h"
#include "enclosure_source.h"
#include <memory>

namespace enclosure {
struct Entry {
  U site;
  I value;
  bool operator==(const Entry&) const = default;
};
struct NarrowEntry {
  uint32_t site;
  int32_t value;
  // Resized ranges are written in full by the producing pass.
  NarrowEntry() noexcept {}
  NarrowEntry(uint32_t at,int32_t v) noexcept:site(at),value(v) {}
  operator Entry() const {return {site,value};}
  bool operator==(const NarrowEntry&) const = default;
};

struct Run {
  U first, count;
  U stop() const { return first+count; }
};

// A byte string can already be a column of accepted values. Record
// only the breaks in placement. Each slice maps a logical start site
// to its offset among the literals. No entry per byte or per hole.
struct Octets {
  struct Slice { uint32_t site,at; };
  std::vector<Slice> slices;
  Bytes values;
  Storage owner;
  std::string_view borrowed;

  void capture(const uint8_t* start,size_t n,const Storage& pin) {
    auto p=reinterpret_cast<const char*>(start);
    if (pin && n>=4096) {
      owner=pin;
      borrowed={p,n};
    } else values.assign(p,n);
  }
  std::string_view body() const {return owner ? borrowed : std::string_view(values);}
  size_t size() const {return body().size();}
  Entry operator[](size_t i) const {return at(i);}

  Entry at(size_t i) const {
    auto it=std::upper_bound(slices.begin(),slices.end(),i,
                           [](size_t k,Slice s){return k<s.at;})-1;
    return {it->site+i-it->at,int8_t(body()[i])};
  }
  template<class Emit> void offsets(size_t total,Emit put) const {
    for (size_t j=0;j<slices.size();++j) {
      auto [site,start]=slices[j];
      size_t stop=j+1==slices.size() ? total : slices[j+1].at;
      put(site,start,stop-start);
    }
  }
  template<class Emit> void each(Emit put) const {offsets(size(),put);}
};

class List {
  std::vector<NarrowEntry> pairs;
  std::vector<Entry> full;
  std::shared_ptr<const Octets> column;
  bool wide=false;

  [[gnu::cold,gnu::noinline]] void promote() {
    full.reserve(pairs.size()+1);
    for (auto p:pairs) full.emplace_back(p.site,p.value);
    std::vector<NarrowEntry>().swap(pairs);
    wide=true;
  }

public:
  struct Cursor {
    const List* owner;
    size_t index;
    // Forward scans cross each occupied slice once. Arbitrary lookup
    // still uses the binary index. Slice state is a derived cursor.
    size_t slice=0;
    bool operator==(const Cursor& b) const {return owner==b.owner && index==b.index;}
    Cursor& operator++() {
      ++index;
      if (auto* col=owner->octets()) {
        if (slice+1<col->slices.size() && index==col->slices[slice+1].at) ++slice;
      }
      return *this;
    }
    Cursor operator++(int) {auto v=*this; ++*this; return v;}
    Entry operator*() const {
      if (auto* col=owner->octets()) {
        auto [site,at]=col->slices[slice];
        return {site+(index-at),int8_t(col->body()[index])};
      }
      return (*owner)[index];
    }
    struct Ref {
      Entry item;
      const Entry* operator->() const {return &item;}
    };
    Ref operator->() const {return {**this};}
  };

  Cursor begin() const {return {this,0};}
  Cursor end() const {return {this,size()};}
  bool compact() const {return !wide && !column;}
  const Octets* octets() const {return column.get();}
  const auto& owned_octets() const {return column;}
  // Called by bulk operations that have established both bounds.
  auto& narrow() {return pairs;}
  void take(Octets&& x) {column=std::make_shared<const Octets>(std::move(x));}
  const NarrowEntry* narrow_data() const {return pairs.data();}
  size_t size() const {return column ? column->size() : wide ? full.size() : pairs.size();}
  bool empty() const {return !size();}
  Entry operator[](size_t i) const {
    if (column) return column->at(i);
    return wide ? full[i] : Entry(pairs[i]);
  }
  Entry front() const {return (*this)[0];}
  Entry back() const {return (*this)[size()-1];}
  bool operator==(const List& b) const {
    if (column || b.column) {
      if (size()!=b.size()) return false;
      for (size_t i=0;i<size();++i) if ((*this)[i]!=b[i]) return false;
      return true;
    }
    if (wide==b.wide) return wide ? full==b.full : pairs==b.pairs;
    return false; // A promoted list retains at least one out-of-range pair.
  }
  void swap(List& other) {
    std::swap(wide,other.wide);
    column.swap(other.column);
    pairs.swap(other.pairs);
    full.swap(other.full);
  }
  void reserve(size_t n) {
    if (wide) full.reserve(n);
    else pairs.reserve(n);
  }
  [[gnu::always_inline]] void push_back(Entry item) {
    if (!wide) {
      if (item.site<=UINT32_MAX && item.value==int32_t(item.value)) {
        pairs.emplace_back(uint32_t(item.site),int32_t(item.value));
        return;
      }
      promote();
    }
    full.push_back(item);
  }
  void emplace_back(U site,I value) {push_back({site,value});}

  void order() {
    auto sort=[](auto& a) {
      auto earlier=[](const auto& x,const auto& y){return x.site<y.site;};
      auto end=std::is_sorted_until(a.begin(),a.end(),earlier);
      if (end==a.end()) return;
      // Acquisition strips are sorted individually. Their ranks usually
      // interleave at a change of temporal or frequency coordinate. Move
      // the contiguous spans between crossings as units. For arbitrary
      // unordered input abandon the merge before it costs a full sort.
      auto merge=[&] {
        using It=decltype(end);
        struct Part {It begin,end;};
        auto follows=[](const Part& x,const Part& y){return y.begin->site<x.begin->site;};
        std::vector<Part> heap;
        size_t budget=a.size()/64;
        for (It it=a.begin();it!=a.end();) {
          if (heap.size()>=budget) return false;
          heap.push_back({it,end});
          it=end;
          end=std::is_sorted_until(it,a.end(),earlier);
        }
        std::make_heap(heap.begin(),heap.end(),follows);
        std::remove_reference_t<decltype(a)> joined;
        joined.reserve(a.size());
        while (!heap.empty()) {
          if (!budget--) return false;
          std::pop_heap(heap.begin(),heap.end(),follows);
          auto [p,z]=heap.back();
          heap.pop_back();
          auto next=heap.empty() ? z : std::lower_bound(p+1,z,*heap.front().begin,earlier);
          joined.insert(joined.end(),p,next);
          if (next!=z) {
            heap.push_back({next,z});
            std::push_heap(heap.begin(),heap.end(),follows);
          }
        }
        a.swap(joined);
        return true;
      };
      if (!merge()) std::sort(a.begin(),a.end(),earlier);
    };
    if (wide) sort(full);
    else sort(pairs);
  }
  size_t seek(size_t first,U site) const {
    if (column) {
      auto end=size();
      while (first<end) {
        auto mid=first+(end-first)/2;
        if (column->at(mid).site<site) first=mid+1;
        else end=mid;
      }
      return first;
    }
    auto offset=[&](const auto& a) {
      return std::lower_bound(a.begin()+first,a.end(),site,
          [](auto e,U k){return e.site<k;})-a.begin();
    };
    return wide ? offset(full) : offset(pairs);
  }
  template<class F> void visit(F f) const {
    if (column) f(*column);
    else if (wide) f(full);
    else f(pairs);
  }
  void packed(char* dst) const {
    if (empty()) return;
    if (column) {
      column->each([&](U site,size_t start,size_t n) {
        for (size_t i=0;i<n;++i) {
          Entry item{site+i,int8_t(column->body()[start+i])};
          std::memcpy(dst,&item,sizeof(item));
          dst+=sizeof(item);
        }
      });
    } else if (wide) {
      std::memcpy(dst,full.data(),full.size()*sizeof(Entry));
    } else {
      for (auto row:pairs) {
        Entry item=row;
        std::memcpy(dst,&item,sizeof(item));
        dst+=sizeof(item);
      }
    }
  }
};
} // namespace enclosure
