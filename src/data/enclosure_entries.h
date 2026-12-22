// Internal storage for occupied site/value pairs. The public byte view
// and indexing semantics always use the complete 64-bit pair.
#pragma once
#include "enclosure_cursor.h"

namespace enclosure {
struct Entry {
  U site;
  I value;
  bool operator==(const Entry&) const = default;
};
struct NarrowEntry {
  uint32_t site;
  int32_t value;
  operator Entry() const {return {site,value};}
  bool operator==(const NarrowEntry&) const = default;
};

class List {
  std::vector<NarrowEntry> pairs;
  std::vector<Entry> full;
  bool wide=false;

  void promote() {
    full.reserve(pairs.size()+1);
    for (auto p:pairs) full.emplace_back(p.site,p.value);
    std::vector<NarrowEntry>().swap(pairs);
    wide=true;
  }

public:
  struct Cursor {
    const List* owner;
    size_t index;
    bool operator==(const Cursor&) const = default;
    Cursor& operator++() {++index;return *this;}
    Cursor operator++(int) {auto v=*this;++index;return v;}
    Entry operator*() const {return (*owner)[index];}
    struct Ref {
      Entry item;
      const Entry* operator->() const {return &item;}
    };
    Ref operator->() const {return {**this};}
  };

  Cursor begin() const {return {this,0};}
  Cursor end() const {return {this,size()};}
  bool compact() const {return !wide;}
  const NarrowEntry* narrow_data() const {return pairs.data();}
  size_t size() const {return wide ? full.size() : pairs.size();}
  bool empty() const {return !size();}
  Entry operator[](size_t i) const {
    return wide ? full[i] : Entry(pairs[i]);
  }
  Entry front() const {return (*this)[0];}
  Entry back() const {return (*this)[size()-1];}
  bool operator==(const List& b) const {
    if (wide==b.wide) return wide ? full==b.full : pairs==b.pairs;
    return false; // A promoted list retains at least one out-of-range pair.
  }
  void swap(List& other) {
    std::swap(wide,other.wide);
    pairs.swap(other.pairs);
    full.swap(other.full);
  }
  void reserve(size_t n) {
    if (wide) full.reserve(n);
    else pairs.reserve(n);
  }
  void push_back(Entry item) {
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
      if (!std::is_sorted(a.begin(),a.end(),earlier))
        std::sort(a.begin(),a.end(),earlier);
    };
    if (wide) sort(full);
    else sort(pairs);
  }
  size_t seek(size_t first,U site) const {
    auto offset=[&](const auto& a) {
      return std::lower_bound(a.begin()+first,a.end(),site,
          [](auto e,U k){return e.site<k;})-a.begin();
    };
    return wide ? offset(full) : offset(pairs);
  }
  template<class F> void visit(F f) const {
    if (wide) f(full);
    else f(pairs);
  }
  void packed(char* dst) const {
    if (empty()) return;
    if (wide) {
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
