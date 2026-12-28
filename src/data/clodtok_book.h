#pragma once
#include "ccctok.h"
#include "tile_device.h"

namespace cca {
static constexpr U32 kMaxPieceLen = 128; // longest published ctok v3 content piece

namespace clodtok {
struct Path {
  __int128 score;
  U64 value;                  // local start bits, or number of starts
  U16 order,middle;
};
}

// CCV1 dictionary methods:
//   0 = Literal (byte atoms 0..255)
//   1 = PathPiece-L (longest-last min-count)
//   2 = MinGram (tropical (min, +) semiring)
//   3 = reversible marked content without caps lock (v4.7 convention)
//   4 = reversible marked content with caps lock (v3 convention)
struct Vocab {
  U8               method    = 0;
  U32              size      = 0;
  U32              max_len   = 1;
  std::vector<U8>  pool;
  std::vector<U32> off;
  std::vector<I64> scores;
  std::vector<U8>  numeric; // 1 iff all bytes in piece are ASCII digits '0'..'9'

  // A word is traversed in the dictionary tie direction.
  // The first two symbols index a dense LUT. Descendants exist only
  // for observed extensions. Zero is never a compound dictionary ID.
  using Edge=tiles::Arc;
  U16 extended=0;
  // Third-byte projection of the trie. A row spans all 256 octets in
  // eight words. 0 = no match, 1 = two bytes, 2 = three, 3 = continue.
  std::vector<tiles::Thirds> thirds;
  U32 third(U32 j,U8 c) const {
    return U32((thirds[j-1].word[c>>5]>>(2*(c&31)))&3);
  }
  std::vector<U16> pairs;
  std::vector<Edge> arcs;
  std::vector<tiles::Successors> children;
  // The immutable pair dispatch is installed at dictionary load. Each
  // cache group reads one copy. Deep, sparse edges stay shared.
  std::vector<U16> cache_pairs;
  std::shared_ptr<void> device;
  const U16* table(size_t group) const {
    return group && group*pairs.size()<=cache_pairs.size()?
           cache_pairs.data()+(group-1)*pairs.size():pairs.data();
  }

  std::span<const U8> word(U32 id) const noexcept {
    return {pool.data() + off[id], off[id + 1] - off[id]};
  }
  static inline U32 pair_key(U8 a,U8 b) {return (U32(a)<<8)|b;}
  U32 extend(U32 parent,U8 c) const noexcept {
    const auto a=arcs[parent];
    const U32 g=1u<<(c>>5),b=1u<<(c&31);
    if(!(a.groups&g)) return 0;
    const auto e=children[a.child+std::popcount(a.groups&(g-1))];
    return e.bits&b?e.first+std::popcount(e.bits&(b-1)):0;
  }
  template<class ReadEntry>
  bool load_entries(U8 m, U32 n, ReadEntry&& read_entry) {
    if (m > 4 || n < 256 || n > 65536) return false;
    std::vector<U8>  new_pool;
    std::vector<U32> new_off(n + 1, 0);
    std::vector<U64> saved(n);
    std::vector<I64> new_scores(n);
    U32 scale=1;
    std::vector<U8>  new_numeric(n, 0);
    U32 new_max_len = 1;

    for (U32 i = 0; i < n; ++i) {
      std::span<const U8> bytes;
      U64 bits = 0;
      if (!read_entry(i, bytes, bits)) return false;
      const U32 len = U32(bytes.size());
      const U32 exponent=U32((bits>>52)&2047);
      if(!len || len>kMaxPieceLen || exponent==2047) return false;
      saved[i]=bits;scale=std::max(scale,exponent);
      // Strictly validate byte atoms 0..255!
      if (i < 256 && (len != 1 || bytes[0] != U8(i))) return false;
      if (i >= 256 && len == 1) return false;
      new_off[i] = U32(new_pool.size());
      new_pool.insert(new_pool.end(), bytes.begin(), bytes.end());
      bool all_digits = true;
      for (U32 k = 0; k < len; ++k) {
        if (bytes[k] < '0' || bytes[k] > '9') { all_digits = false; break; }
      }
      new_numeric[i] = all_digits ? 1u : 0u;
      new_max_len = std::max(new_max_len, len);
    }
    new_off[n] = U32(new_pool.size());

    // CCV1 stores IEEE binary64 bits. Extract sign, exponent and significand
    // once. The largest magnitude needs at most 62 bits, so adding any
    // addressable number of these integer weights fits a signed 128-bit sum.
    auto& team=tiles::Team::local();
    auto par=[&](size_t count,auto&& fn) {
      if(!count) return;
      tiles::Team::Scratch scratch(team);
      auto& w=team.resume();
      const auto workers=std::max<size_t>(1,team.size());
      const tiles::Grid grid{count,0,0,std::max<size_t>(1,tiles::ceil_div(count,workers*4)),64};
      tiles::map_tiles(w,grid,[&fn](tiles::Worker&,tiles::Size i){fn(size_t(i));},[](tiles::Worker&){});
      team.finish();
    };
    par(n,[&](size_t i) {
      const U64 bits=saved[i];
      const U32 e=U32((bits>>52)&2047);
      const U32 shift=scale-std::max<U32>(1,e);
      const U64 mantissa=(bits&((U64(1)<<52)-1))|(U64(e!=0)<<52);
      const I64 weight=shift>=64?0:I64((mantissa<<9)>>shift);
      new_scores[i]=(bits>>63)?-weight:weight;
    });
    // Number the two-byte roots before any descendants. At most n-256
    // roots exist, even in a book with 65,536 entries.
    std::vector<U16> starts(tiles::pair_entries);
    U32 roots=0;
    for(bool deep:{true,false}) {
      for(U32 id=256;id<n;++id) if((new_off[id+1]-new_off[id]>2)==deep) {
        auto* p=new_pool.data()+(m==1?new_off[id+1]-2:new_off[id]);
        auto& root=starts[m==1?pair_key(p[1],p[0]):pair_key(p[0],p[1])];
        if(!root) root=U16(++roots);
      }
      if(deep) extended=U16(roots);
    }
    struct Branch {U32 child,sibling;U16 id;U8 label;};
    std::vector<Branch> nodes(roots+1);
    for (U32 id=256;id<n;++id) {
      const auto a=new_off[id], b=new_off[id+1];
      const auto at=[&](U32 k){return new_pool[m==1?b-1-k:a+k];};
      U32 i=starts[pair_key(at(0),at(1))];
      for(U32 k=2;k<b-a;++k) {
        const auto x=at(k);
        U32 j=nodes[i].child;
        while (j && nodes[j].label!=x) j=nodes[j].sibling;
        if (!j) {
          j=U32(nodes.size());
          nodes.push_back({0,nodes[i].child,0,x});
          nodes[i].child=j;
        }
        i=j;
      }
      if (nodes[i].id) return false;
      nodes[i].id=U16(id);
    }
    pairs=std::move(starts);
    // Compile only occupied byte groups. The linked construction trie
    // dies here. A dictionary step needs two indexed loads and ranks.
    std::vector<U32> queue(roots+1);
    for(U32 i=1;i<=roots;++i) queue[i]=i;
    arcs.resize(nodes.size());children.assign(1,{});
    for(U32 j=1;j<queue.size();++j) {
      const auto& p=nodes[queue[j]];
      Edge out{0,p.id,0};
      if(p.child) {
        U32 masks[8]{},child[256];
        for(U32 k=p.child;k;k=nodes[k].sibling) {
          const U32 c=nodes[k].label;
          child[c]=k;
          masks[c>>5]|=1u<<(c&31);
          out.groups|=U16(1u<<(c>>5));
        }
        out.child=U32(children.size());
        for(U32 g=out.groups;g;g&=g-1) {
          const U32 i=std::countr_zero(g);
          children.push_back({masks[i],U32(queue.size())});
          for(auto bits=masks[i];bits;bits&=bits-1)
            queue.push_back(child[32*i+std::countr_zero(bits)]);
        }
      }
      arcs[j]=out;
    }
    thirds.resize(extended);
    par(extended,[&](size_t idx) {
      const U32 j=U32(idx+1);
      auto& row=thirds[idx];
      std::fill_n(row.word,8,arcs[j].id?0x5555555555555555ULL:0ULL);
      // Only an actual deeper path changes the prefix outcome.
      const auto a=arcs[j];
      auto p=a.child;
      for(U32 groups=a.groups;groups;groups&=groups-1) {
        auto& bits=row.word[std::countr_zero(groups)];
        auto e=children[p++];
        for(auto m=e.bits;m;m&=m-1) {
          auto shift=2*std::countr_zero(m);
          auto code=arcs[e.first++].child?U64(3):U64(2);
          bits=(bits&~(U64(3)<<shift))|(code<<shift);
        }
      }
    });
    const auto replicas=tiles::hardware().groups(tiles::hardware().workers)-1;
    cache_pairs.resize(replicas*pairs.size());
    par(replicas,[&](size_t j) {
      std::copy(pairs.begin(),pairs.end(),cache_pairs.begin()+j*pairs.size());
    });

    method      = m;
    size        = n;
    max_len     = new_max_len;
    pool        = std::move(new_pool);
    off         = std::move(new_off);
    scores      = std::move(new_scores);
    numeric     = std::move(new_numeric);
    credit.assign(size,0);
    par(size-256,[&](size_t idx) {
      const U32 id=U32(idx+256);
      __int128 diff=scores[id];
      for(U8 b:word(id)) diff-=scores[b];
      credit[id]=diff;
    });
    compile_powers();
    // Preserve comparisons of the exact signed credit, including the
    // numeric tie convention, in a single ordinal for two-edge covers.
    std::vector<U32> ids(size);
    for(U32 i=0;i<size;++i) ids[i]=i;
    std::sort(ids.begin(),ids.end(),[&](U32 a,U32 b){return credit[a]<credit[b];});
    priority.resize(size);
    U32 rank=0;
    for(U32 i=0;i<size;++i) {
      if(i && method!=1 && credit[ids[i-1]]<credit[ids[i]]) rank+=2;
      priority[ids[i]]=rank+U32(method<3 || !numeric[ids[i]]);
    }
    device=tiles::compile_table(pairs,thirds,arcs,children,off,priority,credit,pool);
    return true;
  }

  bool load_ccv1(std::span<const U8> raw) {
    if (raw.size() < 9 || std::memcmp(raw.data(), "CCV1", 4) != 0) return false;
    const U8 m = raw[4];
    const U32 n = load_le32(raw.data() + 5);
    size_t pos = 9;
    const bool ok = load_entries(m, n, [&](U32, std::span<const U8>& bytes, U64& bits) {
      if (pos + 12 > raw.size()) return false;
      const U32 len = load_le32(raw.data() + pos);
      bits = load_le64(raw.data() + pos + 4);
      pos += 12;
      if (len > raw.size() - pos) return false;
      bytes = raw.subspan(pos, len);
      pos += len;
      return true;
    });
    return ok && pos == raw.size();
  }

  struct Power {U32 offset,width;};
  std::array<Power,256> repeated{};
  std::vector<clodtok::Path> powers;
  void compile_powers();

  // Measure a covering against spelling every byte literally. A literal
  // contributes exactly (0,0). A matching word v contributes |v|-1
  // saved positions and its score minus the scores of its own bytes.
  std::vector<__int128> credit;
  std::vector<U32> priority;
  // Physical tile budget in bytes. A power of two exposes the leaf index
  // directly in the address while preserving arbitrary logical extents.
  size_t grain=std::bit_floor(std::max<size_t>(2*kMaxPieceLen,tiles::option("CCCTOK_TILE_BYTES",
      tiles::hardware().l1/8)));
};

} // namespace cca
