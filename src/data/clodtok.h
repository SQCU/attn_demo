// clodtok — dictionary spellings of the disclosures produced by ccctok.
#pragma once
#include "ccctok.h"
#include <optional>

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
      new_numeric[i] = std::all_of(bytes.begin(), bytes.end(), [](U8 b){return b >= '0' && b <= '9';}) ? 1u : 0u;
      new_max_len = std::max(new_max_len, len);
    }
    new_off[n] = U32(new_pool.size());

    // CCV1 stores IEEE binary64 bits. Extract sign, exponent and significand
    // once. The largest magnitude needs at most 62 bits, so adding any
    // addressable number of these integer weights fits a signed 128-bit sum.
    auto par=[](size_t count,auto&& fn) {
      tiles::map_scratch(count,64,[&fn](tiles::Worker&,tiles::Size i){fn(size_t(i));});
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
    size_t edge_cap = std::bit_ceil(std::max<size_t>(64, size_t(n) * 2));
    size_t edge_count = 0;
    std::vector<U64> edge_keys(edge_cap, 0);
    std::vector<U32> edge_vals(edge_cap, 0);
    auto edge_grow = [&]() {
      const size_t new_cap = edge_cap * 2, mask = new_cap - 1;
      std::vector<U64> nk(new_cap, 0);
      std::vector<U32> nv(new_cap, 0);
      for (size_t s = 0; s < edge_cap; ++s) {
        if (!edge_vals[s]) continue;
        size_t h = size_t(tiles::scramble(edge_keys[s])) & mask;
        while (nv[h]) h = (h + 1) & mask;
        nk[h] = edge_keys[s];
        nv[h] = edge_vals[s];
      }
      edge_keys = std::move(nk);
      edge_vals = std::move(nv);
      edge_cap = new_cap;
    };
    for (U32 id=256;id<n;++id) {
      const auto a=new_off[id], b=new_off[id+1];
      const auto at=[&](U32 k){return new_pool[m==1?b-1-k:a+k];};
      U32 i=starts[pair_key(at(0),at(1))];
      for(U32 k=2;k<b-a;++k) {
        const auto x=at(k);
        const U64 key = (U64(i) << 8) | U64(x);
        size_t mask = edge_cap - 1;
        size_t h = size_t(tiles::scramble(key)) & mask;
        while (edge_vals[h] && edge_keys[h] != key) h = (h + 1) & mask;
        U32 j = edge_vals[h];
        if (!j) {
          j=U32(nodes.size());
          nodes.push_back({0,nodes[i].child,0,x});
          nodes[i].child=j;
          if ((edge_count + 1) * 4 > edge_cap * 3) {
            edge_grow();
            mask = edge_cap - 1;
            h = size_t(tiles::scramble(key)) & mask;
            while (edge_vals[h]) h = (h + 1) & mask;
          }
          edge_keys[h] = key;
          edge_vals[h] = j;
          ++edge_count;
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
    device=tiles::compile_table(pairs,thirds,arcs,children,off,priority,credit,pool,rep_table);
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
  std::vector<U64> rep_table;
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


// One min-count dictionary product on borrowed, disclosed bytes.

namespace cca::clodtok {
using tiles::Arena;
using tiles::Bytes;
using tiles::Size;
using tiles::To;
using tiles::Worker;
using tiles::Range;
using tiles::Team;

struct alignas(128) Traffic {
    U64 tiles=0,blocks=0,starts=0,lookbehind=0,joins=0,triples=0;
    U64 tree_nodes=0,tree_cells=0,output=0,local_cells=0,max_cells=0;
    U64 unresolved=0,crossings=0,resolved=0;
    U64 components=0,paired=0,reused=0,pruned=0,contracted=0,air_leaves=0;
};

// One rank query identifies a byte even if every position within a
// word comes from a different page. No fragment walk or concatenation.
struct Input {
    using Part=tiles::SpanView;
    Bytes linear;
    Size size;
    Part* parts;
    tiles::SpanIndex* slot;
    Traffic* traffic;
    const U8* slab=nullptr;
    Traffic* meter(Worker& w) const {return traffic?traffic+w.id:nullptr;}

    const Part& at(Size i) const {
        const auto row=slot[i>>6];
        return parts[row.base+tiles::Register::rank(row.ends,i&63)];
    }
    const U8* contiguous(Size lo,Size hi) const {
        if(!slot) return linear.data()+lo;
        const auto& p=at(lo);
        return hi<=p.end?slab+(p.displacement+lo):nullptr;
    }
    U8 byte(Size i) const {
        if(!slot) return linear[i];
        const auto& p=at(i);
        return slab[p.displacement+i];
    }
    void index(Worker& w,tiles::ByteRun run,To<Size> done) {
        size=run.size;
        slab=w.team->pages().data();
        parts=w.output.array<Part>(run.leaves());
        const auto count=run.leaves();
        run.distribute(w,[this](Worker&,Size k,Size lo,tiles::Octets x) {
            parts[k]={uintptr_t(x.bytes.data())-uintptr_t(slab)-lo,lo+x.size()};
        },To<Size>::bind(w,[this,count,done](Worker& q,Size bytes) {
            tiles::Directory::index(q,q.output,parts,count,bytes,[this,done](Worker& r,tiles::SpanIndex* index) {
                slot=index;
                done(r,size);
            });
        }));
    }
};

inline U64 below(Size n) {return tiles::Register::below(unsigned(n));}
inline U64 bits(Size lo,Size hi) {return below(hi)&~below(lo);}
constexpr U16 absent=UINT16_MAX;
struct Product {
    Path* entries;
    U64 only;
    U16 rows,cols,middle;
    static Product forced(U64 x,U16 m=0) {return {nullptr,x,1,1,m};}
    static Product table(Arena& a,U32 l,U32 r) {
        return {a.array<Path>(l*r),0,U16(l),U16(r),0};
    }
    Path at(U32 i,U32 j) const {
        return entries?entries[i*cols+j]:Path{0,only,0,middle};
    }
    void ordinal(U32 i) const {
        auto* row=entries+i*cols;
        if(cols==1) {
            if(row->order!=absent) row->order=0;
            return;
        }
        if(cols==2) {
            const auto a=row[0].order,b=row[1].order;
            if(a!=absent) row[0].order=U16(b<a);
            if(b!=absent) row[1].order=U16(a<b);
            return;
        }
        std::pair<U16,U16> keys[kMaxPieceLen];
        U32 live=0;
        for(U32 b=0;b<cols;++b)
            if(row[b].order!=absent) keys[live++]={row[b].order,U16(b)};
        std::sort(keys,keys+live);
        for(U32 k=0,rank=0;k<live;++k) {
            if(k && keys[k].first!=keys[k-1].first) rank=k;
            row[keys[k].second].order=U16(rank);
        }
    }
};

template<bool Local> inline U64 count(U64 x) {
    if constexpr(Local) return std::popcount(x);
    else return x;
}
template<bool Local> inline void offer(Path& best,Path x) {
    if(best.order==absent || count<Local>(x.value)<count<Local>(best.value) ||
        (count<Local>(x.value)==count<Local>(best.value) &&
         (x.score>best.score || (x.score==best.score && x.order<best.order))))
        best=x;
}

// Both overhangs are fixed for a row/column pair. The left and right
// ranks compare the two paths in the book's tie direction.
template<bool Local>
inline Product join(Arena& a,Product left,Product right,Traffic* t,Path* result=nullptr) {
    auto combine=[](U64 x,U64 y){return Local?(x|y):(x+y);};
    if(t) {++t->joins;t->triples+=U64(left.rows)*left.cols*right.cols;}
    if(!left.entries && !right.entries)
        return Product::forced(combine(left.only,right.only));
    if constexpr(Local) {
        // Below a register split each child has a single consumer.
        // A closed factor adds a common score and a disjoint start set.
        // Its neighbour already has exactly the output shape.
        if(!result && (!left.entries || !right.entries)) {
            auto table=left.entries?left:right;
            auto common=left.entries?right.only:left.only;
            for(U32 k=0;k<U32(table.rows)*table.cols;++k)
                table.entries[k].value|=common;
            return table;
        }
    }
    const bool fixed=left.rows==1 && right.cols==1;
    Product z=result?Product{result,0,left.rows,right.cols,0}:
              fixed?Product::forced(0):Product::table(a,left.rows,right.cols);
    if(t && !fixed) t->local_cells+=z.rows*z.cols;
    if(left.cols==1) {
        for(U32 i=0;i<left.rows;++i) {
            auto l=left.at(i,0);
            for(U32 k=0;k<right.cols;++k) {
                auto r=right.at(0,k);
                z.entries[i*right.cols+k]={l.score+r.score,combine(l.value,r.value),
                    l.order==absent?absent:r.order,0};
            }
        }
        return z;
    }
    for(U32 i=0;i<left.rows;++i) {
        for(U32 k=0;k<right.cols;++k) {
            Path best{0,0,absent,0};
            for(U32 j=0;j<left.cols;++j) {
                auto l=left.at(i,j),r=right.at(j,k);
                if(l.order==absent || r.order==absent) continue;
                offer<Local>(best,{l.score+r.score,combine(l.value,r.value),
                                   U16(l.order*kMaxPieceLen+r.order),U16(j)});
            }
            if(fixed) return Product::forced(best.value,best.middle);
            z.entries[i*z.cols+k]=best;
        }
        z.ordinal(i);
    }
    return z;
}

// Compile the repeated-letter products for each symbol with a
// compound power in the actual dictionary. One row for each possible
// number of remaining starts in a register. No corpus statistics.
} // namespace cca::clodtok
inline void cca::Vocab::compile_powers() {
    using namespace clodtok;
    powers.clear();
    rep_table.assign(256,0);
    repeated.fill({});
    if(!method) return;
    struct Symbol {U32 width=0;Path* data=nullptr;};
    std::array<Symbol,256> built{};
    std::array<tiles::Arena,256> arenas;
    tiles::with_scratch([&](tiles::Team& team,tiles::Worker& w) {
        tiles::map_tiles(w,{256,0,0,1,64*16*sizeof(Path)},[&](tiles::Worker& lane,tiles::Size c) {
            U16 id[kMaxPieceLen]={U16(c)};
            U32 width=1;
            auto p=U32(pairs[pair_key(U8(c),U8(c))]);
            for(U32 i=1;p && i<max_len;++i,p=extend(p,U8(c))) {
                if((id[i]=arcs[p].id)) width=i+1;
            }
            if(width==1) return;
            auto& local=arenas[c];
            local.enter(lane.output);
            auto* edges=local.array<Path>(width*width);
            std::fill_n(edges,width*width,Path{0,0,absent,0});
            Product step{edges,0,U16(width),U16(width),0};
            for(U32 k=0;k<width;++k) {
                if(k) edges[k*width+k-1]={};
                if(!k || id[k]) edges[k]={method==1?0:credit[id[k]],1,
                    U16(k && method>=3 && numeric[id[k]]?kMaxPieceLen+k+1:kMaxPieceLen-k-1),0};
            }
            step.ordinal(0);
            auto* dst=local.array<Path>(64*width);
            std::copy_n(edges,width,dst);
            Product row{dst,0,1,U16(width),0};
            auto* cur=dst;
            for(U32 i=1;i<64;++i) {
                for(U32 k=0;k<width;++k) edges[k].value=U64(1)<<i;
                cur+=width;
                row=join<true>(local,row,step,nullptr,cur);
            }
            built[c]={width,dst};
        },[](tiles::Worker&){});
        team.finish();
        size_t total=0;
        for(U32 c=0;c<256;++c) if(built[c].width) {
            repeated[c]={U32(total),built[c].width};
            total+=64*built[c].width;
        }
        powers.resize(total);
        if(!total) return;
        auto& w2=team.resume();
        const tiles::Grid copy_grid{256,0,0,std::max<tiles::Size>(1,256/std::max<tiles::Size>(1,team.size())),64};
        tiles::map_tiles(w2,copy_grid,[&](tiles::Worker& lane,tiles::Size c) {
            if(!built[c].width) return;
            std::copy_n(built[c].data,64*built[c].width,powers.data()+repeated[c].offset);
            arenas[c].retire(lane.output);
        },[](tiles::Worker&){});
    });
    // Pack full repeated-symbol Path tables (score_lo, score_hi, starts, order) for AIR Cover & Frontiers.
    for(U32 c=0;c<256;++c) if(const auto [off,w]=repeated[c];w>=2) {
        const U64 table_off=U64(rep_table.size());
        const U64 is_num_sym=U64(method>=3 && c>='0' && c<='9');
        for(U32 i=0;i<64*w;++i) {
            const auto& p=powers[off+i];
            const unsigned __int128 u=static_cast<unsigned __int128>(p.score);
            rep_table.push_back(U64(u));
            rep_table.push_back(U64(u>>64));
            rep_table.push_back(p.value);
            rep_table.push_back(U64(p.order));
        }
        rep_table[c]=table_off|(U64(w)<<32)|(is_num_sym<<48);
    }
}
namespace cca::clodtok {

// A closed component has one entry and one exit. Its product only
// depends on the enclosed bytes and the immutable book for this tile.
// Reuse the result on byte equality, including length. No source span
// or cached result survives the tile. Only the occupied bitmap resets.
struct Overlaps {
    struct Key {U64 a,b;};
    struct Entry {Key key;U32 span;U32 mask;};
    U64 occupied[4];
    Entry row[256];
    static Key key(const U8* p,U32 n) {
        Key k;
        if(n<8) {
            U32 a,b;
            std::memcpy(&a,p,4);std::memcpy(&b,p+n-4,4);
            k={a,b};
        } else {
            std::memcpy(&k.a,p,8);std::memcpy(&k.b,p+n-8,8);
        }
        return k;
    }
    template<class F> U64 lookup(const U8* p,U32 n,Traffic* t,F compute) {
        auto k=key(p,n);
        U32 i=U32(((k.a^std::rotl(k.b,17)^n)*tiles::SPLITMIX64_GAMMA)>>56);
        U64 bit=U64(1)<<(i&63);
        auto& slot=row[i];
        if((occupied[i>>6]&bit) && slot.span==n && slot.key.a==k.a && slot.key.b==k.b) {
            if(t) ++t->reused;
            return slot.mask;
        }
        auto mask=compute();
        slot={k,n,U32(mask)};
        occupied[i>>6]|=bit;
        return mask;
    }
};

// A direction belongs to the vocabulary. Reverse views implement
// longest-last precedence without reversing the data or allocating IDs.
template<bool Reverse> struct Match {
    const Vocab& v;
    const Input& x;
    const U16* roots;
    const U8* ptr;
    Size begin,end;
    Traffic* meter;
    Overlaps* products=nullptr;
    Match(const Vocab& book,const Input& input,Worker& w,Size lo,Size hi):
        v(book),x(input),roots(v.table(w.group)),begin(lo),end(hi),meter(input.meter(w)) {
        ptr=Reverse?x.contiguous(x.size-hi,x.size-lo):x.contiguous(lo,hi);
    }
    U8 read(Size i) const {
        if(ptr && i>=begin && i<end) return ptr[Reverse?end-i-1:i-begin];
        return x.byte(Reverse?x.size-i-1:i);
    }
    U16 root(Size i) const {return roots[Vocab::pair_key(read(i),read(i+1))];}
    template<class F> [[gnu::always_inline]] inline void edges(Size i,U32 j,F f) const {
        for(U32 n=2;j;++n) {
            const auto& e=v.arcs[j];
            if(e.id) f(e.id,n);
            if(!e.child || i+n>=x.size) break;
            j=v.extend(j,read(i+n));
        }
    }
    U16 exact(Size i,Size n) const {
        if(n==1) return read(i);
        U32 j=root(i);
        for(Size k=2;k<n;++k) j=v.extend(j,read(i+k));
        return v.arcs[j].id;
    }
    U32 reach(Size s) const {
        if(!s || v.max_len==1 || !v.method) return 0;
        const Size lo=s-std::min(s,Size(v.max_len-1));
        if(meter) meter->lookbehind+=s-lo;
        Size far=s;
        for(Size i=lo;i<s;++i)
            edges(i,root(i),[&](U16,U32 n){far=std::max(far,i+n);});
        return U32(far-s);
    }
    U16 order(U16 id,U32 n) const {
        return U16(v.method>=3 && v.numeric[id]?kMaxPieceLen+n:kMaxPieceLen-n);
    }
};

struct Word {
    U64 starts,crossed,changes;
    U64 extents[std::bit_width(kMaxPieceLen-2)];
    U16 reach;
    U8 begin,end,overhang;
    U64 fixed;
    U32 length(U32 i) const {
        U32 n=0;
        for(unsigned k=0;k<std::size(extents);++k) n|=U32((extents[k]>>i)&1)<<k;
        return n+2;
    }
    template<bool R> void map(const Match<R>& x,Size base,U32 width) {
        starts=crossed=changes=0;reach=0;
        std::fill_n(extents,std::size(extents),0);
        if(x.meter) {++x.meter->blocks;x.meter->starts+=width;}
        if(!x.v.method || x.v.max_len==1) return;
        const U32 n=width-(base+width==x.x.size);
        U64 direct=0;
        auto hit=[&](U32 i,U16 root) {
            U32 longest=0;
            if(root>x.v.extended) {direct|=U64(1)<<i;return;}
            if(base+i+2<x.x.size) {
                const auto result=x.v.third(root,x.read(base+i+2));
                if(!result) return;
                if(result==1) {direct|=U64(1)<<i;return;}
                if(result==2) longest=3;
            }
            if(!longest) x.edges(base+i,root,[&](U16,U32 m){longest=m;});
            if(!longest) return;
            starts|=U64(1)<<i;
            for(U32 v=longest-2;v;v&=v-1) extents[std::countr_zero(v)]|=U64(1)<<i;
            crossed|=bits(i+1,i+longest);
            reach=std::max(reach,U16(i+longest));
        };
        for(U32 i=0;i<n;++i) {
            changes|=U64(x.read(base+i)!=x.read(base+i+1))<<i;
            if(auto j=x.root(base+i)) hit(i,j);
        }
        starts|=direct;crossed|=direct<<1;
        if(direct>>63) reach=std::max<U16>(reach,65);
    }

    template<bool R> Product power(Arena& a,const Match<R>& x,Size base,U32 lo,U32 hi,
                                   U32 rows,U32 cols) const {
        const auto c=x.read(base+lo);
        const auto [offset,width]=x.v.repeated[c];
        if(!width) return {};
        // Producer interiors can leave a short physical word even at
        // an internal seam. Its equality ballot covers only owned bytes.
        for(U32 k=hi;k<hi+cols-1;++k) if(x.read(base+k)!=c) return {};
        auto* dst=x.v.powers.data()+offset;
        auto p=Product::table(a,rows,cols);
        if(x.meter) x.meter->local_cells+=rows*cols;
        const U32 known=std::min(cols,width);
        for(U32 i=0;i<rows;++i) {
            auto* row=p.entries+i*cols;
            if(lo+i>=hi) {
                for(U32 j=0;j<cols;++j) row[j]={0,0,absent,0};
                row[lo+i-hi]={};
                continue;
            }
            const auto* prefix=dst+(hi-lo-i-1)*width;
            for(U32 j=0;j<known;++j) {
                auto y=prefix[j];y.value<<=lo+i;row[j]=y;
            }
            for(U32 j=known;j<cols;++j) row[j]={0,0,absent,0};
        }
        return p;
    }
    // One compound start s. At fixed exit zero the longest word ending
    // inside the interval dominates all shorter ones by token count.
    // Each positive exit fixes the word length, hence also its ID.
    // All entrances through s have the same alternatives and order.
    template<bool R> Product unit(Arena& a,const Match<R>& x,Size base,U32 lo,U32 hi,
                                   U32 rows,U32 cols,U64 hits) const {
        auto p=Product::table(a,rows,cols);
        if(x.meter) x.meter->local_cells+=rows*cols;
        auto* dest=p.entries;
        U32 shared=0;
        if(hits) {
            const U32 s=std::countr_zero(hits);
            shared=std::min(rows,s-lo+1);
            dest[0]={0,bits(lo,hi),kMaxPieceLen-1,0};
            for(U32 j=1;j<cols;++j) dest[j]={0,0,absent,0};
            x.edges(base+s,x.root(base+s),[&](U16 id,U32 n) {
                const U32 j=s+n>hi?s+n-hi:0;
                dest[j]={R?0:x.v.credit[id],bits(lo,hi)&~bits(s+1,s+n),x.order(id,n),0};
            });
            p.ordinal(0);
            for(U32 i=1;i<shared;++i) {
                const U64 prefix=bits(lo,lo+i);
                for(U32 j=0;j<cols;++j) {
                    auto e=dest[j];
                    e.value&=~prefix;
                    dest[i*cols+j]=e;
                }
            }
        }
        for(U32 i=shared;i<rows;++i) {
            const auto first=lo+i;
            auto* row=dest+i*cols;
            if(cols>1) for(U32 j=0;j<cols;++j) row[j]={0,0,absent,0};
            row[first>hi?first-hi:0]={0,bits(first,hi),0,0};
        }
        return p;
    }

    // Two tokens are a lower bound when the entire component is
    // absent from the book. Each internal cut fixes both of them.
    // Evaluate just the legal cuts. All candidates have distinct
    // first lengths, so a single order comparison breaks any tie.
    template<bool R> U64 pair_cover(const Match<R>& x,Size base,U32 l,U32 r) const {
        if(r-l>2*x.v.max_len) return 0;
        U32 best=0;
        U16 order=absent;
        __int128 score=0;
        auto trial=[&](U16 id,U32 n) {
            const U32 p=l+n,m=r-p;
            if(p>=r) return;
            if(m!=1 && (!(starts&(U64(1)<<p)) || length(p)!=m)) return;
            const auto candidate=R?0:x.v.credit[id]+x.v.credit[x.exact(base+p,m)];
            const U16 rank=n==1?U16(kMaxPieceLen-1):x.order(id,n);
            if(!best || candidate>score || (candidate==score && rank<order)) {
                best=p;score=candidate;order=rank;
            }
        };
        trial(0,1);
        x.edges(base+l,x.root(base+l),trial);
        return best?((U64(1)<<l)|(U64(1)<<best)):0;
    }

    // The independent product over connected overlap components
    // is bitwise union. Only components with competing starts can
    // contribute anything besides their first bit.
    template<bool R> U64 closed(Arena& a,const Match<R>& x,Size base,U32 lo,U32 hi) const {
        const auto cuts=bits(lo,hi)&~crossed;
        U64 selected=cuts;
        for(U64 overlap=starts&crossed&bits(lo,hi);overlap;) {
            const U32 first=std::countr_zero(overlap);
            const U32 l=std::bit_width(cuts&below(first))-1;
            const U64 tail=cuts&~below(first);
            const U32 r=tail?std::countr_zero(tail):hi;
            overlap&=~below(r);
            const auto n=length(l);
            if(n==r-l) continue;
            if(r-l==3) {
                // A competing start inside a three-byte component
                // leaves exactly two possible covers. Both cost two.
                bool left=true;
                if constexpr(!R) {
                    const auto a=x.exact(base+l,2),b=x.exact(base+l+1,2);
                    left=tiles::prefer_first(x.v.priority[a],x.v.priority[b]);
                }
                selected|=U64(1)<<(l+1+left);
                continue;
            }
            if(n==2 && !((r-l)&1)) {
                // No word longer than two and an even number of bytes
                // implies a unique optimum, pairs on alternating starts.
                U64 longer=0;
                for(auto e:extents) longer|=e;
                if(!(longer&bits(l,r))) {
                    selected|=(0x5555555555555555ULL<<(l&1))&bits(l,r);
                    continue;
                }
            }
            if(!(changes&bits(l,r-1))) {
                const auto run=x.v.repeated[x.read(base+l)];
                selected|=x.v.powers[run.offset+(r-l-1)*run.width].value<<l;
            } else if(!(starts&bits(first+1,r))) {
                // Two competing starts. Either the first covers the
                // second, or both use their longest compatible words.
                const auto m=length(first);
                U32 u=1;
                U16 id=0;
                if(first>l+1) x.edges(base+l,x.root(base+l),[&](U16 v,U32 k) {
                    if(l+k<=first) {u=k;id=v;}
                });
                const auto right=bits(l+u,first+1);
                bool longer=n-1>u+m-2;
                if(n-1==u+m-2) {
                    auto head=x.exact(base+l,n);
                    auto score=R?0:x.v.credit[head]-x.v.credit[id]-x.v.credit[x.exact(base+first,m)];
                    longer=score>0 || (score==0 && (x.v.method<3 || !x.v.numeric[head]));
                }
                selected|=longer?bits(l+n,r):right;
            } else {
                if(x.meter) ++x.meter->components;
                auto compute=[&] {
                    if(auto pair=pair_cover(x,base,l,r)) {
                        if(x.meter) ++x.meter->paired;
                        return pair>>l;
                    }
                    return split(a,x,base,l,r,1,1).only>>l;
                };
                const auto width=r-l;
                const auto* p=width<=16 && x.products?
                    (x.ptr?x.ptr+(R?x.end-base-r:base+l-x.begin):
                     R?x.x.contiguous(x.x.size-base-r,x.x.size-base-l):
                       x.x.contiguous(base+l,base+r)):nullptr;
                selected|=(p?x.products->lookup(p,width,x.meter,compute):compute())<<l;
            }
        }
        return selected;
    }

    template<bool R> Product reduce(Arena& a,const Match<R>& x,Size base,U32 lo,U32 hi,
                                      U32 rows,U32 cols) const {
        if(rows==1 && cols==1) return Product::forced(closed(a,x,base,lo,hi));
        const auto hits=starts&bits(lo,hi);
        if(!(hits&(hits-1))) return unit(a,x,base,lo,hi,rows,cols,hits);
        if(!(changes&bits(lo,hi-1))) {
            auto result=power(a,x,base,lo,hi,rows,cols);
            if(result.rows) return result;
        }
        return split(a,x,base,lo,hi,rows,cols);
    }
    template<bool R> Product split(Arena& a,const Match<R>& x,Size base,U32 lo,U32 hi,
                                   U32 rows,U32 cols) const {
        const auto hits=starts&bits(lo,hi);
        // Independent components split at an uncrossed byte boundary.
        // A connected overlap reduces by a middle-state product.
        U32 mid=(lo+hi)/2;
        {
            const U64 cuts=bits(lo+std::max(1u,rows-1),hi)&~crossed;
            if(cuts) mid=rows>1?std::countr_zero(cuts):std::bit_width(cuts)-1;
        }
        U32 far=std::max(mid,lo+rows-1);
        if(crossed&(U64(1)<<mid)) {
            for(U64 active=hits&below(mid);active;active&=active-1) {
                auto i=U32(std::countr_zero(active));
                far=std::max(far,i+length(i));
            }
        }
        U32 ports=far-mid+1;
        auto l=reduce(a,x,base,lo,mid,rows,ports);
        auto r=reduce(a,x,base,mid,hi,ports,cols);
        return join<true>(a,l,r,x.meter);
    }
};

struct Node {
    Product summary;
    Node* left;
    Node* right;
    Size start,stop;
    Node* interior=nullptr;
    tiles::WordChoice* choices=nullptr;
};

// The vector lowering of Match ends at the same 64-start relation
// as the direct AIR and tensor lowerings. All remaining products,
// split states and physical ranks use the common routed operations.
template<bool R> struct Ballots {
    const Vocab& book;
    Size n;
    Word* words;
    U32 first,last;
    Ballots(const Vocab& b,Worker& w,Size size):
        book(b),n(tiles::ceil_div(size,64)),words(w.temporary.array<Word>(n)) {}
    Size project(const Input& in,Worker& w,Size lo,Size hi,tiles::Selection* y) {
        auto* meter=in.meter(w);
        auto halo=Size(book.max_len-1);
        Match<R> x(book,in,w,lo-std::min(lo,halo),std::min(hi+halo,in.size));
        if(n>1) {
            x.products=w.temporary.array<Overlaps>(1);
            std::fill_n(x.products->occupied,4,0);
        }
        first=x.reach(lo);
        last=hi==in.size?0:(hi-lo)%64?x.reach(hi):UINT32_MAX;
        if(meter) ++meter->tiles;
        for(Size i=0;i<n;++i) {
            const Size s=lo+64*i;
            if(x.ptr) words[i].map(x,s,U32(std::min<Size>(64,hi-s)));
            else {
                const Match<R> view(book,in,w,s,std::min<Size>(s+64,in.size));
                words[i].map(view,s,U32(std::min<Size>(64,hi-s)));
            }
            auto& word=words[i];
            word.begin=word.overhang=0;word.end=U8(std::min<Size>(64,hi-s));word.fixed=0;
        }
        // Every seam reads the original relation. The components between
        // the nearest uncrossed boundaries are disjoint. Each result
        // contributes a prefix to one word and a suffix to its neighbour.
        for(Size i=1;i<n;++i) {
            auto incoming=ports(i)-1;
            if(!incoming) continue;
            if(meter) ++meter->crossings;
            auto& a=words[i-1];auto& b=words[i];
            const U64 left=~a.crossed&~below(ports(i-1)-1);
            const U64 right=~b.crossed&~below(incoming);
            const U32 l=std::bit_width(left),r=std::countr_zero(right);
            if(l<=r || r>b.end) continue;
            // The clipped component has at most 64 starts. Both ends
            // have one state. Its common credit cancels in all products.
            const U32 cut=l-1,shift=64-cut;
            auto align=[=](U64 low,U64 high){return (low>>cut)|(high<<shift);};
            Word join;
            join.starts=align(a.starts,b.starts);
            join.crossed=align(a.crossed,b.crossed|below(incoming));
            join.changes=align(a.changes,b.changes);
            for(unsigned j=0;j<std::size(join.extents);++j)
                join.extents[j]=align(a.extents[j],b.extents[j]);
            auto m=w.temporary.mark();
            auto starts=join.closed(w.temporary,x,lo+64*(i-1)+cut,0,shift+r);
            w.temporary.restore(m);
            a.end=U8(cut);b.begin=U8(r);
            a.fixed|=starts<<cut;b.fixed|=starts>>shift;
            a.overhang=U8(std::countr_zero((starts>>shift)|(U64(1)<<r)));
            if(meter) ++meter->resolved;
        }
        U32 running=0;
        bool complete=true;
        for(Size i=0;i<n;++i) {
            auto& word=words[i];
            const U32 entry=ports(i)-1,exit=ports(i+1)-1;
            const bool pending=(entry && !word.begin) || (exit && (word.end==64 || i+1==n));
            U64 mask=word.fixed;
            if(pending) complete=false;
            else {
                const auto interior=bits(word.begin,word.end);
                if(!(word.starts&word.crossed&interior)) mask|=interior&~word.crossed;
                else {
                    auto mark=w.temporary.mark();
                    mask|=word.closed(w.temporary,x,lo+64*i,word.begin,word.end);
                    w.temporary.restore(mark);
                }
            }
            y[i]={mask,running,U32(word.overhang)|(entry<<8)|(exit<<16)|(U32(pending)<<31)};
            running+=std::popcount(mask);
        }
        return complete?running:0;
    }
    U32 ports(Size i) const {
        if(!i) return 1+first;
        if(i==n && last!=UINT32_MAX) return 1+last;
        U32 far=std::max<U32>(64,words[i-1].reach);
        // The longest CCV1 word is 128 bytes. At most two earlier
        // register words, or the tile's initial overhang, can contribute.
        if(book.max_len>65) {
            auto prev=i>1?words[i-2].reach:first+64;
            if(prev>128) far=std::max(far,U32(prev-64));
        }
        return 1+far-64;
    }
};

struct Interval {
    Bytes input;
    Size role=0,dst=0,count=0;
    std::span<const U16> encoded{};
    Input* indexed=nullptr;
    Node* plan=nullptr;
    tiles::BitGrid* grid=nullptr;
    Size size() const {return indexed?indexed->size:input.size();}
    template<class F> void emit(F f) const {tiles::emit(dst,encoded,f);}
};

// At a physical split the logical positions remain relative to the whole
// disclosure. Each dispatch owns complete rows of the packed relation.
// Only the immutable dictionary and the lookahead cross a physical cut.
struct Sequence {
    using Kind=tiles::Kernel;
    static Size band(Size period,Kind kind=Kind::Match) {
        return tiles::Router::band(period,kind==Kind::Measure || kind==Kind::Expand?2:1);
    }
    // A dictionary operation sees the same two views on every runner.
    // Cost includes the immutable lookup and the packed result, independent
    // of whether the bytes come from a contiguous or indexed source.
    static tiles::Demand demand(const Worker& w,const tiles::BitGrid& g,Kind op,Size groups,Size n) {
        auto width=op==Kind::Match?Size(3):op==Kind::Select?Size(4):Size(8);
        auto work=op==Kind::Match?Size(32):op==Kind::Select?Size(20):
                  op==Kind::Measure?Size(8):Size(12);
        const Size alignment=op==Kind::Match?g.grain:1024;
        return {op,n,width*n,work*n,g.table!=nullptr,std::min(groups,w.team->size()),0,alignment};
    }
    static void bind(Worker& w,tiles::BitGrid& g,Kind op) {
        using namespace tiles;
        const auto& pages=w.team->pages();
        const bool inverse=op==Kind::Expand || op==Kind::Measure;
        auto x=g.index?strided(0,0,ceil_div(g.size,64),64,64,1):
               inverse?borrow(pages,g.source,g.size,1,2):
                       borrow(pages,g.source,g.size,1,1);
        auto y=op==Kind::Match?BufferView{}:
               op==Kind::Select?borrow(pages,g.dst,g.words,1,2):
               op==Kind::Measure?borrow(pages,g.dst,ceil_div(g.size,32),1,4):
                                 borrow(pages,g.dst,g.words,1,1);
        if(!g.views || g.views->phase!=w.team->phase()) {
            g.views=w.output.make<Arguments>();
            g.views->phase=w.team->phase();
            const auto port=bind_port(w,x,g.source);
            g.views->source=port.allocation;
            g.views->x=port.view;
            if(inverse) {
                auto rank=borrow(pages,g.offsets,ceil_div(g.size,32)+1,1,8);
                g.views->rank_view=rank;
                g.views->ranks=tiles::bind(w,rank,g.offsets);
            }
        }
        g.views->y=y;
        g.views->destination=tiles::bind(w,y,g.dst);
    }
    struct Completion {
        tiles::Router::Route route;
        Arena scratch{};
        Size remaining;
        void release(Worker& w) {
            w.arrived(remaining,[this](Worker&){route.complete();});
        }
    };
    struct Delivery {
        Completion* batch;
        Range span;
        bool mapped() const {return batch->route.engine!=tiles::Engine::Vector;}
    };
    struct Piece {
        tiles::BitGrid* grid;
        Range span;
        To<Delivery> fire;
        void (*cut)(Worker&,Piece&,Piece&);
        Piece* next=nullptr;
        Size length() const {return span.hi-span.lo;}
    };
    // A physical cut splits the original continuation by its existing
    // adjacent product. Match keeps the ordered relation. Placement and
    // the inverse add disjoint extents. The logical interval never moves.
    struct Sum {
        Size operator()(Worker&,Size a,Size b) const {return a+b;}
    };
    template<class Run,class T,class Join>
    struct Listener {
        Run run;
        To<T> out;
        Join join;
        void operator()(Worker& q,Delivery d) const {
            if(d.mapped()) {run(q,d,out);return;}
            run(q,d,To<T>::bind(q,[a=d.batch,send=out](Worker& u,T value) {
                a->release(u);
                send(u,value);
            }));
        }
        static void cut(Worker& q,Piece& left,Piece& right) {
            auto& p=*static_cast<Listener*>(left.fire.context);
            auto halves=p.out.fork(q,p.join);
            p.out=halves.first;
            right.fire=To<Delivery>::bind(q,Listener{p.run,halves.second,p.join});
        }
    };
    // The batch is a disjoint union of coordinate intervals. Work,
    // output and contraction have separate row counts. No sentinel
    // bytes or dictionary atoms separate the pieces.
    struct Batch {
        Size size,count,steps,threads,blocks,columns,filled;
        bool resident;
        Piece *first,*last;
        void add(const Batch& b) {
            size+=b.size;count+=b.count;steps+=b.steps;
            threads+=b.threads;blocks+=b.blocks;
            columns+=b.columns;filled+=b.filled;
        }
        static void merge(Batch& a,const Batch& b) {
            a.add(b);
            a.last->next=b.first;a.last=b.last;
        }
        bool compatible(const Batch& b) const {
            return resident && b.resident && first->grid->table==b.first->grid->table
                && threads+b.threads<=band(1024)*1024;
        }
        bool full() const {
            return !resident || threads>=band(1024)*1024 ||
                   count*(sizeof(tiles::Stripe)+sizeof(Piece))>=tiles::hardware().l1;
        }
        void fire(Worker& w,Completion* done,uint64_t ns=0) const {
            auto kind=done->route.kind;
            for(auto* p=first;p;) {
                auto* next=p->next;
                if(ns) {
                    auto& g=*p->grid;
                    auto& time=kind==Kind::Match || kind==Kind::Measure?g.map_ns:g.store_ns;
                    std::atomic_ref<uint64_t>(time).fetch_add(ns*p->length()/size,std::memory_order_relaxed);
                }
                p->fire(w,{done,p->span});
                p=next;
            }
        }
    };
    static Batch extent(Kind k,Piece* p,Size steps,bool internal,bool project=false) {
        using namespace tiles;
        auto n=p->length();
        auto width=k==Kind::Match?std::min<Size>(1024,p->grid->grain):1024;
        auto block=k==Kind::Match?steps:k==Kind::Measure?ceil_div(n,1024):0;
        auto rows=k==Kind::Measure && project?1024:k==Kind::Measure || k==Kind::Expand?32:64;
        auto live=k==Kind::Match?ceil_div(n,width):k==Kind::Measure?2*ceil_div(n,512):ceil_div(n,16);
        auto columns=k==Kind::Measure?block*4:k==Kind::Match?live:align(n,rows)/16;
        return {n,1,steps,align(n,rows),32*block,columns,live,
                internal,p,p};
    }
    static Size quantum(Kind op,const Piece& p) {
        return op==Kind::Match?p.grid->grain:op==Kind::Select?64:1024;
    }
    static Size units(Kind op,const Piece& p) {return tiles::ceil_div(p.length(),quantum(op,p));}
    static Batch face(Kind op,const Batch& input,Size pitch,Size& split) {
        using namespace tiles;
        Batch part{};
        part.first=input.first;part.resident=input.resident;
        for(auto* p=input.first;p;p=p->next) {
            Size room=pitch-part.columns;
            auto full=extent(op,p,units(op,*p),input.resident);
            if(full.columns>room) {
                Size q=quantum(op,*p);
                Size per=op==Kind::Match?ceil_div(q,1024):op==Kind::Measure?4:q/16;
                Size n=room/per;
                if(!n) break;
                split=n*q;
                auto head=*p;
                head.span.hi=head.span.lo+split;
                full=extent(op,&head,n,input.resident);
            }
            part.add(full);part.last=p;
            if(split || part.columns==pitch) break;
        }
        return part;
    }
    static void detach(Worker& w,Batch& rest,Batch prefix,Size split) {
        auto* p=prefix.last;
        if(split) {
            auto* tail=w.output.make<Piece>(*p);
            tail->span.lo+=split;
            p->span.hi=tail->span.lo;
            p->cut(w,*p,*tail);
            p->next=tail;
            if(p==rest.last) rest.last=tail;
            ++rest.count;
        }
        rest.first=std::exchange(p->next,nullptr);
        rest.size-=prefix.size;rest.count-=prefix.count;rest.steps-=prefix.steps;
        rest.threads-=prefix.threads;rest.blocks-=prefix.blocks;
        rest.columns-=prefix.columns;rest.filled-=prefix.filled;
    }
    static void dispatch(Worker& w,Batch batch,tiles::Router::Route choice) {
        using namespace tiles;
        auto& first=*batch.first->grid;
        const auto op=choice.kind;
        auto* signal=w.output.make<Completion>(choice,Arena{},batch.count);
        const auto e=signal->route.engine;
        if(e==Engine::Vector) {batch.fire(w,signal);return;}
        const bool projected=e==Engine::Ane;
        auto& storage=signal->scratch;
        storage.enter(w.output);
        auto& slab=w.team->pages();
        const bool match=op==Kind::Match;
        const bool measure=op==Kind::Measure;
        if(!batch.resident && batch.size==first.size) bind(w,first,op);
        auto* shapes=storage.array<Stripe>(batch.count);
        const auto extra=match?batch.count*(predecessor_rows(Size(first.longest),Size(1))+2):0;
        SpanDirectory primary(storage,batch.count==1?0:projected && measure?batch.blocks:batch.threads/32+extra);
        SpanDirectory secondary(storage,batch.count==1?0:batch.blocks/32);
        Size base=0,steps=0,bias=0,n=0;
        auto local=[&](const void* x){return x && byte_offset(slab,x)<slab.reserved()?byte_offset(slab,x):0;};
        for(auto* p=batch.first;p;p=p->next) {
            auto& g=*p->grid;
            auto width=match?ceil_div(p->length(),g.grain):0;
            auto row=extent(op,p,width,batch.resident,projected);
            U32* table=nullptr;
            if(match) {
                const Size left=predecessor_rows(Size(g.longest),Size(p->span.lo!=0));
                const Size right=2*Size(p->span.hi<g.size);
                row.threads+=32*(left+right);
                table=storage.array<U32>((row.threads/32)*(g.planes+4));
            }
            auto input=g.index?0:local(g.source);
            if(!batch.resident && !g.index) input=g.views->x.offset;
            shapes[n++]={g.size,match?p->length():g.words,U32(std::countr_zero(g.grain)),U32(g.reverse),
                         g.entries,U32(g.index!=nullptr),p->span.lo,g.planes,g.extended,g.longest,
                         U32(projected?devices().pool.columns:0),U32(base),U32(steps),U32(bias),
                         U32(batch.count),input,local(g.parts)>>3,local(g.index)>>3,local(g.selection)>>3,
                         local(g.offsets)>>3,match?local(table):local(g.dst),local(g.counts)>>3};
            base+=row.threads;steps+=row.blocks;bias+=row.columns;
            primary.end(base/32);secondary.end(steps/32);
        }
        auto* strips=storage.make<Stripes>(&first,shapes,primary.data,secondary.data,base,steps,batch.resident);
        Operation task{op,strips,0,batch.size};
        task.engine=e;task.columns=bias;
        auto x=borrow(slab,shapes,n,sizeof(Stripe)/8,8);
        devices().apply(w,x,{},task,[signal,batch](Worker& lane,const Operation& o) {
            signal->route.complete();
            signal->scratch.retire(lane.output);
            batch.fire(lane,signal,o.ns);
        });
    }
    static void submit(Worker& w,Batch batch,Kind op) {
        auto& pool=tiles::devices().pool;
        Size split=0;
        auto price=[&](const Batch& b){
            auto d=demand(w,*b.first->grid,op,b.steps,b.size);
            d.columns=b.columns;d.filled=b.filled;
            return d;
        };
        pool.schedule(batch,price,
            [&](const Batch& work,Size pitch){split=0;return face(op,work,pitch,split);},
            [&](Batch& rest,Batch prefix) {
                auto& g=*rest.first->grid;
                if(!rest.resident && rest.size==g.size) bind(w,g,op);
                detach(w,rest,prefix,split);
            },[&](Batch view,tiles::Demand,tiles::Router::Route r,bool){dispatch(w,view,r);});
    }
    template<class T,class Run,class Join=Sum>
    static void route(Worker& w,tiles::BitGrid& g,Kind op,Range r,Run run,To<T> out,Join join={}) {
        const auto& pages=w.team->pages();
        auto on_page=[&](const void* p){return !p || tiles::byte_offset(pages,p)<pages.reserved();};
        const bool internal=(g.index || on_page(g.source)) && on_page(g.dst) && on_page(g.offsets);
        using Receiver=Listener<Run,T,Join>;
        auto fire=To<Delivery>::bind(w,Receiver{run,out,join});
        auto* p=w.output.make<Piece>(&g,r,fire,&Receiver::cut);
        tiles::coalesce(w,op,extent(op,p,units(op,*p),internal),
            [op](Worker& q,Batch b){submit(q,b,op);});
    }
    template<class Local,class Done>
    static void inverse(Worker& w,tiles::BitGrid& g,Kind op,Local local,Done done) {
        constexpr Size block=32*32;
        const Size width=band(block,op),blocks=tiles::ceil_div(g.size,block);
        if(blocks>width && g.table) bind(w,g,op);
        tiles::adjacent(w,{0,blocks},width,
            [&g,op,local](Worker& q,Range r,To<Size> send) {
                Range ids{block*r.lo,std::min(g.size,block*r.hi)};
                route(q,g,op,ids,
                    [local](Worker& lane,Delivery d,To<Size> done){
                        const Range r{d.span.lo/block,tiles::ceil_div(d.span.hi,block)};
                        auto finish=[r,done](Worker& q){done(q,r.hi-r.lo);};
                        if(d.mapped()) finish(lane);
                        else local(lane,r,finish);
                    },send);
            },[](Worker&,Size a,Size b){return a+b;},
            To<Size>::bind(w,[done](Worker& q,Size){done(q);}));
    }
};

// Inverse of a tile of selected entries. A rank is charged once per 32
// entries. No per-ID offset array or list of separately expanded strings.
struct Expansion {
    static constexpr Size width=32;
    struct Directory {
        std::vector<Size> ranks;
        std::vector<U32> malformed;
        uint64_t device_ns=0;
    };
    std::span<const U16> ids;
    const Vocab* book;
    Size length(U16 id) const {
        return book && id<book->size?book->off[id+1]-book->off[id]:2;
    }
    Size measure(Size j,U32& bad) const {
        const auto first=j*width,last=std::min(ids.size(),first+width);
        Size n=0;
        bad=0;
        for(auto k=first;k<last;++k) {
            const auto id=ids[k];
            bad|=U32(!book || id>=book->size)<<(k-first);
            n+=length(id);
        }
        return n;
    }
    void write(Size j,U8* y) const {
        const auto first=j*width,last=std::min(ids.size(),first+width);
        for(auto k=first;k<last;++k) {
            const auto id=ids[k];
            if(book && id<book->size) {
                const auto bytes=book->word(id);
                if(bytes.size()==1) *y=bytes.front();
                else tiles::copy_bytes(y,bytes.data(),bytes.size());
                y+=bytes.size();
            } else {store_le16(y,id);y+=2;}
        }
    }
    // All callers, including the borrowed page reader, use one inverse.
    // Output is obtained from its owner after the block bases are known.
    template<class Reserve,class Done>
    void enqueue(Worker& lane,Size* offsets,U32* malformed,Reserve reserve,Done done) const {
        const auto groups=tiles::ceil_div(ids.size(),width);
        if(!groups) {offsets[0]=0;done(lane,Bytes{},0);return;}
        const auto blocks=tiles::ceil_div(groups,width);
        auto* counts=lane.output.array<Size>(blocks+1);
        auto& grid=*lane.output.make<tiles::BitGrid>();
        grid.table=book?book->device.get():nullptr;
        grid.entries=book?book->size:0;
        grid.source=ids.data();grid.size=ids.size();grid.offsets=offsets;
        grid.counts=counts;grid.dst=malformed;
        auto count=[op=*this,malformed](Size i){return op.measure(i,malformed[i]);};
        // Each block owns a base and 32 relative ranks. Either consumer
        // can place the absolute ranks, including the short final block.
        auto produce=[=,&grid,op=*this](Worker& q,Size total) {
            offsets[groups]=total;
            U8* dst=reserve(q,total);
            grid.words=total;grid.dst=dst;
            Sequence::inverse(q,grid,tiles::Kernel::Expand,
                [=](Worker& r,Range part,auto ready) {
                    const auto first=part.lo*width,stop=std::min(part.hi*width,groups);
                    tiles::map_tiles(r,{stop-first},[=](Worker&,Size j) {
                        const Size i=first+j;
                        offsets[i]+=counts[i/width];
                        op.write(i,dst+offsets[i]);
                    },ready);
                },[=,&grid](Worker& r){done(r,Bytes{dst,total},grid.map_ns+grid.store_ns);});
        };
        Sequence::inverse(lane,grid,tiles::Kernel::Measure,
            [=](Worker& q,Range part,auto ready) {
                tiles::map_tiles(q,{part.hi-part.lo},[=](Worker&,Size j) {
                    const Size i=part.lo+j;
                    counts[i]=tiles::rank_block({width*i,std::min(width*(i+1),groups)},offsets,count);
                },ready);
            },[=](Worker& q) {
                tiles::ranks(q,blocks,counts,produce);
            });
    }
    void into(Worker& lane,Bytes& output) const {
        const auto groups=tiles::ceil_div(ids.size(),width);
        auto* offsets=lane.output.array<Size>(groups+1);
        auto* malformed=groups?lane.output.array<U32>(groups):nullptr;
        enqueue(lane,offsets,malformed,[](Worker& q,Size n){return q.output.array<U8>(n);},
                [&output](Worker&,Bytes x,uint64_t){output=x;});
    }
    void apply(Directory& d,std::vector<U8>& y) const {
        const auto groups=tiles::ceil_div(ids.size(),width);
        d.ranks.resize(groups+1);
        d.malformed.resize(groups);
        if(!groups) {d.ranks[0]=0;d.device_ns=0;y.clear();return;}
        tiles::with_scratch([&](Team&,Worker& w) {
            enqueue(w,d.ranks.data(),d.malformed.data(),
                [&y](Worker&,Size n){y.resize(n);return y.data();},
                [&d](Worker&,Bytes,uint64_t ns){d.device_ns=ns;});
        });
    }
};

struct Scratch {
    Expansion::Directory directory;
    std::vector<Interval> pieces;
    std::vector<U8> marked;
};

inline void seam_rows(const tiles::Pages& slab,tiles::BufferView x,tiles::BufferView) {
    const auto& p=*tiles::row<tiles::PathProduct>(slab,x,0);
    auto ptr=[&](U64 off){return reinterpret_cast<Path*>(slab.data()+off);};
    Product a{ptr(p.left),0,U16(p.rows),U16(p.inner),0};
    Product b{ptr(p.right),0,U16(p.inner),U16(p.cols),0};
    auto* dst=ptr(p.output);
    Arena unbound;
    const auto result=join<false>(unbound,a,b,nullptr,dst);
    if(!result.entries) *dst=result.at(0,0);
}

struct WordInput {
    tiles::WordSource view;
    tiles::Port port;
    const Vocab* book;
    Input source;
};
template<bool R> inline void word_rows(Worker& w,tiles::BufferView tile,tiles::BufferView) {
    auto& s=w.team->pages();
    const auto& p=*tiles::row<tiles::PathProduct>(s,tile,0);
    const auto& in=*reinterpret_cast<const WordInput*>(s.data()+p.left);
    const auto& book=*in.book;
    const auto& src=in.source;
    Match<R> x(book,src,w,p.right,std::min<Size>(src.size,p.right+p.inner+book.max_len-1));
    x.meter=nullptr;
    Word atom;
    atom.map(x,p.right,p.inner);
    auto scratch=w.temporary.mark();
    auto z=atom.reduce(w.temporary,x,p.right,0,p.inner,p.rows,p.cols);
    auto* path=reinterpret_cast<Path*>(s.data()+p.output);
    auto* choices=reinterpret_cast<tiles::WordChoice*>(s.data()+p.order);
    for(U32 j=0;j<p.rows*p.cols;++j) {
        auto y=z.entries?z.entries[j]:z.at(0,0);
        choices[j]={y.value,0};
        y.value=std::popcount(y.value);path[j]=y;
    }
    w.temporary.restore(scratch);
}
inline void word_ranks(const tiles::Pages& s,tiles::BufferView tile,tiles::BufferView) {
    const auto& q=*tiles::row<tiles::WordRank>(s,tile,0);
    auto* out=reinterpret_cast<tiles::Selection*>(s.data()+q.selection);
    if(q.resolved) {
        auto& v=*reinterpret_cast<const tiles::WordChoice*>(s.data()+q.choice);
        *out={v.starts,q.base,q.overhang};
        return;
    }
    auto delta=q.base-out->rank;
    for(U32 j=0;j<q.count;++j) out[j].rank+=delta;
}

struct Position {U32 a,b;Size base;};
inline auto divide(const Node& p,Position start) {
    auto [a,b,base]=start;
    auto k=p.summary.at(a,b).middle;
    auto skip=p.left->summary.at(a,k).value;
    return std::pair{Position{a,k,base},Position{k,b,base+skip}};
}

// The input owner supplies either a contiguous span or an indexed
// collection of spans. Both use the same root, product and descent.
template<bool R> struct Partition {
    const Vocab& book;
    Interval& interval;
    Input source() const {
        if(interval.indexed) return *interval.indexed;
        return {interval.input,interval.input.size(),nullptr,nullptr,nullptr};
    }
    // Consume the immutable incidence result, independently of the
    // runner which found it. Only ambiguous words need port products.
    // Closed runs contribute their population and share a rank row.
    void resolve(Worker& w,Size start,Size end,To<Node*> done) const {
        using namespace tiles;
        const auto x=source();
        auto& g=*interval.grid;
        auto& slab=w.team->pages();
        auto* t=x.meter(w);
        const auto n=ceil_div(end-start,64);
        auto* input=w.output.make<WordInput>();
        auto addr=[&](const void* p){return p?byte_offset(slab,p):0;};
        input->view={x.size,0,addr(x.parts),addr(x.slot),book.size,U32(R)|(U32(x.slot!=nullptr)<<1)};
        input->book=&book;input->source=x;
        auto& port=input->port;
        if(x.slot) port.view=borrow(slab,slab.data(),1,1,1);
        else {
            port.view=borrow(slab,x.linear.data(),x.size,1,1);
            port.pointer=x.linear.data();
            if(port.view.base) {
                if(g.views) {
                    port.allocation=g.views->source;
                    port.view=g.views->x;
                } else if(g.table) port=bind_port(w,port.view,port.pointer);
            }
        }
        if(!port.view.base) {
            input->view.source=port.view.offset;
            port.view.offset=0;port.pointer=nullptr;
        }
        port.dictionary=g.table;
        struct Run {U32 lo;U16 count,rows,cols;bool contested;};
        auto* groups=w.output.array<Run>(n);
        Size runs=0;
        const auto* masks=g.selection+(start>>6);
        // An uncrossed port separates independent factors. A single
        // ambiguous component cannot reopen an already certified run.
        // Read one receipt per 64 starts. All trie planes have expired.
        for(Size lo=0;lo<n;) {
            auto hi=lo;
            U32 any=0;
            do any|=masks[hi++].overhang;
            while(hi<n && (masks[hi-1].overhang&0xff0000));
            bool open=(any>>31) || (masks[lo].overhang&0xff00) || (masks[hi-1].overhang&0xff0000);
            while(lo<hi) {
                if(open) {
                    auto m=masks[lo].overhang;
                    groups[runs++]={U32(lo),1,U16(1+((m>>8)&255)),U16(1+((m>>16)&255)),true};
                    ++lo;
                } else {
                    if(!runs || groups[runs-1].contested || groups[runs-1].count==32)
                        groups[runs++]={U32(lo),0,1,1,false};
                    auto& run=groups[runs-1];
                    auto count=std::min<Size>(32-run.count,hi-lo);
                    run.count+=count;lo+=count;
                }
            }
        }
        if(t) ++t->tree_nodes;
        auto finish=To<Node*>::bind(w,[done,start,end](Worker& q,Node* root) {
            auto* parent=q.output.make<Node>(root->summary,nullptr,nullptr,start,end);
            parent->interior=root;
            done(q,parent);
        });
        adjacent(w,{0,runs},1,
            [=](Worker& q,Range r,To<Node*> out) {
                const auto [offset,count,a,b,open]=groups[r.lo];
                const auto lo=start+64*offset,hi=std::min(end,lo+64*count);
                auto* next=q.output.make<Node>(Product{},nullptr,nullptr,lo,hi);
                if(!open) {
                    const auto& last=masks[offset+count-1];
                    next->summary=Product::forced(last.rank+std::popcount(last.starts)-masks[offset].rank);
                    out(q,next);
                    return;
                }
                const Size cells=Size(a)*b;
                auto* chosen=q.output.array<WordChoice>(cells);
                auto* dest=q.output.array<Path>(cells);
                auto& page=q.team->pages();
                auto* shape=q.output.make<PathProduct>(byte_offset(page,input),lo,byte_offset(page,dest),
                                        byte_offset(page,chosen),U32(a),U32(hi-lo),U32(b),0u);
                next->choices=chosen;
                if(auto* m=x.meter(q)) {++m->unresolved;m->tree_cells+=cells;}
                RowPool::offer_broadcast(q,Kernel::Settle,word_rows<R>,shape,cells,(hi-lo)*b,
                               hi-lo+cells*(sizeof(WordChoice)+sizeof(Path)),(hi-lo)*cells*64,
                    [=](Worker& lane) {
                        next->summary=cells==1?Product::forced(dest->value):Product{dest,0,a,b,0};
                        out(lane,next);
                    },&input->port,b>1?cells:0);
            },[op=*this](Worker& q,Node* l,Node* r,To<Node*> parent){
                op.product(q,l,r,parent);
            },finish);
    }
    void leaf(Worker& w,To<Node*> done,Size ordinal,bool mapped,Size origin,Size limit) const {
        const auto x=source();
        const auto start=ordinal*book.grain;
        const auto end=std::min(x.size,start+book.grain);
        auto mark=w.temporary.mark();
        auto* t=x.meter(w);
        if(t) t->local_cells=0;
        auto& grid=*interval.grid;
        Size view;
        if(mapped) {
            if(t) {
                ++t->air_leaves;++t->tiles;
                t->starts+=end-start;t->blocks+=tiles::ceil_div(end-start,64);
            }
            view=grid.offsets[ordinal];
        } else {
            Ballots<R> rows(book,w,end-start);
            view=rows.project(x,w,start,end,grid.selection+(start>>6));
            if(t) t->max_cells=std::max(t->max_cells,t->local_cells);
            w.temporary.restore(mark);
        }
        if(!view) {resolve(w,start,end,done);return;}
        const Size count=U32(view);
        // Only neighbours published in the same strip may drop a
        // mutually fixed boundary. No other strip's metadata is read.
        U32 a=U16(view>>32),b=U16(view>>48);
        if(a && start>origin && grid.offsets[ordinal-1]) a=0;
        if(b && ordinal+1<limit && grid.offsets[ordinal+1]) b=0;
        Product p=Product::forced(count);
        if(a || b) {
            p=Product::table(w.output,(a&255)+1,(b&255)+1);
            const auto cells=Size(p.rows)*p.cols;
            if(t) t->tree_cells+=cells;
            std::fill_n(p.entries,cells,Path{0,0,absent,0});
            p.entries[(a>>8)*p.cols+(b>>8)]={0,count,0,0};
        }
        if(t) {t->contracted+=mapped;++t->tree_nodes;}
        done(w,w.output.make<Node>(p,nullptr,nullptr,start,end));
    }
    // A nontrivial seam is a tropical matrix product. Outputs and
    // operands outlive submission. The parent fires when the selected
    // path and its row ordinal have both been published.
    void product(Worker& q,Node* l,Node* r,To<Node*> out) const {
        const auto a=l->summary,b=r->summary;
        auto* node=q.output.make<Node>(Product{},l,r,l->start,r->stop);
        const auto cells=Size(a.rows)*b.cols,triples=cells*a.cols;
        if(auto* t=source().meter(q)) {
            ++t->tree_nodes;
            ++t->joins;t->triples+=triples;
            if(cells>1) t->tree_cells+=cells;
        }
        if(!a.entries && !b.entries) {
            node->summary=Product::forced(a.only+b.only);
            out(q,node);
            return;
        }
        const auto& slab=q.team->pages();
        auto view=[&](Product p) {
            return tiles::byte_offset(slab,p.entries?p.entries:q.output.make<Path>(p.at(0,0)));
        };
        auto* dst=q.output.array<Path>(cells);
        auto order=b.cols>1?tiles::byte_offset(slab,q.output.array<U32>(cells)):0;
        auto* p=q.output.make<tiles::PathProduct>(view(a),view(b),tiles::byte_offset(slab,dst),
                                                order,U32(a.rows),U32(a.cols),U32(b.cols),0u);
        const Size touched=sizeof(Path)*(a.rows*a.cols+b.rows*b.cols+cells);
        tiles::RowPool::offer_broadcast(q,tiles::Kernel::Compose,seam_rows,p,cells,triples,touched,
                              triples*16+cells*b.cols,[=](Worker& w) {
            node->summary=cells==1?Product::forced(dst->value,dst->middle)
                                  :Product{dst,0,a.rows,b.cols,0};
            out(w,node);
        },nullptr,b.cols>1?cells:0);
    }
    void build(Worker& w,To<Size> done) const {
        auto x=source();
        const auto n=tiles::ceil_div(x.size,book.grain);
        if(!n) {interval.count=0;done(w,0);return;}
        auto& g=*(interval.grid=w.output.make<tiles::BitGrid>());
        g.table=book.device.get();g.source=x.linear.data();g.size=x.size;
        g.parts=x.parts;g.index=x.slot;g.reverse=R;g.grain=book.grain;
        g.planes=tiles::relation_width(book.max_len);
        g.entries=book.size;g.extended=book.extended;g.longest=book.method?book.max_len:1;
        g.offsets=w.output.array<Size>(n);
        const auto words=tiles::ceil_div(x.size,64);
        g.selection=w.output.array<tiles::Selection>(words);
        auto finish=[op=*this,done](Worker& q,Node* root) {
            op.interval.plan=root;
            op.interval.count=root->summary.only;
            done(q,op.interval.count);
        };
        auto middle=[op=*this](Worker& q,Node* l,Node* r,To<Node*> p){op.product(q,l,r,p);};
        auto reduce=[op=*this,middle](Worker& q,Range band,To<Node*> out,
                                      bool mapped) {
            tiles::adjacent(q,band,1,
                [op,mapped,origin=band.lo*op.book.grain,limit=band.hi](Worker& lane,Range r,To<Node*> emit) {
                    op.leaf(lane,emit,r.lo,mapped,origin,limit);
                },middle,out);
        };
        constexpr auto kind=tiles::Kernel::Match;
        const Size width=Sequence::band(g.grain);
        if(n>width && g.table) Sequence::bind(w,g,kind);
        tiles::adjacent(w,{0,n},width,[&g,reduce,middle](Worker& q,Range r,To<Node*> out) {
            Range bytes{r.lo*g.grain,std::min(g.size,r.hi*g.grain)};
            Sequence::route(q,g,kind,bytes,
                [&g,reduce](Worker& lane,Sequence::Delivery d,To<Node*> done) {
                    Range jobs{d.span.lo/g.grain,tiles::ceil_div(d.span.hi,g.grain)};
                    reduce(lane,jobs,done,d.mapped());
                },out,middle);
        },middle,To<Node*>::bind(w,finish));
    }
    void emit(Worker& w,Range r,U16* dst) const {
        const auto in=source();
        const auto& grid=*interval.grid;
        for(auto s=r.lo;s<r.hi;s+=64) {
            const auto stop=std::min(r.hi,s+64);
            const auto [mask,relative,receipt]=grid.selection[s>>6];
            const auto b=receipt&tiles::reach_mask;
            if(!mask) continue;
            const Match<R> x(book,in,w,s,stop);
            const auto base=grid.offsets[s/book.grain]+relative;
            if(mask==below(stop-s) && !b && x.ptr) {
                std::copy_n(x.ptr,stop-s,dst+(R?interval.count-base-(stop-s):base));
                continue;
            }
            for(auto active=mask;active;active&=active-1) {
                const auto lane=U32(std::countr_zero(active));
                const auto tail=active&(active-1);
                const Size end=tail?std::countr_zero(tail):stop-s+b;
                const auto k=base+tiles::Register::rank(mask,lane);
                dst[R?interval.count-1-k:k]=x.exact(s+lane,end-lane);
            }
        }
    }
    void place(Worker& w,U16* dst,To<Size> done) const {
        if(!interval.count) {done(w,0);return;}
        if(!dst) dst=w.destination.array<U16>(interval.count);
        interval.encoded={dst,interval.count};
        auto& grid=*interval.grid;
        grid.dst=dst;grid.words=interval.count;
        auto select=[op=*this,&grid](Worker& q,const Node* p,Position pos,To<Size> end){
            auto [a,b,base]=pos;
            grid.offsets[p->start/grid.grain]=base;
            const auto count=p->summary.at(a,b).value;
            if(auto t=op.source().meter(q)) t->output+=count;
            if(!p->interior) {end(q,count);return;}
            tiles::descend(q,p->interior,Position{a,b,0},divide,
                [&grid](Worker& u,const Node* x,Position port,To<Size> finish) {
                    using namespace tiles;
                    auto& slab=u.team->pages();
                    const auto n=ceil_div(x->stop-x->start,64);
                    auto* target=grid.selection+(x->start>>6);
                    const auto count=x->summary.at(port.a,port.b).value;
                    const auto index=port.a*x->summary.cols+port.b;
                    auto off=x->choices?byte_offset(slab,x->choices+index):0;
                    auto* rank=u.output.make<WordRank>(byte_offset(slab,target),off,U32(n),
                                      U32(port.base),port.b,U32(x->choices!=nullptr));
                    RowPool::offer_tiled(u,Kernel::WordRank,word_ranks,rank,1,n,n*sizeof(Selection)*2,n*2,
                         [=](Worker& t){finish(t,count);});
                },end);
        };
        constexpr auto kind=tiles::Kernel::Select;
        const Size strip=Sequence::band(grid.grain,kind)*grid.grain;
        grid.table=book.device.get();
        if(grid.size>strip && grid.table) Sequence::bind(w,grid,kind);
        tiles::descend(w,interval.plan,Position{},divide,
            [op=*this,select,dst,&grid](Worker& q,const Node* p,Position pos,To<Size> end) {
                const Range span{p->start,p->stop};
                tiles::descend(q,p,pos,divide,
                    select,To<Size>::bind(q,[=,&grid](Worker& r,Size n) {
                        Sequence::route(r,grid,kind,span,
                            [op,dst,n,origin=span.lo](Worker& lane,Sequence::Delivery d,To<Size> emit) {
                                auto span=d.span;
                                const Size total=span.lo==origin?n:0;
                                if(d.mapped()) {emit(lane,total);return;}
                                const auto grain=op.book.grain;
                                const auto leaves=tiles::ceil_div(span.hi-span.lo,grain);
                                tiles::map_tiles(lane,{leaves,0,0,1,grain*4},
                                    [=](Worker& r,Size j) {
                                        const auto lo=span.lo+j*grain;
                                        op.emit(r,{lo,std::min(span.hi,lo+grain)},dst);
                                    },[=](Worker& r){emit(r,total);});
                            },end);
                    }));
            },done,[strip](const Node& p){return p.stop-p.start<=strip;});
    }
};

inline void build(Worker& w,const Vocab& v,Interval& x,To<Size> done) {
    if(v.method==1) Partition<true>{v,x}.build(w,done);
    else Partition<false>{v,x}.build(w,done);
}
template<bool R> inline void build_batch_typed(Worker& w,const Vocab& v,std::span<Interval*> items,To<Size> done) {
    using Kind=tiles::Kernel;
    constexpr auto kind=Kind::Match;
    const Size limit=Sequence::band(1024)*1024;
    const Size count_limit=std::max<Size>(1,tiles::hardware().l1/(sizeof(tiles::Stripe)+sizeof(Sequence::Piece)));
    const auto& pages=w.team->pages();
    auto on_page=[&](const void* p){return !p || tiles::byte_offset(pages,p)<pages.reserved();};
    Size live=0;
    for(auto* ptr:items) if(ptr->size()) ++live;
    if(!live) {done(w,0);return;}
    auto* pending=w.output.make<Size>(live);
    auto* total=w.output.make<std::atomic<Size>>(Size(0));
    auto each_done=To<Size>::bind(w,[pending,total,done](Worker& q,Size n) {
        total->fetch_add(n,std::memory_order_relaxed);
        q.arrived(*pending,[total,done](Worker& r){done(r,total->load(std::memory_order_relaxed));});
    });
    Sequence::Batch batch{};
    auto flush=[&]() {
        if(!batch.first) return;
        Sequence::submit(w,batch,kind);
        batch={};
    };
    for(auto* ptr:items) {
        auto& interval=*ptr;
        Partition<R> op{v,interval};
        const auto x=op.source();
        const auto n=tiles::ceil_div(x.size,v.grain);
        if(!n) continue;
        auto& g=*(interval.grid=w.output.make<tiles::BitGrid>());
        g.table=v.device.get();g.source=x.linear.data();g.size=x.size;
        g.parts=x.parts;g.index=x.slot;g.reverse=R;g.grain=v.grain;
        g.planes=tiles::relation_width(v.max_len);
        g.entries=v.size;g.extended=v.extended;g.longest=v.method?v.max_len:1;
        g.offsets=w.output.array<Size>(n);
        g.selection=w.output.array<tiles::Selection>(tiles::ceil_div(x.size,64));
        const bool internal=(g.index || on_page(g.source)) && on_page(g.dst) && on_page(g.offsets);
        if(!internal || !g.table || n>Sequence::band(g.grain)) {
            op.build(w,each_done);
            continue;
        }
        auto finish=[op,each_done](Worker& q,Node* root) {
            op.interval.plan=root;
            op.interval.count=root->summary.only;
            each_done(q,op.interval.count);
        };
        auto middle=[op](Worker& q,Node* l,Node* r,To<Node*> p){op.product(q,l,r,p);};
        auto run=[op,&g,middle](Worker& lane,Sequence::Delivery d,To<Node*> out) {
            Range jobs{d.span.lo/g.grain,tiles::ceil_div(d.span.hi,g.grain)};
            tiles::adjacent(lane,jobs,1,
                [op,mapped=d.mapped(),origin=jobs.lo*op.book.grain,limit=jobs.hi](Worker& q,Range r,To<Node*> emit) {
                    op.leaf(q,emit,r.lo,mapped,origin,limit);
                },middle,out);
        };
        using Receiver=Sequence::Listener<decltype(run),Node*,decltype(middle)>;
        auto fire=To<Sequence::Delivery>::bind(w,Receiver{run,To<Node*>::bind(w,finish),middle});
        auto* piece=w.output.make<Sequence::Piece>(&g,Range{0,x.size},fire,&Receiver::cut);
        auto part=Sequence::extent(kind,piece,Sequence::units(kind,*piece),true);
        if(batch.first && (batch.threads+part.threads>limit || batch.count>=count_limit)) flush();
        if(!batch.first) batch=part;
        else Sequence::Batch::merge(batch,part);
    }
    flush();
}
inline void build_batch(Worker& w,const Vocab& v,std::span<Interval*> items,To<Size> done) {
    if(v.method==1) build_batch_typed<true>(w,v,items,done);
    else build_batch_typed<false>(w,v,items,done);
}
inline void place(Worker& w,const Vocab& v,Interval& x,U16* dst,To<Size> done) {
    if(v.method==1) Partition<true>{v,x}.place(w,dst,done);
    else Partition<false>{v,x}.place(w,dst,done);
}
template<bool R> inline void place_batch_typed(Worker& w,const Vocab& v,std::span<Interval*> items,
                                               std::span<U16*> dsts,To<Size> done) {
    using Kind=tiles::Kernel;
    constexpr auto kind=Kind::Select;
    const Size limit=Sequence::band(1024)*1024;
    const Size strip=Sequence::band(v.grain,kind)*v.grain;
    const Size count_limit=std::max<Size>(1,tiles::hardware().l1/(sizeof(tiles::Stripe)+sizeof(Sequence::Piece)));
    const auto& pages=w.team->pages();
    auto on_page=[&](const void* p){return !p || tiles::byte_offset(pages,p)<pages.reserved();};
    Size live=0;
    for(auto* ptr:items) if(ptr->count) ++live;
    if(!live) {done(w,0);return;}
    auto* pending=w.output.make<Size>(live);
    auto* total=w.output.make<std::atomic<Size>>(Size(0));
    auto each_done=To<Size>::bind(w,[pending,total,done](Worker& q,Size n) {
        total->fetch_add(n,std::memory_order_relaxed);
        q.arrived(*pending,[total,done](Worker& r){done(r,total->load(std::memory_order_relaxed));});
    });
    auto** batched=w.output.array<Interval*>(live);
    Size nb=0;
    for(Size k=0;k<items.size();++k) {
        auto& interval=*items[k];
        if(!interval.count) continue;
        U16* dst=(!dsts.empty() && dsts[k])?dsts[k]:w.destination.array<U16>(interval.count);
        interval.encoded={dst,interval.count};
        auto& g=*interval.grid;
        g.dst=dst;g.words=interval.count;g.table=v.device.get();
        const bool internal=(g.index || on_page(g.source)) && on_page(g.dst) && on_page(g.offsets);
        if(!internal || !g.table || g.size>strip) {
            Partition<R>{v,interval}.place(w,dst,each_done);
            continue;
        }
        batched[nb++]=&interval;
    }
    if(!nb) return;
    auto* ranks_left=w.output.make<Size>(nb);
    auto launch_select=[&v,batched,nb,limit,count_limit,each_done](Worker& q) {
        Sequence::Batch batch{};
        auto flush=[&]() {
            if(!batch.first) return;
            Sequence::submit(q,batch,kind);
            batch={};
        };
        for(Size k=0;k<nb;++k) {
            auto& interval=*batched[k];
            Partition<R> op{v,interval};
            auto& g=*interval.grid;
            U16* dst=static_cast<U16*>(g.dst);
            const Size n=interval.count;
            auto run=[op,dst,n](Worker& lane,Sequence::Delivery d,To<Size> emit) {
                const auto span=d.span;
                const Size tot=span.lo==0?n:0;
                if(d.mapped()) {emit(lane,tot);return;}
                const auto grain=op.book.grain;
                const auto leaves=tiles::ceil_div(span.hi-span.lo,grain);
                tiles::map_tiles(lane,{leaves,0,0,1,grain*4},
                    [=](Worker& r,Size j) {
                        const auto lo=span.lo+j*grain;
                        op.emit(r,{lo,std::min(span.hi,lo+grain)},dst);
                    },[=](Worker& r){emit(r,tot);});
            };
            using Receiver=Sequence::Listener<decltype(run),Size,Sequence::Sum>;
            auto fire=To<Sequence::Delivery>::bind(q,Receiver{run,each_done,{}});
            auto* piece=q.output.make<Sequence::Piece>(&g,Range{0,g.size},fire,&Receiver::cut);
            auto part=Sequence::extent(kind,piece,Sequence::units(kind,*piece),true);
            if(batch.first && (batch.threads+part.threads>limit || batch.count>=count_limit)) flush();
            if(!batch.first) batch=part;
            else Sequence::Batch::merge(batch,part);
        }
        flush();
    };
    auto rank_done=To<Size>::bind(w,[ranks_left,launch_select](Worker& q,Size) {
        q.arrived(*ranks_left,launch_select);
    });
    for(Size k=0;k<nb;++k) {
        auto& interval=*batched[k];
        Partition<R> op{v,interval};
        auto& grid=*interval.grid;
        auto select=[op,&grid](Worker& q,const Node* p,Position pos,To<Size> end) {
            auto [a,b,base]=pos;
            grid.offsets[p->start/grid.grain]=base;
            const auto count=p->summary.at(a,b).value;
            if(auto t=op.source().meter(q)) t->output+=count;
            if(!p->interior) {end(q,count);return;}
            tiles::descend(q,p->interior,Position{a,b,0},divide,
                [&grid](Worker& u,const Node* x,Position port,To<Size> finish) {
                    using namespace tiles;
                    auto& slab=u.team->pages();
                    const auto n=ceil_div(x->stop-x->start,64);
                    auto* target=grid.selection+(x->start>>6);
                    const auto count=x->summary.at(port.a,port.b).value;
                    const auto index=port.a*x->summary.cols+port.b;
                    auto off=x->choices?byte_offset(slab,x->choices+index):0;
                    auto* rank=u.output.make<WordRank>(byte_offset(slab,target),off,U32(n),
                                      U32(port.base),port.b,U32(x->choices!=nullptr));
                    RowPool::offer_tiled(u,Kernel::WordRank,word_ranks,rank,1,n,n*sizeof(Selection)*2,n*2,
                         [=](Worker& t){finish(t,count);});
                },end);
        };
        tiles::descend(w,interval.plan,Position{},divide,select,rank_done);
    }
}
inline void place_batch(Worker& w,const Vocab& v,std::span<Interval*> items,
                        std::span<U16*> dsts,To<Size> done) {
    if(v.method==1) place_batch_typed<true>(w,v,items,dsts,done);
    else place_batch_typed<false>(w,v,items,dsts,done);
}

using Intervals=std::span<Interval>;
inline Size role_grain() {return std::max<Size>(1,tiles::hardware().l1/(4*sizeof(Interval)));}

// Group only the scheduling of small roles. Every disclosure remains a
// hard cut. The group size, worker count and grouping of pages are free.
template<class Target,class Send>
Size assign(const Vocab& v,Intervals all,Size base,Target target,Send send,
            Team& team=Team::local(),tiles::Pages* retained=nullptr) {
    if(all.empty()) return 0;
    const auto stride=role_grain();
    auto group=[=](Size i){return all.subspan(i*stride,std::min(stride,all.size()-i*stride));};
    auto& first=team.begin(retained);
    auto finish=[=,&v](Worker& w,Node* tree) {
        U16* dst=target(tree->summary.only);
        tiles::descend(w,tree,Position{},divide,
            [=,&v](Worker& q,const Node* p,Position pos,To<Size> complete) {
                Size start=pos.base;
                auto row=group(p->start);
                auto* pending=q.output.make<Size>(row.size());
                auto done=To<Size>::bind(q,[=](Worker& lane,Size) {
                    lane.arrived(*pending,[=](Worker& r) {
                        send(r,row);
                        complete(r,p->summary.only);
                    });
                });
                for(auto& x:row) {
                    x.dst=base+start;
                    place(q,v,x,dst?dst+start:nullptr,done);
                    start+=x.count;
                }
            },To<Size>{nullptr,[](void*,Worker&,Size){}});
    };
    auto schedule=[=,&v](Worker& w,Range r,To<Node*> publish) {
        auto row=group(r.lo);
        auto* pending=w.output.make<Size>(row.size());
        auto done=To<Size>::bind(w,[=](Worker& q,Size) {
            q.arrived(*pending,[=](Worker& lane) {
                Size n=0;
                for(auto& x:row) n+=x.count;
                publish(lane,lane.output.make<Node>(Product::forced(n),nullptr,nullptr,r.lo,r.hi));
            });
        });
        for(auto& x:row) build(w,v,x,done);
    };
    auto merge=[](Worker& w,Node* l,Node* r) {
        auto p=Product::forced(l->summary.only+r->summary.only);
        return w.output.make<Node>(p,l,r,l->start,r->stop);
    };
    auto launch=[=](Worker& w) {
        tiles::adjacent(w,{0,tiles::ceil_div(all.size(),stride)},1,schedule,merge,
                        To<Node*>::bind(w,finish));
    };
    if(all.size()==1 && all.front().size()<=v.grain) launch(first);
    else first.submit(0,launch);
    team.finish();
    return all.back().dst+all.back().count-base;
}
inline void append(const Vocab& v,Intervals all,std::vector<U16>& ids) {
    const auto base=ids.size();
    assign(v,all,base,[&](Size n) {
        ids.resize(base+n);
        return ids.data()+base;
    },[](Worker&,Intervals){});
}
inline std::vector<U16> tile(const Vocab& v,Bytes x) {
    Interval part{x};
    std::vector<U16> ids;
    append(v,{&part,1},ids);
    return ids;
}
} // namespace cca::clodtok


// clodtok — dictionary spellings of the disclosures produced by ccctok.

namespace cca {

// ---------------------------------------------------------------------------
// 6. Reversible Land (0xF5..0xF9) Markers & Band-Limited Tropical Dictionary
// ---------------------------------------------------------------------------

static constexpr U8 kLandBow    = 0xF5; // 245
static constexpr U8 kLandEow    = 0xF6; // 246
static constexpr U8 kLandShift  = 0xF7; // 247
static constexpr U8 kLandCaps   = 0xF8; // 248
static constexpr U8 kLandEscape = 0xF9; // 249

enum LandKind : U8 { LAND_WORD = 0, LAND_PUNCT = 1, LAND_OTHER = 2 };

static inline unsigned land_utf8_trail(U8 b) noexcept {
  return (b < 194u || b > 244u) ? 0u : (b < 224u ? 1u : (b < 240u ? 2u : 3u));
}

static inline U32 land_scalar(std::span<const U8> s, size_t& i) noexcept {
  const U8 b = s[i++];
  if (b < 128) return b;
  const unsigned n = land_utf8_trail(b);
  if (!n || n > s.size() - i) return 0x110000u;
  U32 c = b & ((1u << (6u - n)) - 1u);
  for (unsigned j = 0; j < n; ++j) {
    const U8 x = s[i + j];
    if ((x & 192u) != 128u) return 0x110000u;
    c = (c << 6) | (x & 63u);
  }
  if ((n == 2 && c < 2048u) || (n == 3 && c < 65536u) ||
      (c >= 0xD800u && c <= 0xDFFFu) || c > 0x10FFFFu) return 0x110000u;
  i += n;
  return c;
}

static inline size_t land_put_buf(U8 dst[4], U32 c) noexcept {
  if (c < 128u) { dst[0] = U8(c); return 1; }
  const int count = c < 2048u ? 1 : (c < 65536u ? 2 : 3);
  dst[0] = U8((count == 1 ? 192u : (count == 2 ? 224u : 240u)) | (c >> (6 * count)));
  for (int k = 1; k <= count; ++k) dst[k] = U8(128u | ((c >> (6 * (count - k))) & 63u));
  return size_t(count + 1);
}

static inline void land_put(std::vector<U8>& out, U32 c) {
  U8 buf[4];
  const size_t n = land_put_buf(buf, c);
  out.insert(out.end(), buf, buf + n);
}

static inline U32 land_case_delta(U32 c, bool to_lower) noexcept {
  struct Range { U32 lo, hi, delta; bool stepped; };
  static constexpr Range kCases[] = {
      {'A', 'Z', 32, false}, {0xC0u, 0xD6u, 32, false}, {0xD8u, 0xDEu, 32, false},
      {0x100u, 0x12Eu, 1, true}, {0x132u, 0x136u, 1, true}, {0x139u, 0x147u, 1, true},
      {0x14Au, 0x176u, 1, true}, {0x179u, 0x17Du, 1, true},
      {0x391u, 0x3A1u, 32, false}, {0x3A3u, 0x3ABu, 32, false},
      {0x400u, 0x40Fu, 80, false}, {0x410u, 0x42Fu, 32, false},
  };
  for (const auto& r : kCases) {
    const U32 lo = to_lower ? r.lo : r.lo + r.delta;
    const U32 hi = to_lower ? r.hi : r.hi + r.delta;
    if (c >= lo && c <= hi && (!r.stepped || ((c - lo) & 1u) == 0u)) return r.delta;
  }
  return 0u;
}
static inline U32 land_upper_to_lower_delta(U32 c) noexcept { return land_case_delta(c, true); }
static inline bool land_is_upper(U32 c) noexcept { return land_case_delta(c, true) != 0u; }
static inline U32 land_to_lower(U32 c) noexcept { return c + land_case_delta(c, true); }
static inline U32 land_to_upper(U32 c) noexcept { return c - land_case_delta(c, false); }

static inline bool land_is_alpha(U32 c) noexcept {
  if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return true;
  if ((c >= 0xC0u && c <= 0xD6u) || (c >= 0xD8u && c <= 0xF6u) || (c >= 0xF8u && c <= 0x2AFu)) return true;
  if ((c >= 0x370u && c <= 0x52Fu) || (c >= 0x531u && c <= 0x587u)) return true;
  if ((c >= 0x5D0u && c <= 0x5EAu) || (c >= 0x620u && c <= 0x64Au)) return true;
  if ((c >= 0x904u && c <= 0x939u) || (c >= 0x3041u && c <= 0x3096u) || (c >= 0x30A1u && c <= 0x30FAu)) return true;
  return false;
}

static inline LandKind land_kind(U32 c) noexcept {
  if (c >= 0x10000u || (c >= 0x3400u && c <= 0x4DBFu) || (c >= 0x4E00u && c <= 0x9FFFu) ||
      (c >= 0xF900u && c <= 0xFAFFu) || (c >= 0xAC00u && c <= 0xD7A3u) ||
      c == 0x3005u || c == 0x3006u || (c >= 0x3031u && c <= 0x3035u) ||
      c == 0x303Bu || c == 0x303Cu) return LAND_OTHER;
  if (land_is_alpha(c)) return LAND_WORD;
  if (c > 32u && c < 127u && !(c >= '0' && c <= '9')) return LAND_PUNCT;
  return LAND_OTHER;
}

static inline bool land_is_contraction(std::span<const U8> run) noexcept {
  if (run.size() == 1)
    return run[0] == 's' || run[0] == 't' || run[0] == 'd' || run[0] == 'm';
  if (run.size() != 2) return false;
  return (run[0] == 'l' && run[1] == 'l') ||
         ((run[0] == 'r' || run[0] == 'v') && run[1] == 'e');
}

// Reversible UTF-8 content marking after Land (2026) / Claude 4.7 (0xF5..0xF9).
static inline void land_mark_into(std::span<const U8> s, bool capscode, std::vector<U8>& out) {
  out.clear();
  out.reserve(s.size() + (s.size() >> 2));
  bool space = false, apostrophe = false;
  for (size_t i = 0; i < s.size();) {
    const size_t a = i;
    U32 c = land_scalar(s, i);
    const LandKind role = land_kind(c);
    if (role == LAND_OTHER) {
      apostrophe = false;
      if (s[a] >= kLandBow && s[a] <= kLandEscape) out.push_back(kLandEscape);
      out.insert(out.end(), s.begin() + a, s.begin() + i);
      continue;
    }
    bool title = land_is_upper(c);
    bool all = capscode;
    size_t length = 0;
    for (;;) {
      const U32 lower = land_to_lower(c);
      const bool upper = land_is_upper(c);
      const bool invertible = upper && lower != c && land_to_upper(lower) == c && land_kind(lower) == LAND_WORD;
      title = title && (length ? !upper : invertible);
      all = all && invertible;
      ++length;
      if (i == s.size()) break;
      size_t next = i;
      c = land_scalar(s, next);
      if (land_kind(c) != role) break;
      i = next;
    }
    const auto run = s.subspan(a, i - a);
    const bool contracted = apostrophe && land_is_contraction(run);
    apostrophe = (run.size() == 1 && run[0] == '\'');
    const bool left = (role == LAND_WORD && !contracted) || (a > 0 && s[a - 1] == ' ');
    const bool right = (role == LAND_WORD) || (i < s.size() && s[i] == ' ');
    if (space && left && !out.empty()) out.pop_back(); // unique inter-run space
    space = false;
    all = all && (length >= 4);
    if (all || title) out.push_back(all ? kLandCaps : kLandShift);
    if (left) out.push_back(kLandBow);
    if (title || all) {
      size_t j = a;
      do { land_put(out, land_to_lower(land_scalar(s, j))); } while (all && j < i);
      out.insert(out.end(), s.begin() + j, s.begin() + i);
    } else {
      out.insert(out.end(), s.begin() + a, s.begin() + i);
    }
    if (right) out.push_back(kLandEow);
    if (right && i + 1 < s.size() && s[i] == ' ') {
      size_t k = i + 1;
      space = (land_kind(land_scalar(s, k)) != LAND_OTHER);
    }
  }
}

static inline std::vector<U8> land_mark(std::span<const U8> s, bool capscode = true) {
  std::vector<U8> out;
  land_mark_into(s, capscode, out);
  return out;
}

// Streaming, non-throwing reversible Land unmarker with exact decoded byte count.
struct LandUnmarker {
  U64  count       = 0;
  U64  produced    = 0;
  bool end         = false;
  bool one         = false;
  bool all         = false;
  bool last_word   = false;
  bool done        = false;
  bool malformed   = false;
  U8   pending[4]{};
  U8   pending_len = 0;

  void reset(U64 expected_count) noexcept {
    count = expected_count;
    produced = 0;
    end = one = all = last_word = malformed = false;
    done = (expected_count == 0);
    pending_len = 0;
  }

  void push(std::span<const U8> chunk, std::vector<U8>& out_decoded, std::vector<U8>& out_leftover) {
    if (done) {
      out_leftover.insert(out_leftover.end(), chunk.begin(), chunk.end());
      return;
    }
    U8 scratch[kMaxPieceLen + 4];
    std::span<const U8> s = chunk;
    if (pending_len > 0) {
      std::memcpy(scratch, pending, pending_len);
      std::memcpy(scratch + pending_len, chunk.data(), chunk.size());
      s = {scratch, pending_len + chunk.size()};
      pending_len = 0;
    }

    size_t i = 0;
    while (i < s.size() && !done) {
      if (produced >= count) {
        if (last_word) {
          if (s[i] == kLandEow) { ++i; done = true; break; }
          malformed = true;
          done = true;
          break;
        }
        done = true;
        break;
      }
      const U8 b = s[i];
      if (b == kLandShift || b == kLandCaps) {
        one = (b == kLandShift);
        all = (b == kLandCaps);
        ++i;
        continue;
      }
      if (b == kLandBow) {
        if (end) {
          out_decoded.push_back(' ');
          ++produced;
        }
        end = false;
        ++i;
        continue;
      }
      if (b == kLandEow) {
        end = true;
        one = all = false;
        ++i;
        continue;
      }
      end = false;
      if (b == kLandEscape) {
        if (i + 1 == s.size()) {
          pending[0] = kLandEscape;
          pending_len = 1;
          i = s.size();
          break;
        }
        out_decoded.push_back(s[i + 1]);
        ++produced;
        i += 2;
        last_word = false;
        one = false;
        continue;
      }
      const U64 left = count - produced;
      const size_t width = land_utf8_trail(b) + 1u;
      if (width > s.size() - i && (one || all || width <= left)) {
        const size_t rem = s.size() - i;
        std::memcpy(pending, s.data() + i, rem);
        pending_len = U8(rem);
        i = s.size();
        break;
      }
      std::span<const U8> win = s;
      if (!one && !all && left < s.size() - i) win = s.subspan(0, i + size_t(left));
      const size_t j = i;
      const U32 c = land_scalar(win, i);
      last_word = (land_kind(c) == LAND_WORD);
      U8 buf[4];
      const U8* src = s.data() + j;
      size_t n = i - j;
      if ((one || all) && last_word) {
        src = buf;
        n = land_put_buf(buf, land_to_upper(c));
      }
      if (produced + n > count) {
        malformed = true;
        out_decoded.insert(out_decoded.end(), src, src + size_t(count - produced));
        produced = count;
        done = true;
        break;
      }
      out_decoded.insert(out_decoded.end(), src, src + n);
      produced += n;
      one = false;
    }

    if (!done && produced >= count && !last_word) done = true;
    if (done && i < s.size()) {
      out_leftover.insert(out_leftover.end(), s.begin() + i, s.end());
    }
  }

  void flush_pending(std::vector<U8>& out_raw) {
    if (pending_len > 0) {
      out_raw.insert(out_raw.end(), pending, pending + pending_len);
      pending_len = 0;
      malformed = true;
    }
  }
};

// The open-ended form uses the same carry, case and escape states.
static inline bool land_unmark(std::span<const U8> s,std::vector<U8>& out) {
  out.clear();out.reserve(s.size());
  LandUnmarker reader;
  reader.reset(UINT64_MAX);
  std::vector<U8> tail;
  reader.push(s,out,tail);
  const auto valid=!reader.pending_len || reader.pending[0]!=kLandEscape;
  reader.flush_pending(out);
  return valid && tail.empty();
}

// Every emitted role is dictionary input. Container spans overlap their
// children and contribute nothing. Each physical role is a disclosure cut.
static inline bool spelling_span(const Span& s) noexcept {
  return is_leaf_span(s.kind) && s.wire_lo < s.wire_hi;
}

static inline bool marks_text(U8 method) noexcept { return method == 3 || method == 4; }

// Markers travel with their own word. In particular a byte pair that
// resembles EOW,BOW in an opaque span is just two ordinary octets there.
template<class Visit>
static inline void spelling_intervals(std::span<const U8> raw, bool is_text, U8 method,
                                      clodtok::Scratch& work, Visit&& visit) {
  if (raw.empty()) return;
  if (!is_text || !marks_text(method)) {
    visit(raw, false);
    return;
  }
  land_mark_into(raw, method == 4, work.marked);
  const std::span<const U8> text(work.marked);
  size_t start = 0;
  auto cut = [&](size_t end) {
    if (end > start) visit(text.subspan(start,end-start), true);
    start = end;
  };
  bool cased = false;
  for (size_t i = 0; i < text.size(); ++i) {
    const U8 b = text[i];
    if (b == kLandBow) cut(i-size_t(cased));
    if (b == kLandEow) cut(i+1);
    if (b == kLandEscape) ++i;
    cased = b == kLandShift || b == kLandCaps;
  }
  cut(text.size());
}

template<class Visit>
static inline void spelling_intervals(const Forest& f, const Span& s, U8 method,
                                      clodtok::Scratch& work, Visit&& visit) {
  if (!spelling_span(s)) return;
  const auto raw = std::span<const U8>(f.wire).subspan(s.wire_lo, s.wire_hi-s.wire_lo);
  const bool text = s.kind == SPAN_VALUES && marks_text(method) && is_text_u8_enclosure(f,s.owner);
  spelling_intervals(raw, text, method, work, visit);
}

// One complete, explicitly typed field, without ccctok framing.
static inline void append_content(std::span<const U8> raw, bool text, const Vocab& vocab,
                                  clodtok::Scratch& work, std::vector<U16>& ids) {
  work.pieces.clear();
  spelling_intervals(raw,text,vocab.method,work,[&](std::span<const U8> interval, bool) {
    work.pieces.push_back({interval});
  });
  clodtok::append(vocab,work.pieces,ids);
}

static inline void expand_content(std::span<const U16> ids, bool text, const Vocab& vocab,
                                  clodtok::Scratch& work, std::vector<U8>& raw) {
  const bool marked = text && marks_text(vocab.method);
  auto& buffer = marked ? work.marked : raw;
  clodtok::Expansion{ids,&vocab}.apply(work.directory,buffer);
  if (marked) land_unmark(buffer,raw);
}

// A writer can supply its declarations directly. An external CCC wire
// supplies the identical intervals from the reader. Both use the same
// schedule, including structural words and the text marking operation.
template<class Roles,class Declare,class Finish>
static inline auto prepare_roles(std::span<const U8> wire,const Roles& spans,
                                          const Vocab& vocab,Declare declare,Finish finish) {
  auto collect_span = [&](size_t i, clodtok::Scratch& work, auto&& get_storage) {
    const auto& s=spans[i];
    if(!is_leaf_span(s.kind) || s.wire_lo==s.wire_hi) return;
    const auto bytes=wire.subspan(s.wire_lo,s.wire_hi-s.wire_lo);
    U8* copy=nullptr;
    spelling_intervals(bytes,s.kind==SPAN_VALUES && declare(s),vocab.method,work,[&](auto b,bool marked) {
      if(marked) {
        if(!copy) {
          copy=get_storage().arena().template array<U8>(work.marked.size());
          tiles::copy_bytes(copy,work.marked.data(),work.marked.size());
        }
        b={copy+(b.data()-work.marked.data()),b.size()};
      }
      work.pieces.push_back({b,i});
    });
  };
  const size_t n = spans.size();
  auto& team = tiles::Team::local();
  const size_t chunks = std::min(n, std::max<size_t>(1, team.size() * 4));
  if (n < 64 || chunks == 1) {
    clodtok::Scratch work;
    std::optional<tiles::Storage> stable;
    auto get_storage = [&]() -> tiles::Storage& {
      if (!stable) stable.emplace();
      return *stable;
    };
    for(size_t i=0;i<n;++i) collect_span(i, work, get_storage);
    return finish(std::span<clodtok::Interval>(work.pieces));
  }
  struct Bucket {
    clodtok::Scratch work;
    std::optional<tiles::Storage> stable;
    size_t off = 0;
  };
  std::vector<Bucket> buckets(chunks);
  const size_t stride = tiles::ceil_div(n, chunks);
  {
    tiles::Team::Scratch scratch(team);
    auto& w = team.resume();
    const tiles::Grid grid{chunks, 0, 0, 1, 64};
    tiles::map_tiles(w, grid, [&](tiles::Worker&, tiles::Size c) {
      const size_t lo = c * stride, hi = std::min(n, lo + stride);
      auto& b = buckets[c];
      auto get_storage = [&]() -> tiles::Storage& {
        if (!b.stable) b.stable.emplace();
        return *b.stable;
      };
      for (size_t i = lo; i < hi; ++i) collect_span(i, b.work, get_storage);
    }, [](tiles::Worker&) {});
    team.finish();
  }
  size_t total = 0;
  for (auto& b : buckets) { b.off = total; total += b.work.pieces.size(); }
  std::vector<clodtok::Interval> pieces(total);
  if (total) {
    tiles::Team::Scratch scratch(team);
    auto& w = team.resume();
    const tiles::Grid grid{chunks, 0, 0, 1, sizeof(clodtok::Interval)};
    tiles::map_tiles(w, grid, [&](tiles::Worker&, tiles::Size c) {
      const auto& src = buckets[c].work.pieces;
      if (!src.empty()) std::copy(src.begin(), src.end(), pieces.data() + buckets[c].off);
    }, [](tiles::Worker&) {});
    team.finish();
  }
  return finish(std::span<clodtok::Interval>(pieces));
}
template<class Roles,class Declare,class Report>
static inline std::vector<U16> spell_roles(std::span<const U8> wire,const Roles& spans,
                                          const Vocab& vocab,Declare declare,Report report) {
  return prepare_roles(wire,spans,vocab,declare,[&](auto pieces) {
    std::vector<U16> ids;
    clodtok::append(vocab,pieces,ids);
    size_t at=0,count=0;
    for(size_t i=0;i<spans.size();++i) {
      const auto before=count;
      while(at<pieces.size() && pieces[at].role==i) count+=pieces[at++].count;
      report(spans[i],before,count,std::span<const U16>(ids).subspan(before,count-before));
    }
    return ids;
  });
}
template<class Report>
static inline std::vector<U16> encode_ids(const Forest& f,const Vocab& v,Report report) {
  return spell_roles(f.wire,f.spans,v,[&](const Span& s){return is_text_u8_enclosure(f,s.owner);},
    [&](const Span& s,size_t lo,size_t hi,auto){report(s,lo,hi);});
}
template<class Report>
static inline std::vector<U16> encode_written(std::span<const U8> bytes,const Written& emitted,
                                             const Vocab& v,Report report) {
  return spell_roles(bytes,emitted.spans,v,[](const auto& r){return r.text;},report);
}
static inline std::vector<U16> encode_ids(const Forest& f, const Vocab& vocab) {
  return encode_ids(f,vocab,[](const Span&,size_t,size_t){});
}

// Every ID expands in the ordinary byte reader. Only a crossing of an
// actual cut is misplaced. At a completed span use the encoder's own rule
// to distinguish another spelling from another wire.
class IDTransducer {
  const Vocab* vocab_;
  Transducer tx_;
  bool audit_;
  U64 bad_ids_ = 0, bad_compounds_ = 0, noncanonical_spans_ = 0, tokens_pushed_ = 0;
  std::vector<U64> handoff_positions_;
  clodtok::Scratch work_;
  std::vector<U16> seen_, expected_;
  ScopeTrace keys_;
  bool text_open_ = false;
  LandUnmarker unmarker_;
  std::vector<U8> decoded_, extra_, expanded_;

  void completed(bool malformed) {
    if (!audit_ || !vocab_) return;
    const Span& s = tx_.last_leaf();
    if (s.kind != SPAN_LITERAL) {
      expected_.clear();
      const Forest& f=tx_.forest();
      append_content(std::span<const U8>(f.wire).subspan(s.wire_lo,s.wire_hi-s.wire_lo),
                     s.kind==SPAN_VALUES && is_text_u8_enclosure(f,s.owner),*vocab_,work_,expected_);
      if (malformed || expected_ != seen_) {
        ++noncanonical_spans_;
        tx_.mark_enclosure_noncanonical(s.parent ? s.owner : kNoParent);
      }
    }
    seen_.clear();
  }

  void apply_audit_flags(Forest& f) const noexcept {
    if (text_open_ && !unmarker_.done && unmarker_.produced >= unmarker_.count) {
      f.pending = true;
      if (!f.spans.empty()) f.spans[0].flags &= U8(~FLAG_INTACT);
    }
    f.invalid_ids = bad_ids_;
    f.misplaced_compounds = bad_compounds_;
    f.noncanonical_spans = noncanonical_spans_;
    if ((bad_ids_ || bad_compounds_ || noncanonical_spans_) && !f.spans.empty())
      f.spans[0].flags &= U8(~FLAG_INTACT);
  }

public:
  explicit IDTransducer(const Vocab* vocab, bool audit = true)
      : vocab_(vocab), tx_(audit), audit_(audit) {}

  U16 current_scope_u16() const noexcept { return tx_.current_scope_u16(); }
  bool awaiting_values() const noexcept { return tx_.in_values_frame(); }
  U64 wire_size() const noexcept { return tx_.forest().wire.size(); }
  U64 tokens_pushed() const noexcept { return tokens_pushed_; }
  U64 handoff_count() const noexcept { return handoff_positions_.size(); }
  const std::vector<U64>& handoff_positions() const noexcept { return handoff_positions_; }

  // Word-width views and contiguous batches enter through the same
  // release function. The offsets are for the raw expansion, before
  // text case and escape controls. A partial word keeps its own scope.
  template<class Observe>
  void push_spans(std::span<const U16> ids,Observe observe) {
    if(ids.empty()) return;
    const clodtok::Expansion x{ids,vocab_};
    constexpr size_t W=clodtok::Expansion::width;
    auto& d=work_.directory;
    x.apply(d,expanded_);
    const auto bytes=std::span<const U8>(expanded_);
    size_t p=0,i=0,next=0;
    auto next_bad=[&](size_t after) {
      for(size_t j=after/W;j<d.malformed.size();++j) {
        U32 bits=d.malformed[j];
        if(j==after/W) bits&=UINT32_MAX<<(after%W);
        if(bits) return j*W+size_t(std::countr_zero(bits));
      }
      return ids.size();
    };
    size_t bad=next_bad(0);
    while(p<bytes.size()) {
      const bool start=p==next;
      const auto first=i;
      const U16 scope=current_scope_u16();
      const auto at=wire_size();
      const bool values=awaiting_values();
      size_t edge=start?p+x.length(ids[i]):next;
      const bool invalid=start && i==bad;
      if(invalid) {
        ++bad_ids_;
        tx_.mark_enclosure_noncanonical(tx_.current_enc_idx());
        bad=next_bad(i+1);
      }
      if(!text_open_ && vocab_ && marks_text(vocab_->method) &&
          tx_.in_values_frame() && tx_.current_enclosure_is_text_u8()) {
        text_open_=true;
        unmarker_.reset(tx_.current_values_rem());
      }
      bool complete=false,malformed=false;
      if(text_open_) {
        decoded_.clear();extra_.clear();
        unmarker_.push(bytes.subspan(p,edge-p),decoded_,extra_);
        tx_.feed(decoded_);
        p=edge-extra_.size();
        if(unmarker_.done) {
          text_open_=false;
          complete=true;malformed=unmarker_.malformed;
        }
      } else {
        // Claims disclose a fixed-size run. Stop at an unknown control
        // byte or an invalid ID, which must be interpreted in context.
        if(start && !invalid) {
          auto count=std::min<U64>(bytes.size()-p,tx_.released_bytes());
          size_t limit=p+count;
          if(bad!=ids.size()) limit=std::min(limit,d.ranks[bad/W]);
          edge=std::max(edge,limit);
          // A partial last word is consumed in the next frame only
          // when a genuine role boundary lies inside that word.
        }
        const auto before=tx_.last_leaf().wire_hi;
        p+=tx_.consume(bytes.subspan(p,edge-p),true);
        complete=tx_.last_leaf().wire_hi!=before;
      }
      if(start) {
        if(i+W<=ids.size() && d.ranks[i/W+1]<=p) {
          const size_t group=std::upper_bound(d.ranks.begin()+i/W,d.ranks.end(),p)-d.ranks.begin()-1;
          i=std::min(ids.size(),group*W);
          next=d.ranks[group];
        }
        // Also account for an action which closed a pending text word
        // without consuming a byte. Its remainder belongs to the parent.
        while(i<ids.size() && (next<p || i==first)) next+=x.length(ids[i++]);
        tokens_pushed_+=i-first;
        if(audit_) seen_.insert(seen_.end(),ids.begin()+first,ids.begin()+i);
        observe(first,i-first,scope,at,values);
      }
      if(complete) completed(malformed);
      if(p<next && complete) ++bad_compounds_;
    }
  }
  void push_scoped(std::span<const U16> ids,std::span<U16> scopes) {
    keys_.changes.clear();
    push_spans(ids,[this,scopes](size_t first,size_t,U16 scope,U64,bool) {
      if(!scopes.empty()) keys_.record(first,scope);
    });
    if(!scopes.empty()) keys_.expand(scopes.first(ids.size()));
  }
  void push_id(U16 id) {push_scoped({&id,1},{});}
  void push_ids(std::span<const U16> ids) {push_scoped(ids,{});}

  Forest snapshot() const {
    Forest f = tx_.snapshot();
    apply_audit_flags(f);
    return f;
  }

  Forest commit_actor_handoff(bool emit_close = false) {
    if (emit_close) push_id(kClose);
    handoff_positions_.push_back(tokens_pushed_);
    return snapshot();
  }

  Forest finish() && {
    if (text_open_) {
      decoded_.clear();
      unmarker_.flush_pending(decoded_);
      tx_.feed(decoded_);
    }
    Forest f = std::move(tx_).finish();
    apply_audit_flags(f);
    return f;
  }
};

static inline Forest detokenize_ids(std::span<const U16> ids, const Vocab& vocab, bool bind_and_audit=true) {
  IDTransducer tx(&vocab,bind_and_audit);
  tx.push_ids(ids);
  return std::move(tx).finish();
}

// Stored actions use exactly the same pre-action scopes as fresh input.
// The destination may alias the actions (the command-line scope export).
static inline void replay_scopes(std::span<const U16> ids, std::span<U16> scopes, const Vocab& vocab) {
  IDTransducer tx(&vocab,false);
  tx.push_scoped(ids,scopes);
}

// Translate sparse boundaries to pre-action keys. A compound takes
// the state at its first octet, including inside a header.
template<class Key,class Emit> inline void scope_slice(SpanKind kind,U64& pos,
        std::span<const U16> run,const Vocab& v,Key key,bool text_end,U64 hi,Emit emit) {
    if(run.empty()) return;
    if(kind==SPAN_VALUES || kind==SPAN_SUPPORT || kind==SPAN_META || kind==SPAN_CLOSE) {
        const bool end=text_end && marks_text(v.method) && run.back()==kLandEow;
        if(run.size()>end) emit(run.size()-end,key(pos));
        if(end) emit(size_t(1),key(hi));
        return;
    }
    for(U16 id:run) {
        emit(size_t(1),key(pos));
        pos+=v.word(id).size();
    }
}
template<class Role,class Emit> inline void scope_runs(
    const Role& s,std::span<const U8> wire,std::span<const U16> run,
    const ScopeTrace& trace,const Vocab& v,bool text,Emit emit) {
    U64 pos=s.wire_lo;
    scope_slice(s.kind,pos,run,v,[&](U64 offset){return trace.at(offset);},
                text && s.wire_hi>s.wire_lo && wire[s.wire_hi-1]!=kLandEow,s.wire_hi,emit);
}

// Directory of rank views retained by a window. Each disclosure has
// one writer. The cursor owns just the ID pages and these descriptors.
struct ActionViews {
    using Size=tiles::Size;
    using Worker=tiles::Worker;
    using Storage=tiles::Storage;
    template<class T> using View=tiles::View<T>;
    template<class T> using List=tiles::List<T>;
    struct Part {View<U16> ids;Size depth;SpanKind kind;U16 scope;};
    Storage retained;
    std::span<List<Part>> segments;
    Size first=0,length=SIZE_MAX;
    Size group=0,part=0,offset=0;
    void open(Size n) {
        segments={retained.arena().array<List<Part>>(n),n};
        std::fill(segments.begin(),segments.end(),List<Part>{});
    }
    void add(Worker& w,Size index,Size depth,SpanKind kind,View<U16> z,U16 scope) {
        auto& span=segments[index];
        span.arena=&w.destination;
        auto lo=std::max(z.rank,first);
        auto hi=std::min(z.rank+z.items.size(),first+std::min(length,SIZE_MAX-first));
        if(lo<hi) span.push_back({{lo-first,z.items.subspan(lo-z.rank,hi-lo)},depth,kind,scope});
    }
    void write(std::span<U16> ids,std::span<U16> scopes) const {
        auto& team=tiles::Team::local();
        tiles::map_tiles(team.resume(),{segments.size()},[this,ids,scopes](Worker& w,Size i) {
            for(auto entry:segments[i]) {
                auto z=entry.ids;
                tiles::actions(w,z.items,ids.subspan(z.rank,z.items.size()),
                               scopes.subspan(z.rank,z.items.size()),entry.scope,[](Worker&){});
            }
        },[](Worker&){});
        team.finish();
    }
    template<class F> void consume(Size count,F emit) {
        Size i=0;
        while(i<count) {
            while(group<segments.size() && part==segments[group].size()) {++group;part=0;}
            if(group==segments.size()) tiles::extent_error("end of ID window");
            const auto& entry=segments[group][part];
            const auto view=entry.ids.items.subspan(offset);
            const auto n=std::min(count-i,view.size());
            emit(i,view.first(n),entry.scope);
            if(n==view.size()) {++part;offset=0;} else offset+=n;
            i+=n;
        }
    }
    void read(std::span<U16> dst,std::span<U16> scopes={}) {
        tiles::with_scratch([&](tiles::Team&,Worker& w) {
            consume(dst.size(),[&](Size i,auto ids,U16 key) {
                const Size n=ids.size();
                tiles::actions(w,ids,dst.subspan(i,n),
                               scopes.empty()?scopes:scopes.subspan(i,n),key,[](Worker&){});
            });
        });
    }
};

template<class Source> struct ActionCursor {
    U64 position=0,pairs=0,source_bytes=0,prompt=0;
    U16 carry=0,key=0;
    ActionCursor(U64 n,U64 size,U64 release):pairs(n?n-1:0),source_bytes(size),prompt(release) {}
    void copy(std::span<U16> x,std::span<U16> y,std::span<U16> scopes,std::span<float> mask) {
        const size_t n=x.size();
        if(!n || n!=y.size() || n!=scopes.size() || n!=mask.size() || n>pairs-position)
            tiles::extent_error<std::invalid_argument>("mismatched window");
        auto& src=*static_cast<Source*>(this);
        auto* parts=src.parts();
        if(!position) {
            if(parts) parts->consume(1,[&](size_t,auto view,U16 k){carry=view[0];key=k;});
            else src.read({&carry,1},{&key,1});
        }
        x.front()=carry;scopes.front()=key;
        const size_t skip=prompt>position+1?std::min<U64>(n,prompt-position-1):0;
        if(!parts) {
            src.read(y.first(n-1),scopes.subspan(1));
            src.read(y.last(1),{&key,1});
        }
        tiles::with_scratch([&](tiles::Team&,tiles::Worker& w) {
            auto publish=[&](size_t i,auto view,U16 k) {
                const auto len=view.size(),m=std::min(len,n-i-1);
                tiles::targets(w,view,k,x.subspan(i+1,m),y.subspan(i,len),
                               scopes.subspan(i+1,m),mask.subspan(i,len),skip>i?skip-i:0);
                if(i+len==n) key=k;
            };
            if(parts) parts->consume(n,publish);
            else publish(0,y,key);
        });
        carry=y.back();
        position+=n;
    }
};

// Only an externally supplied wire needs interpretation. Its roles and
// sparse boundary trace expire as soon as the scoped ID views are placed.
struct WireWindow:ActionCursor<WireWindow> {
    ActionViews directory;
    size_t count=0;
    WireWindow(std::span<const U8> wire,const Vocab& v,U64 size,size_t release):
            ActionCursor(0,size,0) {
        ScopeTrace trace;
        Transducer reader(false,&trace);
        reader.feed(wire);
        trace.record(wire.size(),reader.current_scope_u16());
        auto f=std::move(reader).finish();
        prepare_roles(wire,f.spans,v,[&](const Span& s){return is_text_u8_enclosure(f,s.owner);},
            [&](std::span<clodtok::Interval> pieces) {
                const auto stride=clodtok::role_grain();
                directory.open(tiles::ceil_div(pieces.size(),stride));
                clodtok::assign(v,pieces,0,[](size_t)->U16*{return nullptr;},[&](tiles::Worker& lane,std::span<clodtok::Interval> row) {
                    auto group=size_t(row.data()-pieces.data())/stride;
                    for(auto& p:row) {
                        const auto& s=f.spans[p.role];
                        const auto* next=&p+1;
                        const bool last=next==pieces.data()+pieces.size() || next->role!=p.role;
                        if(release && last && s.wire_hi==release) prompt=p.dst+p.count;
                        const bool text=last && s.kind==SPAN_VALUES && is_text_u8_enclosure(f,s.owner);
                        U64 origin=s.wire_lo;
                        p.emit([&](auto z){
                            size_t pos=0;
                            scope_slice(s.kind,origin,z.items,v,
                                [&](U64 offset){return trace.at(offset);},
                                text && z.rank+z.items.size()==p.dst+p.count &&
                                    wire[s.wire_hi-1]!=kLandEow,
                                s.wire_hi,[&](size_t n,U16 key) {
                                    directory.add(lane,group,SIZE_MAX,s.kind,
                                        {z.rank+pos,z.items.subspan(pos,n)},key);
                                    pos+=n;
                                });
                        });
                    }
                },tiles::Team::local(),&directory.retained.pages());
                if(!pieces.empty()) count=pieces.back().dst+pieces.back().count;
            });
        pairs=count?count-1:0;
    }
    ActionViews* parts(){return &directory;}
    void read(std::span<U16> ids,std::span<U16> scopes){directory.read(ids,scopes);}
};

static inline std::pair<std::vector<U16>,std::vector<U16>> encode_to_ids_with_scopes(
    std::span<const U8> wire,const Vocab& vocab,size_t release=0,size_t* prompt=nullptr) {
    WireWindow row(wire,vocab,wire.size(),release);
    std::vector<U16> ids(row.count),scopes(row.count);
    row.directory.write(ids,scopes);
    if(prompt) *prompt=row.prompt;
    return {std::move(ids),std::move(scopes)};
}

// ---------------------------------------------------------------------------
// 7. Pre-Action Engram Cursor (12S / 8E / 4M = 24 SplitMix64 Heads)
// ---------------------------------------------------------------------------

static constexpr U32 kEngramSerialHeads    = 12;
static constexpr U32 kEngramEnclosureHeads = 8;
static constexpr U32 kEngramMixedHeads     = 4;
static constexpr U32 kEngramTotalHeads     = 24;

struct EngramStepKeys {
  std::array<U64, kEngramSerialHeads>    serial{};
  std::array<U64, kEngramEnclosureHeads> enclosure{};
  std::array<U64, kEngramMixedHeads>     mixed{};
  std::array<U32, kEngramTotalHeads>     buckets{};
};

static inline U32 engram_bucket(U64 v, U64 n) noexcept {
  return n ? U32(std::has_single_bit(n) ? (v & (n - 1)) : (v % n)) : 0u;
}

class EngramCursor {
  struct ScopeSlot {
    U16 tag   = 0;
    U16 prev1 = 0;
    U16 prev2 = 0;
    U8  count = 0;
    U8  valid = 0;
  };

  std::array<U16, 4>       id_hist_{};
  std::array<U16, 4>       sc_hist_{};
  U64                      step_count_ = 0;
  std::array<ScopeSlot, 64> scope_cache_{};

public:
  void reset() noexcept {
    id_hist_.fill(0);
    sc_hist_.fill(0);
    step_count_ = 0;
    scope_cache_.fill(ScopeSlot{});
  }

  // Strictly causal step using ONLY (ids[0..t], pre-action scopes[0..t]).
  EngramStepKeys step(U16 id_t, U16 scope_t, U64 num_buckets = 131072) noexcept {
    const U64 x0 = U64(id_t);
    const U64 x1 = (step_count_ >= 1) ? U64(id_hist_[0]) : 0x10001ULL;
    const U64 x2 = (step_count_ >= 2) ? U64(id_hist_[1]) : 0x10002ULL;
    const U64 x3 = (step_count_ >= 3) ? U64(id_hist_[2]) : 0x10003ULL;

    const U64 s0 = U64(scope_t);
    const U64 s1 = (step_count_ >= 1) ? U64(sc_hist_[0]) : 0x20001ULL;
    const U64 s2 = (step_count_ >= 2) ? U64(sc_hist_[1]) : 0x20002ULL;

    ScopeSlot& slot = scope_cache_[scope_t & 63u];
    const bool hit = (slot.valid != 0 && slot.tag == scope_t);
    const U64 e1 = (hit && slot.count >= 1) ? U64(slot.prev1) : 0x30001ULL;
    const U64 e2 = (hit && slot.count >= 2) ? U64(slot.prev2) : 0x30002ULL;

    EngramStepKeys out{};

    tiles::engram::keys(std::array{x0,x1,x2,x3,s0,s1,s2,e1,e2},[&](U32 h,U64 v) {
        if(h<12) out.serial[h]=v;
        else if(h<20) out.enclosure[h-12]=v;
        else out.mixed[h-20]=v;
        if(num_buckets) out.buckets[h]=engram_bucket(v,num_buckets);
    });

    // Update rolling histories AFTER emitting step t keys.
    std::shift_right(id_hist_.begin(),id_hist_.end(),1);
    id_hist_[0]=id_t;
    std::shift_right(sc_hist_.begin(),sc_hist_.end(),1);
    sc_hist_[0]=scope_t;

    if (hit) {
      slot.prev2 = slot.prev1;
      slot.prev1 = id_t;
      if (slot.count < 2) ++slot.count;
    } else {
      slot.tag   = scope_t;
      slot.prev1 = id_t;
      slot.prev2 = 0;
      slot.count = 1;
      slot.valid = 1;
    }
    ++step_count_;
    return out;
  }
};

struct EngramBatchKeys {
  std::vector<U64> serial_keys;    // T * 12
  std::vector<U64> enclosure_keys; // T * 8
  std::vector<U64> mixed_keys;     // T * 4
  std::vector<U32> buckets_24head; // T * 24
};

// A leaf names the cache slots touched in 32 steps. Each internal
// word is the union of two adjacent words. Search only earlier leaves,
// then the last matching slot within a leaf. A different tag in the
// same slot displaces all older values, exactly as in a streaming step.
struct EngramMap {
    const U16 *ids,*scopes;
    size_t n,leaves;
    U64* tree;
    U64 buckets;
    U64 *serial,*enclosure,*mixed;
    U32* output;
    size_t earlier(size_t pos,U64 bit) const {
        auto i=leaves+(pos>>5);
        while(i>1) {
            if((i&1) && (tree[i-1]&bit)) {
                --i;
                while(i<leaves) i=2*i+bool(tree[2*i+1]&bit);
                return (i-leaves+1)<<5;
            }
            i>>=1;
        }
        return 0;
    }
    void entry(size_t i) const {
        const auto tag=scopes[i];
        const U32 slot=tag&63u;
        const U64 bit=U64(1)<<slot;
        U64 history[2]={0x30001,0x30002};
        size_t count=0;
        for(auto p=i;p && count<2;) {
            if(!(p&31)) {p=earlier(p,bit);if(!p) break;}
            const auto prev=scopes[--p];
            if((prev&63u)!=slot) continue;
            if(prev!=tag) break;
            history[count++]=ids[p];
        }
        const std::array<U64,9> x{ids[i],i?ids[i-1]:0x10001ULL,
            i>=2?ids[i-2]:0x10002ULL,i>=3?ids[i-3]:0x10003ULL,
            tag,i?scopes[i-1]:0x20001ULL,i>=2?scopes[i-2]:0x20002ULL,
            history[0],history[1]};
        tiles::engram::keys(x,[&](U32 h,U64 v) {
            if(h<12) serial[12*i+h]=v;
            else if(h<20) enclosure[8*i+h-12]=v;
            else mixed[4*i+h-20]=v;
            output[24*i+h]=engram_bucket(v,buckets);
        });
    }
    void emit(tiles::Worker& w) const {
        using namespace tiles;
        Vectors v{};
        v.set(w,0,ids,n);
        v.set(w,1,scopes,n);
        v.set(w,2,tree,2*leaves);
        v.set(w,3,serial,12*n);
        v.set(w,4,enclosure,8*n);
        v.set(w,5,mixed,4*n);
        v.set(w,6,output,24*n);
        v.args.shape[0]=n;v.args.shape[1]=leaves;v.args.shape[2]=buckets;
        v.threads=n;v.row_threads=1;
        v.map(w,{Kernel::Engram,n,292*n,768*n},{n,0,0,32,292},
              [op=*this](Worker&,Size i){op.entry(i);},[](Worker&){});
    }
    void summarize(tiles::Worker& w,tiles::Size base) const {
        using namespace tiles;
        const auto group=std::min<Size>(32,base);
        const bool input=base==leaves;
        Vectors v{};
        v.set(w,0,scopes,n);
        v.set(w,1,tree,2*leaves);
        v.args.shape[0]=n;v.args.shape[1]=base;v.args.shape[2]=input;
        v.threads=align(base,32);
        v.map(w,{Kernel::ScopeIndex,base,16*base+(input?2*n:0),base+(input?n:0)},
            {base/group,0,0,1,group*64},
            [=,op=*this](Worker&,Size j) {
                U64* p=op.tree;
                auto k=base+j*group;
                if(input) for(Size i=0;i<group;++i) {
                    auto first=(j*group+i)*32;
                    U64 m=0;
                    for(auto t=first;t<std::min(op.n,first+32);++t)
                        m|=U64(1)<<(op.scopes[t]&63);
                    p[k+i]=m;
                }
                for(auto size=group;size>1;size>>=1,k>>=1)
                    for(Size i=0;i<size;i+=2) p[(k+i)>>1]=p[k+i]|p[k+i+1];
            },[op=*this,base,group](Worker& q) {
                if(base==group) op.emit(q);
                else op.summarize(q,base/group);
            });
    }
};

static inline void engram_extract_into(EngramBatchKeys& out,
    std::span<const U16> ids,std::span<const U16> scopes,U64 num_buckets) {
  const size_t T = std::min(ids.size(), scopes.size());
  out.serial_keys.resize(T * kEngramSerialHeads);
  out.enclosure_keys.resize(T * kEngramEnclosureHeads);
  out.mixed_keys.resize(T * kEngramMixedHeads);
  out.buckets_24head.resize(T * kEngramTotalHeads);

  if(T) tiles::with_scratch([&](tiles::Team&,tiles::Worker& lane) {
    const auto blocks=std::bit_ceil(tiles::ceil_div(T,32));
    EngramMap op{ids.data(),scopes.data(),T,blocks,lane.output.array<U64>(2*blocks),
                 num_buckets,out.serial_keys.data(),out.enclosure_keys.data(),
                 out.mixed_keys.data(),out.buckets_24head.data()};
    op.summarize(lane,blocks);
  });
}

static inline EngramBatchKeys engram_extract_keys(
    std::span<const U16> ids,std::span<const U16> scopes,U64 num_buckets = 131072) {
  EngramBatchKeys out;
  engram_extract_into(out,ids,scopes,num_buckets);
  return out;
}

} // namespace cca

