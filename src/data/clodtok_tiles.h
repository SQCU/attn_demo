// One min-count dictionary product on borrowed, disclosed bytes.
#pragma once
#include "clodtok_book.h"
#include "tile_record.h"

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

inline U64 below(Size n) {return n>=64?~U64(0):(U64(1)<<n)-1;}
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
        U16 rank[kMaxPieceLen];
        for(U32 b=0;b<cols;++b) {
            if(row[b].order==absent) {rank[b]=absent;continue;}
            U16 smaller=0;
            for(U32 j=0;j<cols;++j) smaller+=row[j].order<row[b].order;
            rank[b]=smaller;
        }
        for(U32 j=0;j<cols;++j) row[j].order=rank[j];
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
    repeated.fill({});
    if(!method) return;
    tiles::Arena scratch;
    for(U32 c=0;c<256;++c) {
        U16 id[kMaxPieceLen]={U16(c)};
        U32 width=1;
        auto p=U32(pairs[pair_key(c,c)]);
        for(U32 i=1;p && i<max_len;++i,p=extend(p,c)) {
            if((id[i]=arcs[p].id)) width=i+1;
        }
        if(width==1) continue;
        auto& run=repeated[c];
        run={U32(powers.size()),width};
        powers.resize(run.offset+64*width);
        std::vector<Path> edges(width*width,{0,0,absent,0});
        Product step{edges.data(),0,U16(width),U16(width),0};
        for(U32 k=0;k<width;++k) {
            if(k) edges[k*width+k-1]={};
            if(!k || id[k]) edges[k]={method==1?0:credit[id[k]],1,
                U16(k && method>=3 && numeric[id[k]]?kMaxPieceLen+k+1:kMaxPieceLen-k-1),0};
        }
        step.ordinal(0);
        auto* dst=powers.data()+run.offset;
        std::copy_n(edges.data(),width,dst);
        Product row{dst,0,1,U16(width),0};
        for(U32 i=1;i<64;++i) {
            for(U32 k=0;k<width;++k) edges[k].value=U64(1)<<i;
            dst+=width;
            row=join<true>(scratch,row,step,nullptr,dst);
        }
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
        U32 i=U32(((k.a^std::rotl(k.b,17)^n)*0x9e3779b97f4a7c15ULL)>>56);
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
    U64* choices;
    U64 extents[std::bit_width(kMaxPieceLen-2)];
    U16 reach;
    U8 begin,end,overhang;
    U64 fixed;
    template<bool R> void load(const Match<R>& x,Size s,const U32* words,U32 stride) {
        using namespace tiles;
        auto a=words,b=words+stride;
        auto stack=[&](unsigned p){return U64(a[p])|(U64(b[p])<<32);};
        starts=stack(Candidates);
        const auto left=a[Overhang]&reach_mask,right=b[Overhang]&reach_mask;
        if(x.meter) x.meter->pruned+=(a[Overhang]>>8)+(b[Overhang]>>8);
        crossed=stack(Crossed)|(below(left)<<32);
        changes=stack(Changes);
        reach=U16(std::max(32+left,64+right));
        if(x.meter) {++x.meter->blocks;x.meter->starts+=std::min<Size>(64,x.x.size-s);}
        for(unsigned k=0;k<std::size(extents);++k)
            extents[k]=Extent+k<stride?stack(Extent+k):0;
    }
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
        U32 i=0;
        for(;i+8<=n;i+=8) {
            U16 index[8];
            U32 any=0;
            // Eight independent two-byte dispatches. No score or path
            // computed by one lane is used to find another lane's edges.
#if defined(__aarch64__)
            if(x.ptr && base+i+9<=x.end) {
                auto* p=x.ptr+(R?x.end-base-i-9:base+i-x.begin);
                auto a=vld1_u8(p),b=vld1_u8(p+1);
                auto first=R?vrev64_u8(b):a,second=R?vrev64_u8(a):b;
                auto keys=vorrq_u16(vshll_n_u8(first,8),vmovl_u8(second));
                vst1q_u16(index,keys);
                for(U32 j=0;j<8;++j) index[j]=x.roots[index[j]];
                auto root=vld1q_u16(index);
                constexpr U8 bit[]={1,2,4,8,16,32,64,128};
                auto prefix=vmovn_u16(vcgtq_u16(root,vdupq_n_u16(x.v.extended)));
                auto mask=vld1_u8(bit);
                direct|=U64(vaddv_u8(vand_u8(mask,prefix)))<<i;
                any=vaddv_u8(vand_u8(mask,vbic_u8(vmovn_u16(vcgtq_u16(root,vdupq_n_u16(0))),prefix)));
                changes|=U64(vaddv_u8(vbic_u8(mask,vceq_u8(first,second))))<<i;
            } else
#endif
            for(U32 j=0;j<8;++j) {
                index[j]=x.root(base+i+j);any|=U32(index[j]!=0)<<j;
                changes|=U64(x.read(base+i+j)!=x.read(base+i+j+1))<<(i+j);
            }
            for(;any;any&=any-1) {auto j=std::countr_zero(any);hit(i+j,index[j]);}
        }
        for(;i<n;++i) {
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

// The only non-forced cells retained after a local reduction are
// split ordinals, left counts, and the possible masks of a cut word.
// Child scores and trie results die with the register tile.
struct Trace {
    Trace *left,*right;
    U16 cols,overhang;
    U8* split;
    U32* skip;
    U64* masks;
    void choose(tiles::Selection* y,Size i,Size j,U32 a,U32 b,U32 rank) const {
        const auto at=a*cols+b;
        if(j-i==1) {y[i]={masks[at],rank,b+overhang};return;}
        const auto mid=i+(j-i)/2;
        const U32 k=split[at];
        auto down=[y](const Trace* p,Size l,Size h,U32 u,U32 v,U32 base) {
            if(p) p->choose(y,l,h,u,v,base);
            else if(base) for(Size s=l;s<h;++s) y[s].rank+=base;
        };
        down(left,i,mid,a,k,rank);
        down(right,mid,j,k,b,rank+skip[at]);
    }
};

struct Node {
    Product summary;
    Node* left;
    Node* right;
    Size start,stop;
    Trace* trace=nullptr;
    Node* interior=nullptr;
    tiles::WordChoice* choices=nullptr;
};

// Only the top product and the split at each physical tile survive the
// first traversal. The 64-site products below it are worker-local.
template<bool R> struct Block {
    const Vocab& book;
    const Input& input;
    Worker& worker;
    Size lo,hi,n;
    Word* words;
    Product* tree;
    Traffic* meter;
    U32 first,last;

    Block(const Vocab& b,const Input& in,Worker& w,Size start,Size limit,
          const U32* packed,bool preceding):
        book(b),input(in),worker(w),lo(start),hi(limit),
        n(tiles::ceil_div(hi-lo,64)),words(w.temporary.array<Word>(n)),
        tree(w.temporary.array<Product>(2*n)),meter(in.meter(w)) {
        const auto stride=tiles::relation_width(book.max_len);
        auto halo=Size(book.max_len-1);
        Match<R> x(book,input,w,lo-std::min(lo,halo),std::min(hi+halo,in.size));
        if(n>1) {
            x.products=w.temporary.array<Overlaps>(1);
            std::fill_n(x.products->occupied,4,0);
        }
        // A crossing at the left edge is the maximum overhang of
        // the preceding ballot rows minus their distance to this edge.
        // Only the first row of a strip needs to read the source halo.
        if(preceding) {
            first=0;
            for(U32 j=0;32*j<halo;++j) {
                auto reach=packed[-int((1+j)*stride)+int(tiles::Overhang)]&tiles::reach_mask;
                first=std::max(first,std::max(reach,32*j)-32*j);
            }
        } else first=x.reach(lo);
        last=hi==in.size?0:(hi-lo)%64?x.reach(hi):UINT32_MAX;
        if(meter) ++meter->tiles;
        for(Size i=0;i<n;++i) {
            const Size s=lo+64*i;
            if(packed) words[i].load(x,s,packed+2*i*stride,stride);
            else if(x.ptr) words[i].map(x,s,U32(std::min<Size>(64,hi-s)));
            else {
                const Match<R> view(book,input,w,s,std::min<Size>(s+64,in.size));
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
        for(Size i=0;i<n;++i) {
            const auto& word=words[i];
            const U32 rows=word.begin?1:ports(i),cols=word.end<64 && i+1<n?1:ports(i+1);
            auto& p=tree[2*i];
            const auto interior=bits(word.begin,word.end);
            if(rows==1 && cols==1 && !(word.starts&word.crossed&interior)) {
                p=Product::forced(word.fixed|(interior&~word.crossed));
            } else {
                if(meter) ++meter->unresolved;
                auto entries=rows*cols;
                auto* keep=entries>1?w.temporary.array<Path>(entries):nullptr;
                auto saved=w.temporary.mark();
                p=word.reduce(w.temporary,x,lo+64*i,word.begin,word.end,rows,cols);
                if(keep) std::copy_n(p.entries,entries,keep);
                w.temporary.restore(saved);
                p.entries=keep;
                if(keep) {
                    auto* choices=words[i].choices=w.temporary.array<U64>(entries);
                    for(U32 j=0;j<entries;++j) {
                        choices[j]=keep[j].value|word.fixed;
                        keep[j].value=std::popcount(choices[j]);
                    }
                } else p.only|=word.fixed;
            }
        }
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
    Product fold(Size i,Size j) {
        if(i+1==j) {
            auto p=tree[2*i];
            if(!p.entries) p.only=std::popcount(p.only);
            return p;
        }
        auto m=i+(j-i)/2;
        return tree[2*m-1]=join<false>(worker.temporary,fold(i,m),fold(m,j),meter);
    }
    Product at(Size i,Size j) const {
        if(i+1==j) {
            auto p=tree[2*i];
            if(!p.entries) p.only=std::popcount(p.only);
            return p;
        }
        return tree[2*(i+(j-i)/2)-1];
    }
    void select(tiles::Selection* y,Size i,Size j,U32 a,U32 b,U32 rank) const {
        if(i+1==j) {
            auto p=tree[2*i];
            y[i]={p.entries?words[i].choices[a*p.cols+b]:p.only,rank,b+words[i].overhang};
            return;
        }
        auto m=i+(j-i)/2;
        auto k=at(i,j).at(a,b).middle;
        select(y,i,m,a,k,rank);
        select(y,m,j,k,b,rank+U32(at(i,m).at(a,k).value));
    }
    Trace* retain(tiles::Selection* y,Size i,Size j) const {
        const auto p=at(i,j);
        if(!p.entries) {select(y,i,j,0,0,0);return nullptr;}
        Arena& mem=worker.output;
        auto* t=mem.make<Trace>();
        const auto size=Size(p.rows)*p.cols;
        t->cols=p.cols;
        if(i+1==j) {
            t->overhang=words[i].overhang;
            t->masks=mem.array<U64>(size);
            std::copy_n(words[i].choices,size,t->masks);
            return t;
        }
        auto mid=i+(j-i)/2;
        auto l=at(i,mid);
        t->split=mem.array<U8>(size);
        t->skip=mem.array<U32>(size);
        for(Size s=0;s<size;++s) {
            auto k=p.entries[s].middle;
            t->split[s]=U8(k);
            t->skip[s]=U32(l.at(U32(s/p.cols),k).value);
        }
        t->left=retain(y,i,mid);t->right=retain(y,mid,j);
        return t;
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
        auto x=g.index?strided(local_slab,0,ceil_div(g.size,64),64,64,1,TILE_U8,read_only):
               inverse?borrow(pages,g.source,g.size,1,2,TILE_I16):
                       borrow(pages,g.source,g.size,1,1,TILE_U8);
        auto y=op==Kind::Match?mesh_tile{}:
               op==Kind::Select?borrow(pages,g.dst,g.words,1,2,TILE_I16,target_slab):
               op==Kind::Measure?borrow(pages,g.dst,ceil_div(g.size,32),1,4,TILE_I32,target_slab):
                                 borrow(pages,g.dst,g.words,1,1,TILE_U8,target_slab);
        if(!g.views || g.views->phase!=w.team->phase()) {
            g.views=w.output.make<Arguments>();
            g.views->phase=w.team->phase();
            const auto port=bind_port(w,x,g.source);
            g.views->source=port.allocation;
            g.views->x=port.view;
            if(inverse) {
                auto rank=borrow(pages,g.offsets,ceil_div(g.size,32)+1,1,8,TILE_I64,target_slab);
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
            w.arrived(remaining,[this](Worker& q) {
                if(route.engine==tiles::Engine::Vector) route.complete();
                else scratch.retire(q.output);
            });
        }
    };
    struct Delivery {
        Completion* batch;
        U32* relation;
        Range span;
        bool mapped() const {return batch->route.engine!=tiles::Engine::Vector;}
    };
    struct Piece {
        tiles::BitGrid* grid;
        Range span;
        To<Delivery> fire;
        void (*cut)(Worker&,Piece&,Piece&);
        Piece* next=nullptr;
        U32* relation=nullptr;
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
                p->fire(w,{done,p->relation,p->span});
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
    static Size units(Kind op,const Piece& p) {
        return tiles::ceil_div(p.length(),op==Kind::Match?p.grid->grain:op==Kind::Select?64:1024);
    }
    static Batch face(Kind op,const Batch& input,Size pitch,Size& split) {
        using namespace tiles;
        Batch part{};
        part.first=input.first;part.resident=input.resident;
        for(auto* p=input.first;p;p=p->next) {
            Size room=pitch-part.columns;
            auto full=extent(op,p,units(op,*p),input.resident);
            if(full.columns>room) {
                Size quantum=op==Kind::Match?p->grid->grain:op==Kind::Select?64:1024;
                Size per=op==Kind::Match?ceil_div(quantum,1024):op==Kind::Measure?4:quantum/16;
                Size n=room/per;
                if(!n) break;
                split=n*quantum;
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
                p->relation=table+left*g.planes;
            }
            auto input=g.index?0:local(g.source);
            if(!batch.resident && !g.index) input=g.views->x.byte_off;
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
        auto x=borrow(slab,shapes,n,sizeof(Stripe)/8,8,TILE_I64);
        devices().apply(w,x,{},task,[signal,batch](Worker& lane,const Operation& o) {
            signal->route.complete();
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
        auto& team=Team::local();
        Team::Scratch scratch(team);
        enqueue(team.resume(),d.ranks.data(),d.malformed.data(),
            [&y](Worker&,Size n){y.resize(n);return y.data();},
            [&d](Worker&,Bytes,uint64_t ns){d.device_ns=ns;});
        team.finish();
    }
};

struct Scratch {
    Expansion::Directory directory;
    std::vector<Interval> pieces;
    std::vector<U8> marked;
};

inline void seam_rows(const tiles::Pages& slab,tiles::mesh_tile x,tiles::mesh_tile) {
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
template<bool R> inline void word_rows(Worker& w,tiles::mesh_tile tile,tiles::mesh_tile) {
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
inline void word_ranks(const tiles::Pages& s,tiles::mesh_tile tile,tiles::mesh_tile) {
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
    void resolve(Worker& w,Size start,Size end,const U32* packed,Size origin,
                 To<Node*> done) const {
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
        if(x.slot) port.view=borrow(slab,slab.data(),1,1,1,TILE_U8);
        else {
            port.view=borrow(slab,x.linear.data(),x.size,1,1,TILE_U8);
            port.pointer=x.linear.data();
            if(port.view.slab_idx!=local_slab) {
                port.allocation=g.views->source;
                port.view=g.views->x;
            }
        }
        port.dictionary=g.table;
        const U32 stride=g.planes;
        auto ports=[&](Size s) {
            U32 far=0;
            const auto* at=packed+((s-origin)>>5)*stride;
            const U32 width=g.longest-1;
            for(U32 k=0;32*k<width && 32*k<s;++k) {
                const auto reach=at[-int((1+k)*stride)+int(Overhang)]&reach_mask;
                far=std::max(far,std::max(reach,32*k)-32*k);
            }
            return U16(1+far);
        };
        struct Run {U32 lo;U16 count,rows,cols;bool contested;};
        auto* groups=w.output.array<Run>(n);
        Size runs=0;
        const auto* masks=g.selection+(start>>6);
        auto rows=ports(start);
        for(Size j=0;j<n;++j) {
            auto stop=start+64*(j+1);
            const U16 cols=stop>=x.size?1:ports(stop);
            bool pending=rows>1 || cols>1 || (masks[j].overhang>>31);
            if(!pending && runs && !groups[runs-1].contested && groups[runs-1].count<32)
                ++groups[runs-1].count;
            else groups[runs++]={U32(j),1,rows,cols,pending};
            rows=cols;
        }
        if(t) {++t->tiles;++t->tree_nodes;t->starts+=end-start;t->blocks+=n;}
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
                auto v=borrow(page,shape,1,sizeof(*shape)/8,8,TILE_I64);
                v.rows=U32(cells);v.stride_r=0;
                next->choices=chosen;
                if(auto* m=x.meter(q)) {++m->unresolved;m->tree_cells+=cells;}
                RowPool::offer(q,Kernel::Settle,word_rows<R>,v,(hi-lo)*b,
                               hi-lo+cells*(sizeof(WordChoice)+sizeof(Path)),(hi-lo)*b*32+cells*b,
                    [=](Worker& lane) {
                        next->summary=cells==1?Product::forced(dest->value):Product{dest,0,a,b,0};
                        out(lane,next);
                    },&input->port,b>1?cells:0);
            },[op=*this](Worker& q,Node* l,Node* r,To<Node*> parent){
                op.product(q,l,r,parent);
            },finish);
    }
    void leaf(Worker& w,To<Node*> done,Size ordinal,const U32* packed,Size origin,Size limit) const {
        const auto x=source();
        const auto start=ordinal*book.grain;
        const auto end=std::min(x.size,start+book.grain);
        auto mark=w.temporary.mark();
        auto* t=x.meter(w);
        if(t) t->local_cells=0;
        auto& grid=*interval.grid;
        // The rank projection uses the same scalar as the one-cell
        // tropical product. Every nonempty closed leaf has positive
        // count. Only a genuine boundary relation needs a local tree.
        if(packed) {
            if(t) ++t->air_leaves;
            if(auto view=grid.offsets[ordinal]) {
                const Size count=U32(view);
                // Within a submitted strip neighbours have already
                // selected the identical boundary. At a remaining open
                // product expose the one reachable state at that port.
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
                if(t) {
                    ++t->tiles;++t->contracted;++t->tree_nodes;
                    t->starts+=end-start;t->blocks+=tiles::ceil_div(end-start,64);
                }
                done(w,w.output.make<Node>(p,nullptr,nullptr,start,end,nullptr));
                return;
            }
            resolve(w,start,end,packed,origin,done);
            return;
        }
        Block<R> local(book,x,w,start,end,nullptr,false);
        auto p=local.fold(0,local.n);
        auto* trace=local.retain(grid.selection+(start>>6),0,local.n);
        if(p.entries) {
            auto k=Size(p.rows)*p.cols;
            auto* table=w.output.array<Path>(k);
            std::copy_n(p.entries,k,table);
            p.entries=table;
        }
        if(t) {
            t->max_cells=std::max(t->max_cells,t->local_cells);
            t->tree_cells+=p.entries?Size(p.rows)*p.cols:0;
            ++t->tree_nodes;
        }
        w.temporary.restore(mark);
        done(w,w.output.make<Node>(p,nullptr,nullptr,start,end,trace));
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
        auto x=tiles::borrow(slab,p,1,sizeof(*p)/8,8,tiles::TILE_I64);
        x.rows=U32(cells);x.stride_r=0;
        tiles::RowPool::offer(q,tiles::Kernel::Compose,seam_rows,x,triples,touched,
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
                                      const U32* packed=nullptr) {
            tiles::adjacent(q,band,1,
                [op,packed,origin=band.lo*op.book.grain,limit=band.hi](Worker& lane,Range r,To<Node*> emit) {
                    op.leaf(lane,emit,r.lo,packed,origin,limit);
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
                    reduce(lane,jobs,done,d.relation);
                },out,middle);
        },middle,To<Node*>::bind(w,finish));
    }
    void emit(Worker& w,Range r,U16* dst) const {
        const auto in=source();
        const auto& grid=*interval.grid;
        for(auto s=r.lo;s<r.hi;s+=64) {
            const auto stop=std::min(r.hi,s+64);
            const auto [mask,relative,b]=grid.selection[s>>6];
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
            if(p->trace) p->trace->choose(grid.selection+(p->start>>6),0,
                                         tiles::ceil_div(p->stop-p->start,64),a,b,0);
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
                    auto v=borrow(slab,rank,1,sizeof(*rank)/8,8,TILE_I64);
                    RowPool::offer(u,Kernel::WordRank,word_ranks,v,n,n*sizeof(Selection)*2,n*2,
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
inline void place(Worker& w,const Vocab& v,Interval& x,U16* dst,To<Size> done) {
    if(v.method==1) Partition<true>{v,x}.place(w,dst,done);
    else Partition<false>{v,x}.place(w,dst,done);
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
