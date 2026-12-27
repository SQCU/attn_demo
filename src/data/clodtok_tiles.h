// One min-count dictionary product on borrowed, disclosed bytes.
#pragma once
#include "clodtok_book.h"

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
    U64 unresolved=0;
};

// A directory slot covers 64 logical input bytes. It points at the
// first contributing view, even if that view starts on a previous page.
// No dictionary operation concatenates the pages.
struct Input {
    struct Part {const U8* bytes;Size begin,end;const tiles::Interior* ready;};
    Bytes linear;
    Size size;
    Part* parts;
    Part** slot;
    Traffic* traffic;
    Traffic* meter(Worker& w) const {return traffic?traffic+w.id:nullptr;}

    const Part& at(Size i) const {
        const Part* p=slot[i>>6];
        while(i>=p->end) ++p;
        return *p;
    }
    const U8* contiguous(Size lo,Size hi) const {
        if(!slot) return linear.data()+lo;
        const auto& p=at(lo);
        return hi<=p.end?p.bytes+(lo-p.begin):nullptr;
    }
    U8 byte(Size i) const {
        if(!slot) return linear[i];
        const auto& p=at(i);
        return p.bytes[i-p.begin];
    }
    template<bool R,class F> void interiors(Size lo,Size hi,F f) const {
        if(!slot || lo==hi) return;
        const auto* p=&at(R?size-lo-1:lo);
        for(;;) {
            if(auto* r=p->ready) {
                Size a=p->begin+r->lo,b=p->begin+r->hi;
                f(R?size-b:a,R?size-a:b,r->count);
            }
            if((R?size-p->begin:p->end)>=hi) break;
            p+=R?-1:1;
        }
    }
    void index(Worker& w,tiles::ByteRun run,To<Size> done) {
        size=run.size;
        if(run.leaves()==1 && !run.root->item.ready) {linear=run.root->item.bytes;done(w,size);return;}
        parts=w.output.array<Part>(run.leaves());
        slot=w.output.array<Part*>(tiles::ceil_div(size,64));
        run.distribute(w,[this](Worker&,Size j,Size lo,tiles::Octets x) {
            auto& p=parts[j];
            p={x.bytes.data(),lo,lo+x.bytes.size(),x.ready};
            std::fill(slot+tiles::ceil_div(lo,64),slot+tiles::ceil_div(p.end,64),&p);
        },done);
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

// A direction belongs to the vocabulary. Reverse views implement
// longest-last precedence without reversing the data or allocating IDs.
template<bool Reverse> struct Match {
    const Vocab& v;
    const Input& x;
    const U16* roots;
    const U8* ptr;
    Size begin,end;
    Traffic* meter;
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
    U8 length[64];
    U16 reach;
    template<bool R> void map(const Match<R>& x,Size base,U32 width) {
        starts=crossed=changes=0;reach=0;
        if(x.meter) {++x.meter->blocks;x.meter->starts+=width;}
        if(!x.v.method || x.v.max_len==1) return;
        const U32 n=width-(base+width==x.x.size);
        std::memset(length,2,sizeof(length));
        U64 direct=0;
        auto hit=[&](U32 i,U16 root) {
            U32 longest=0;
            x.edges(base+i,root,[&](U16,U32 m){longest=m;});
            if(!longest) return;
            starts|=U64(1)<<i;
            length[i]=U8(longest);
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
        for(U32 i=0;i<rows;++i) for(U32 j=0;j<cols;++j) {
            Path y{0,0,absent,0};
            if(lo+i>=hi) {
                if(j==lo+i-hi) y={};
            } else if(j<width) {
                y=dst[(hi-lo-i-1)*width+j];
                y.value<<=lo+i;
            }
            p.entries[i*cols+j]=y;
        }
        return p;
    }
    // A subinterval with a single possible compound start can be
    // evaluated for all entrances by masking its covered literals.
    template<bool R> Product unit(Arena& a,const Match<R>& x,Size base,U32 lo,U32 hi,
                                   U32 rows,U32 cols,U64 hits) const {
        auto p=Product::table(a,rows,cols);
        if(x.meter) x.meter->local_cells+=rows*cols;
        for(U32 i=0;i<rows*cols;++i) p.entries[i]={0,0,absent,0};
        for(U32 i=0;i<rows;++i) {
            auto first=lo+i;
            const U32 j=first>hi?first-hi:0;
            p.entries[i*cols+j]={0,bits(first,hi),kMaxPieceLen-1,0};
        }
        if(hits) {
            const auto s=U32(std::countr_zero(hits));
            x.edges(base+s,x.root(base+s),[&](U16 id,U32 n) {
                const U32 j=s+n>hi?s+n-hi:0;
                for(U32 i=0;i<rows && lo+i<=s;++i) {
                    auto candidates=bits(lo+i,hi)&~bits(s+1,s+n);
                    offer<true>(p.entries[i*cols+j],{R?0:x.v.credit[id],candidates,x.order(id,n),0});
                }
            });
            for(U32 i=0;i<rows;++i) p.ordinal(i);
        }
        return p;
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
            if(length[l]==r-l) continue;
            if(!(changes&bits(l,r-1))) {
                const auto run=x.v.repeated[x.read(base+l)];
                selected|=x.v.powers[run.offset+(r-l-1)*run.width].value<<l;
            } else if(!(starts&bits(first+1,r))) {
                // Two competing starts. Either the first covers the
                // second, or both use their longest compatible words.
                const auto n=length[l],m=length[first];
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
                selected|=split(a,x,base,l,r,1,1).only;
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
                far=std::max(far,i+length[i]);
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

    Block(const Vocab& b,const Input& in,Worker& w,Size start,Size limit):
        book(b),input(in),worker(w),lo(start),hi(limit),
        n(tiles::ceil_div(hi-lo,64)),words(w.temporary.array<Word>(n)),
        tree(w.temporary.array<Product>(2*n)),meter(in.meter(w)) {
        auto halo=Size(book.max_len-1);
        const Match<R> x(book,input,w,lo-std::min(lo,halo),std::min(hi+halo,in.size));
        first=x.reach(lo);
        last=hi==in.size?0:(hi-lo)%64?x.reach(hi):UINT32_MAX;
        if(meter) ++meter->tiles;
        for(Size i=0;i<n;++i) {
            const Size s=lo+64*i;
            if(x.ptr) words[i].map(x,s,U32(std::min<Size>(64,hi-s)));
            else {
                const Match<R> view(book,input,w,s,std::min<Size>(s+64,in.size));
                words[i].map(view,s,U32(std::min<Size>(64,hi-s)));
            }
        }
        for(Size i=0;i<n;++i) {
            auto start=lo+64*i;
            auto width=U32(std::min<Size>(64,hi-start));
            const U32 rows=ports(i),cols=ports(i+1);
            auto& p=tree[2*i];
            const auto& word=words[i];
            if(rows==1 && cols==1 && !(word.starts&word.crossed)) {
                p=Product::forced(below(width)&~word.crossed);
            } else {
                if(meter) ++meter->unresolved;
                auto entries=rows*cols;
                auto* keep=entries>1?w.temporary.array<Path>(entries):nullptr;
                auto saved=w.temporary.mark();
                p=word.reduce(w.temporary,x,start,0,width,rows,cols);
                if(keep) std::copy_n(p.entries,entries,keep);
                w.temporary.restore(saved);
                p.entries=keep;
                if(keep) {
                    auto* choices=words[i].choices=w.temporary.array<U64>(entries);
                    for(U32 j=0;j<entries;++j) {
                        choices[j]=keep[j].value;
                        keep[j].value=std::popcount(choices[j]);
                    }
                }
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
    void emit(Size i,Size j,U32 a,U32 b,Size base,U16* out,Size total) const {
        if(i+1<j) {
            auto m=i+(j-i)/2;
            U32 k=at(i,j).at(a,b).middle;
            auto shift=at(i,m).at(a,k).value;
            emit(i,m,a,k,base,out,total);
            emit(m,j,k,b,base+shift,out,total);
            return;
        }
        auto s=lo+64*i,stop=std::min(hi,s+64);
        const Match<R> x(book,input,worker,s,stop);
        auto& p=tree[2*i];
        auto mask=p.only;
        if(p.entries) {
            // The count tree stores population counts. The start bits
            // of ambiguous words are kept in the selected local cell.
            mask=words[i].choices[a*p.cols+b];
        }
        if(!mask) return;
        const U64 full=below(stop-s);
        if(mask==full && !b && x.ptr) {
            std::copy_n(x.ptr,stop-s,out+(R?total-base-(stop-s):base));
            return;
        }
        for(auto active=mask;active;active&=active-1) {
            const auto lane=U32(std::countr_zero(active));
            const auto tail=active&(active-1);
            const Size end=tail?std::countr_zero(tail):stop-s+b;
            const auto k=base+std::popcount(mask&below(lane));
            out[R?total-1-k:k]=end==lane+1?x.read(s+lane):x.exact(s+lane,end-lane);
        }
    }
};

struct Interval {
    Bytes input;
    Size role=0,dst=0,count=0;
    std::span<const U16> encoded{};
    Input* indexed=nullptr;
    Node* plan=nullptr;
    Size size() const {return indexed?indexed->size:input.size();}
    template<class F> void emit(F f) const {tiles::emit(dst,encoded,f);}
};
struct Scratch {
    std::vector<Interval> pieces;
    std::vector<U8> marked;
};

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
    // A producer may have already reduced a subinterval with two
    // uncrossed endpoints. A physical split inside it is freely movable.
    Size cut(const Input& in,Size s) const {
        if(!s || s>=in.size) return std::min(in.size,s);
        in.interiors<R>(s,s+1,[&](Size lo,Size hi,Size){if(lo<s && s<hi) s=lo;});
        return s;
    }
    Node* leaf(Worker& w,Size ordinal) const {
        const Input in=source();
        auto mark=w.temporary.mark();
        auto* meter=in.meter(w);
        if(meter) meter->local_cells=0;
        const auto start=cut(in,ordinal*book.grain),end=cut(in,(ordinal+1)*book.grain);
        Size base=start;
        Product p{};
        auto push=[&](Product r){p=p.rows?join<false>(w.temporary,p,r,meter):r;};
        auto open=[&](Size stop) {
            if(base==stop) return;
            Block<R> local(book,in,w,base,stop);
            push(local.fold(0,local.n));
        };
        in.interiors<R>(start,end,[&](Size lo,Size hi,Size count) {
            if(lo<start || hi>end) return;
            open(lo);
            push(Product::forced(count));
            base=hi;
        });
        open(end);
        if(p.entries) {
            auto n=Size(p.rows)*p.cols;
            auto* saved=w.output.array<Path>(n);
            std::copy_n(p.entries,n,saved);
            p.entries=saved;
        }
        if(meter) {
            meter->max_cells=std::max(meter->max_cells,meter->local_cells);
            meter->tree_cells+=p.entries?Size(p.rows)*p.cols:0;
            ++meter->tree_nodes;
        }
        w.temporary.restore(mark);
        return w.output.make<Node>(p,nullptr,nullptr,start,end);
    }
    void build(Worker& w,To<Size> done) const {
        auto n=tiles::ceil_div(interval.size(),book.grain);
        if(!n) {interval.count=0;done(w,0);return;}
        auto finish=[op=*this,done](Worker& q,Node* root) {
            op.interval.plan=root;
            op.interval.count=root->summary.only;
            done(q,op.interval.count);
        };
        if(n==1) {finish(w,leaf(w,0));return;}
        tiles::adjacent(w,{0,n},1,
            [op=*this](Worker& q,Range r,To<Node*> forward) {
                forward(q,op.leaf(q,r.lo));
            },
            [op=*this](Worker& q,Node* l,Node* r) {
                auto* t=op.source().meter(q);
                auto p=join<false>(q.output,l->summary,r->summary,t);
                if(t) {++t->tree_nodes;t->tree_cells+=p.entries?Size(p.rows)*p.cols:0;}
                return q.output.make<Node>(p,l,r,l->start,r->stop);
            },To<Node*>::bind(w,finish));
    }
    void place(Worker& w,U16* dst,To<Size> done) const {
        if(!interval.count) {done(w,0);return;}
        if(!dst) dst=w.destination.array<U16>(interval.count);
        interval.encoded={dst,interval.count};
        tiles::descend(w,interval.plan,Position{},divide,[op=*this,dst](Worker& q,const Node* p,Position pos,To<Size> end) {
            auto [a,b,base]=pos;
            const auto in=op.source();
            const auto mark=q.temporary.mark();
            auto* meter=in.meter(q);
            if(meter) meter->local_cells=0;
            Block<R> local(op.book,in,q,p->start,p->stop);
            auto result=local.fold(0,local.n);
            local.emit(0,local.n,a,b,base,dst,op.interval.count);
            auto count=result.at(a,b).value;
            if(meter) {
                meter->output+=count;
                meter->max_cells=std::max(meter->max_cells,meter->local_cells);
            }
            q.temporary.restore(mark);
            end(q,count);
        },done);
    }
};

// A local reduction can run during production as soon as both
// endpoints are beyond the reach of every exterior match.
template<bool R>
inline const tiles::Interior* prepare(Worker& w,const Vocab& v,Bytes bytes) {
    const Size n=bytes.size(),halo=v.max_len-1;
    const auto reach=tiles::hardware().line/2;
    if(n<2*(halo+reach)+tiles::hardware().line || n>v.grain) return nullptr;
    const Input input{bytes,n,nullptr,nullptr,nullptr};
    Match<R> x(v,input,w,0,n);
    Size a=halo,b=n-halo;
    while(a<halo+reach && x.reach(a)) ++a;
    while(b>n-halo-reach && x.reach(b)) --b;
    if(a==halo+reach || b==n-halo-reach) return nullptr;
    auto mark=w.temporary.mark();
    Block<R> local(v,input,w,a,b);
    auto k=local.fold(0,local.n).only;
    w.temporary.restore(mark);
    return w.output.make<tiles::Interior>(R?n-b:a,R?n-a:b,k);
}
inline tiles::Octets borrowed(Worker& w,const Vocab* v,Bytes x,tiles::Readers* owner=nullptr) {
    const tiles::Interior* p=nullptr;
    if(v && v->method && v->max_len>1)
        p=v->method==1?prepare<true>(w,*v,x):prepare<false>(w,*v,x);
    return {x,owner,p};
}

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
