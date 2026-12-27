// Finite-product source adapter for ccctok. Rank and inverse are the
// joint Frontier from 3aa42966. A transport buffer never defines a cut.
#pragma once
#include "../ccctok.h"
#include "tile.h"
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <tuple>
#include <string>

namespace cca::field {
using U=U64;
using Index=std::vector<U>;
using std::invalid_argument;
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

  bool contains(std::span<const U> x) const {
    if (x.size()!=end.size()) return false;
    bool fresh=false;
    for (size_t a=0;a<x.size();++a) {
      if (x[a]<origin[a] || x[a]>=end[a]) return false;
      fresh |= x[a]>=prev[a];
    }
    return fresh;
  }

  U rank(std::span<const U> x,U lane) const {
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

  template<class Visit> U coordinates(U ordinal,Visit visit) const {
    if (ordinal>=size) throw invalid_argument("site outside frontier");
    bool overlap=true;
    for (size_t a=0;a<end.size();++a) {
      const U stride=outer[a]-inner[a];
      const U n=overlap ? (prev[a]-origin[a])*stride : 0;
      if (ordinal<n) {
        visit(a,origin[a]+ordinal/stride);
        ordinal%=stride;
      } else {
        ordinal-=n;
        visit(a,(overlap ? prev[a] : origin[a])+ordinal/outer[a]);
        ordinal%=outer[a];
        overlap=false;
      }
    }
    return ordinal;
  }

  std::pair<Index,U> address(U ordinal) const {
    Index x(end.size());
    U lane=coordinates(ordinal,[&](size_t i,U a){x[i]=a;});
    return {std::move(x),lane};
  }
};

struct Shape {
    U h,w,n;
    Index ys,xs;
    Shape(U height,U width,U frames):h(height),w(width),n(frames),ys{height},xs{width} {
        if (!h||!w||!n || w>kMaxExtent/h/4 || n>UINT32_MAX) throw invalid_argument("field dimensions");
        while (ys.back()>1 || xs.back()>1) {
            ys.push_back((ys.back()+1)/2);
            xs.push_back((xs.back()+1)/2);
        }
        std::reverse(ys.begin(),ys.end());
        std::reverse(xs.begin(),xs.end());
    }
    U depth() const {return xs.size()-1;}
    U row_size() const {return h*w*4;}
    Frontier shell(U d) const {
        return Frontier({0,0},{ys.at(d),xs.at(d)},{d?ys[d-1]:0,d?xs[d-1]:0},1);
    }
};

using Color=std::array<int,4>;
inline Color channels(U32 pixel) {
    return {U8(pixel),U8(pixel>>8),U8(pixel>>16),U8(pixel>>24)};
}
inline U32 pixel(const Color& x) {
    U32 p=0;
    for (int c=0;c<4;++c) p |= U32(std::clamp(x[c],0,255))<<(8*c);
    return p;
}
inline Color difference(Color a,Color b) {
    for(int c=0;c<4;++c) a[c]-=b[c];
    return a;
}
inline Color smooth(Color a,Color b) {
    for(int c=0;c<4;++c) a[c]=(a[c]+b[c])>>1;
    return a;
}
inline auto expand(Color s,Color d) {
    Color a,b;
    for(int c=0;c<4;++c) {
        b[c]=s[c]-(d[c]>>1);
        a[c]=b[c]+d[c];
    }
    return std::pair(a,b);
}
// Integer Haar lifting. A lone odd child passes through unchanged. The
// signed green differences are a reversible triangular color transform.
inline Color decorrelate(Color c) {return {c[1],c[0]-c[1],c[2]-c[1],c[3]};}
inline Color correlate(Color c) {return {c[1]+c[0],c[0],c[2]+c[0],c[3]};}
constexpr U32 neutral=0xff808080;
struct Bands {Color low,x,y,xy;};
inline Bands lift(Color a,Color b,Color c,Color d) {
    auto l=smooth(a,c),r=smooth(b,d),u=difference(a,c),v=difference(b,d);
    return {smooth(l,r),difference(l,r),smooth(u,v),difference(u,v)};
}

struct Work {U painted=0,lifted=0,live=0,peak=0,events=0,rectangles=0;};
// Rate-one chirplet on [lo,hi). Smooth is the normalized real zero bin.
// Contrast is the imaginary centered -1 bin, stripped of DC and scaled to
// unit response to a step at the split. Each real measurement introduces
// exactly one independent real coordinate. Pivot weights are implicit.
struct ClockPlan {
    static constexpr I64 scale=I64(1)<<32;
    using Wide=__int128_t;
    struct Address {U32 depth=0,rank=0,parent=0,start=0,filter=0;};
    // An interval's weights depend only on its length and whether
    // the row measures smooth or contrast. Each bisection depth has
    // at most two lengths. The sum of shared filter lengths is O(n).
    std::vector<std::vector<I64>> filters;
    std::vector<Address> addresses;
    std::vector<std::vector<U32>> rows;
    U32 n;
    explicit ClockPlan(U32 frames):addresses(frames),rows(1),n(frames) {
        if(n>1) {measure(1,n,1,0,0);divide(1,n,1,1);}
    }
    void measure(U32 lo,U32 hi,U32 pivot,U32 depth,U32 parent) {
        if(rows.size()<=depth) rows.resize(depth+1);
        auto& row=rows[depth];
        auto& a=addresses[pivot];
        a={depth,U32(row.size()),parent,lo,0};
        row.push_back(pivot);
        if (hi-lo<=1+bool(depth)) return;
        const U32 count=hi-lo-1-bool(depth);
        // Filter 0 is the smooth measurement. Contrasts of the
        // same length have a different normalization.
        for (U32 i=1;i<filters.size();++i) if (filters[i].size()==count) {
            a.filter=i;
            return;
        }
        a.filter=U32(filters.size());
        auto& f=filters.emplace_back(count);
        const auto weights=[=](U32 i) {
            const auto u=((i-lo)+.5)/double(hi-lo)-.5;
            const auto tau=2*std::numbers::pi;
            return std::pair(std::cos(tau*u*u),std::sin(tau*(u-u*u)));
        };
        double dc=0,ac=0,right_dc=0,right_ac=0;
        for (U32 t=lo;t<hi;++t) {
            const auto [g,h]=weights(t);
            dc+=g; ac+=h;
            if (t>=pivot) {right_dc+=g;right_ac+=h;}
        }
        const double norm=depth ? right_ac-right_dc*(ac/dc) : dc;
        double tail=0;
        for (U32 t=hi;t-->lo;) {
            const auto [g,h]=weights(t);
            tail+=depth ? h-g*(ac/dc) : g;
            if (t==pivot || t==lo) continue;
            f[t-lo-1-(depth && t>pivot)]=std::llround(scale*(tail/norm));
        }
    }
    void divide(U32 lo,U32 hi,U32 depth,U32 parent) {
        if(hi-lo<2) return;
        const U32 mid=lo+(hi-lo)/2;
        measure(lo,hi,mid,depth,parent);
        divide(lo,mid,depth+1,mid);
        divide(mid,hi,depth+1,mid);
    }
    static I64 nearest(Wide x) {return I64((x+scale/2)>>32);}
};

inline U read_int(std::span<const U8>& b) {
    U v=0;
    for (U shift=0;shift<64&&!b.empty();shift+=7) {
        U8 x=b.front();
        b=b.subspan(1);
        v|=U(x&127)<<shift;
        if (x<128) return v;
    }
    throw invalid_argument("incomplete source coordinate");
}
// A word is the immutable image of one occupied block of 64 ranks at
// one tick. Its tail is the two already ordered CCC digit streams. A
// missing block has no header, no digits and no temporal work item.
struct Word {
    Word* next;
    U base,mask;
    U32 tick,extra;
    U size() const {return std::popcount(mask);}
    const U8* digits() const {return reinterpret_cast<const U8*>(this+1);}
    struct Values {
        const U8* next;
        std::span<const U8> carry;
        explicit Values(const Word& w):next(w.digits()),carry(next+w.size(),w.extra) {}
        int32_t take() {
            const U v=*next++;
            return int32_t(zigzag_nz_decode(v==255 ? v+read_int(carry) : v));
        }
    };
    template<class F> void each(F f) const {
        Values v(*this);
        for(U b=mask;b;b&=b-1) f(std::countr_zero(b),v.take());
    }
};

struct Pack {
    U mask=0;
    U32 n=0,e=0;
    U8 data[64],carry[5*64];
    void add(U i,int32_t v) {
        mask|=U(1)<<i;
        U z=zigzag_nz_encode(v);
        data[n++]=U8(std::min<U>(255,z));
        if (z>=255) {
            z-=255;
            while(z>=128) {carry[e++]=U8(z|128);z>>=7;}
            carry[e++]=U8(z);
        }
    }
    Word* write(tile::Arena& arena,U base,U32 t) {
        auto w=arena.emit<Word>(n+e);
        *w={nullptr,base,mask,t,e};
        auto* p=reinterpret_cast<U8*>(w+1);
        std::memcpy(p,data,n);
        if (e) std::memcpy(p+n,carry,e);
        mask=n=e=0;
        return w;
    }
};
struct Track {
    Word *head=nullptr,*tail=nullptr;
    U words=0,digits=0,extra=0;
    void append(Word* w) {
        ++words;digits+=w->size();extra+=w->extra;
        if (tail) tail->next=w; else head=w;
        tail=w;
        w->next=nullptr;
    }
    struct Cursor {
        const Word* w;
        U bits,rank;
        Word::Values values;
        explicit Cursor(const Track& t):w(t.head),bits(w->mask),rank(w->base+std::countr_zero(bits)),values(*w) {}
        int32_t take() {
            const auto v=values.take();
            if (!(bits&=bits-1)) {
                if (!(w=w->next)) {rank=UINT64_MAX;return v;}
                bits=w->mask;
                values=Word::Values(*w);
            }
            rank=w->base+std::countr_zero(bits);
            return v;
        }
    };
    bool operator==(const Track& r) const {
        if (!head || !r.head) return !head && !r.head;
        if (head->tick!=r.head->tick) return false;
        Cursor a(*this),b(r);
        while (a.rank!=UINT64_MAX && a.rank==b.rank)
            if (a.take()!=b.take()) return false;
        return a.rank==UINT64_MAX && b.rank==UINT64_MAX;
    }
};

struct Planes {
    tile::Owner table;
    std::vector<tile::Arena> stores;
    std::vector<tile::Buffer<Track>> rows;
    struct Pending:Pack {U base=0; U32 tick=0;};
    tile::Buffer<Pending> tails;
    U count=0,words=0,bytes=0,products=0;
    explicit Planes(const Shape& g,tile::Owner storage=tile::local(),U lanes=1):
        table(std::move(storage)),tails(*table) {
        stores.reserve(lanes);
        for(U i=0;i<lanes;++i) stores.emplace_back(*table);
        rows.reserve(4*(g.depth()+1));
        for(U i=0;i<4*(g.depth()+1);++i) rows.emplace_back(*table);
    }
    static U32 tick(const Track& track) {return track.head->tick;}
    void record(Track& track,Word* w) {
        track.append(w);
        ++words;
        count+=w->size();
        bytes+=sizeof(*w)+w->size()+w->extra;
    }
    void flush(U group) {
        auto& b=tails[group];
        if (!b.mask) return;
        auto& r=rows[group];
        if (r.empty() || tick(r.back())!=b.tick) r.push_back({});
        record(r.back(),b.write(stores.front(),b.base,b.tick));
    }
    void begin() {
        for(auto& b:tails.resize(rows.size())) {b.mask=0;b.n=b.e=0;b.base=0;b.tick=0;}
    }
    void push(U group,U32 t,U rank,int32_t v) {
        auto& b=tails[group];
        const U base=rank&~U(63);
        if (base!=b.base || t!=b.tick) {flush(group);b.base=base;b.tick=t;}
        b.add(rank&63,v);
    }
    void finish() {
        for(U i=0;i<tails.size();++i) flush(i);
        tails.reset();
    }
    void retire() {rows.clear();stores.clear();}
    std::pair<U,U> tracks() const {
        U active=0,extent=0;
        for (const auto& r:rows) if (!r.empty()) {
            active+=r.size();
            extent+=U(tick(r.back()))+1;
        }
        return {active,extent};
    }
    U octets() const {return bytes;}
    bool operator==(const Planes& b) const {
        if (count!=b.count || rows.size()!=b.rows.size()) return false;
        for (U i=0;i<rows.size();++i) if(!std::ranges::equal(rows[i],b.rows[i])) return false;
        return true;
    }
};

// A horizontal fragment owns the changes of one band in one parent
// row of a spatial tile. It carries only actual differences. The row
// frontiers are independent destinations, including at odd boundaries.
struct Fragment {
    using Delta=std::array<int16_t,4>;
    Fragment *next;
    U key,start;
    U32 level,mask;
    Delta* values() {return reinterpret_cast<Delta*>(this+1);}
    struct Writer {
        U32 mask=0,n=0;
        Delta data[16];
        void add(U x,Color v) {
            if (!(v[0]|v[1]|v[2]|v[3])) return;
            v=decorrelate(v);
            // XY is at most 510. Subtraction and decorrelation give 2040.
            data[n++]={int16_t(v[0]),int16_t(v[1]),int16_t(v[2]),int16_t(v[3])};
            mask|=1u<<x;
        }
        void emit(tile::Arena& dst,Fragment*& head,U key,U start,U32 level) const {
            if (!mask) return;
            auto f=dst.emit<Fragment>(n*sizeof(Delta));
            *f={head,key,start,level,mask};
            std::memcpy(f->values(),data,n*sizeof(Delta));
            head=f;
        }
    };
};

// The scan order here is the two-axis Frontier. For output width W,
// low width K and low height H the ordered strips are
// X[y,x] -> y*(W-K)+x, Y[y,x] -> H*(W-K)+y*W+x, XY -> Y+K.
// Physical tile order is never part of the rank.
inline void concatenate(Track& dest,const Track& part) {
    if(!part.head) return;
    if(dest.tail) dest.tail->next=part.head;
    else dest.head=part.head;
    dest.tail=part.tail;
    dest.words+=part.words;
    dest.digits+=part.digits;
    dest.extra+=part.extra;
}

// Five levels of one 32-row stripe. Keep the X strip separate from
// Y/XY so independent stripes concatenate by rank without sorting words.
class RowChanges {
public:
    struct Packet {
        Packet* next;
        U32 tick;
        Track lanes[2][4];
    };
    struct Series {Packet *first,*last;};
private:
    struct Row {
        Fragment* first;
        Fragment* last;
        U origin;
    };
    Row rows[93];
    U occupied[2]{};
    const Shape& g;
    U d;
    static void pack(Row& r,U32 tick,tile::Arena& dst,Track* lanes) {
        Pack p[4];
        U base=r.origin;
        auto flush=[&]{
            for(U c=0;c<4;++c) if(p[c].mask)
                lanes[c].append(p[c].write(dst,base,tick));
        };
        for(auto f=r.first;f;f=f->next) {
            auto* delta=f->values();
            const U next=r.origin+((f->start-r.origin)&~U(63));
            if (next!=base) {flush();base=next;}
            const U shift=f->start-base;
            for(U32 bits=f->mask;bits;bits&=bits-1,++delta) {
                const U i=shift+std::countr_zero(bits);
                for (U c=0;c<4;++c) if(auto v=(*delta)[c]) p[c].add(i,v);
            }
        }
        flush();
    }
public:
    RowChanges(const Shape& shape,U depth):g(shape),d(depth) {}
    void join(Fragment* f) {
        while(f) {
            auto next=f->next;
            const U depth=f->level,y=f->key/2,h=g.ys[depth-1];
            const U half=16>>(d-depth),base=3*(32-2*half);
            const U key=base+(y<h?y%half:half+2*((y-h)%half)+(f->key&1));
            const U bit=U(1)<<(key%64);
            auto& r=rows[key];
            if(!(occupied[key/64]&bit)) {
                occupied[key/64]|=bit;
                const U w=g.xs[depth],k=g.xs[depth-1];
                r={f,nullptr,y<h ? y*(w-k) : h*(w-k)+(y-h)*w+(f->key&1)*k};
            } else r.last->next=f;
            r.last=f;
            f->next=nullptr;
            f=next;
        }
    }
    bool drain(Series* series,U32 tick,tile::Arena& scratch,tile::Arena& dest) {
        if(!(occupied[0]|occupied[1])) return false;
        for(U i=0;i<2;++i) for(U bits=std::exchange(occupied[i],0);bits;bits&=bits-1) {
            auto& r=rows[i*64+std::countr_zero(bits)];
            const auto depth=r.first->level;
            const bool lower=r.first->key/2>=g.ys[depth-1];
            auto& a=series[d-depth];
            if(!a.last || a.last->tick!=tick) {
                auto* p=scratch.emit<Packet>();
                p->next=nullptr;p->tick=tick;
                if(a.last) a.last->next=p;
                else a.first=p;
                a.last=p;
            }
            pack(r,tick,dest,a.last->lanes[lower]);
        }
        return true;
    }
};

// Map a rectangular update to a sparse grid of 32x32 leaf tiles. Five
// separable Haar lifts fit the same grid. The exported change in the
// low band is the sole input to the next coarser grid.
class Pyramid {
    static constexpr U shift=5,side=1<<shift;
    struct Line {U32 mask,v[side];};
    struct Patch {
        Line* lines[side];
        U32 fill;
        bool cover;
    };
    struct Quad {
        U32 p[4];
        bool flat() const {return p[0]==p[1] && p[0]==p[2] && p[0]==p[3];}
        Bands bands() const {return lift(channels(p[0]),channels(p[1]),channels(p[2]),channels(p[3]));}
        bool operator==(const Quad&) const=default;
    };
    // A uniform tile owns just one color. Unvisited quads in a mixed
    // tile inherit its original seed. The mask is local to this tile.
    struct Detail {
        static constexpr U size=(side*side-1)/3;
        Detail* free;
        U32 seed,count;
        U seen[(size+63)/64];
        Quad cells[size];
        Quad read(U i) const {
            if ((seen[i>>6]>>(i&63))&1) return cells[i];
            return {seed,seed,seed,seed};
        }
        void put(U i,const Quad& before,const Quad& after) {
            count+=int(before.flat())-int(after.flat());
            cells[i]=after;
            seen[i>>6]|=U(1)<<(i&63);
        }
    };
    struct Block {
        U32 average,old;
        Detail* detail;
        Patch* patch;
        Fragment* output;
    };
    struct Lane {
        tile::Arena persistent,fragments;
        Detail* free=nullptr;
        U lifted=0,claimed=0;
        Line low[2][side/2];
        explicit Lane(tile::Table& table):persistent(table),fragments(table) {}
        Detail* acquire(U32 seed) {
            Detail* p=free;
            if(p) free=p->free;
            else p=persistent.emit<Detail>();
            p->seed=seed;p->count=0;
            std::fill_n(p->seen,std::size(p->seen),0);
            ++claimed;
            return p;
        }
        void release(Detail* p) {p->free=free;free=p;--claimed;}
    };
    struct Grid {
        static constexpr U chunk=128;
        const Shape& g;
        const U d,nx,band;
        U32 seed;
        tile::Arena directory,patches;
        tile::Buffer<Block*> slots;
        tile::Buffer<U> pending;
        Grid(const Shape& shape,U depth,U row,U32 bg,tile::Table& mem):
            g(shape),d(depth),nx((g.xs[d]+side-1)>>shift),band(row),seed(bg),
            directory(mem),patches(mem),slots(mem),pending(mem) {
            const U n=nx;
            auto ptr=slots.resize((n+chunk-1)/chunk);
            std::fill(ptr.begin(),ptr.end(),nullptr);
        }
        Block& operator[](U index) {return slots[index/chunk][index%chunk];}
        U32 at(U x,U y) const {
            const auto i=x>>shift;
            if (!slots[i/chunk]) return seed;
            const auto& b=slots[i/chunk][i%chunk];
            x&=side-1; y&=side-1;
            if (auto a=b.patch) {
                if (auto line=a->lines[y];line && (line->mask>>x&1)) return line->v[x];
                if (a->cover) return a->fill;
            }
            if (!b.detail) return b.average;
            return b.detail->read((y/2)*(side/2)+x/2).p[2*(y&1)+(x&1)];
        }
        void set(U left,U top,U right,U bottom,U32 value) {
            for(U y=top,dy;y<bottom;y=dy) {
                const U by=y&~(side-1),yend=std::min(g.ys[d],by+side);
                dy=std::min(bottom,yend);
                for(U x=left,dx;x<right;x=dx) {
                    const U bx=x&~(side-1),xend=std::min(g.xs[d],bx+side);
                    dx=std::min(right,xend);
                    const auto i=bx>>shift;
                    auto& slot=slots[i/chunk];
                    if(!slot) {
                        if(seed==value) continue;
                        struct Page {Block blocks[chunk];};
                        slot=directory.emit<Page>()->blocks;
                        std::fill_n(slot,chunk,Block{seed,seed,nullptr,nullptr,nullptr});
                    }
                    auto& b=slot[i%chunk];
                    if(!b.patch) {
                        if(!b.detail && b.average==value) continue;
                        pending.push_back(i);
                        b.patch=patches.emit<Patch>();
                        *b.patch={};
                    }
                    auto& p=*b.patch;
                    if (x==bx && dx==xend && y==by && dy==yend) {
                        p={{},value,true};
                        continue;
                    }
                    const U32 mask=U32((U(1)<<(dx-bx))-(U(1)<<(x-bx)));
                    for (U k=y-by;k<dy-by;++k) {
                        auto& r=p.lines[k];
                        if(!r) {r=patches.emit<Line>();r->mask=0;}
                        r->mask|=mask;
                        std::fill(r->v+(x-bx),r->v+(dx-bx),value);
                    }
                }
            }
        }
        static U32 pairs(U32 a) {
            a=(a|(a>>1))&0x55555555u;
            a=(a|(a>>1))&0x33333333u;
            a=(a|(a>>2))&0x0f0f0f0fu;
            a=(a|(a>>4))&0x00ff00ffu;
            return (a|(a>>8))&0x0000ffffu;
        }
        // Destination-passing scan. The old children and their new
        // exposures are both available until the last band consumes them.
        void reduce(U index,Lane& lane) {
            auto& block=(*this)[index];
            auto& patch=*block.patch;
            block.output=nullptr;
            block.old=block.average;
            U x0=index<<shift,y0=band<<shift;
            if (!d) {
                block.average=patch.lines[0]?patch.lines[0]->v[0]:patch.fill;
                return;
            }
            if (patch.cover && !block.detail &&
                std::none_of(std::begin(patch.lines),std::end(patch.lines),[](auto p){return p;})) {
                block.average=patch.fill;
                return;
            }
            if (!block.detail) block.detail=lane.acquire(block.average);
            auto& data=*block.detail;
            U offset=0;
            for(U step=0;step<std::min(d,shift);++step) {
                const U depth=d-step,pitch=side>>(step+1);
                const U w=g.xs[depth],h=g.ys[depth],k=g.xs[depth-1],l=g.ys[depth-1];
                const U nx=std::min(w-x0,pitch*2),ny=std::min(h-y0,pitch*2);
                const bool cover=!step && patch.cover;
                const U32 full=cover?U32((U(1)<<nx)-1):0;
                for(U y=0;2*y<ny;++y) {
                    const auto src=[&](U i)->const Line* {
                        return i>=ny?nullptr:(step ? lane.low[(step-1)&1]+i : patch.lines[i]);
                    };
                    const auto* a=src(2*y);
                    const auto* b=src(2*y+1);
                    const U32 ma=a?a->mask:0,mb=b?b->mask:0;
                    auto& dst=lane.low[step&1][y];
                    dst.mask=0;
                    if (!(ma|mb|full)) continue;
                    Fragment::Writer X,Y,XY;
                    const U32 dirty=pairs(ma|mb|full);
                    for(U32 bits=dirty;bits;bits&=bits-1) {
                        const U x=std::countr_zero(bits);
                        const U j=offset+y*pitch+x;
                        const Quad prev=data.read(j);
                        const auto read=[&](const Line* line,U32 mask,U i,U32 fallback) {
                            return ((mask>>i)&1) ? line->v[i] : (cover ? patch.fill : fallback);
                        };
                        Quad cur;
                        cur.p[0]=read(a,ma,2*x,prev.p[0]);
                        cur.p[1]=2*x+1==nx?cur.p[0]:read(a,ma,2*x+1,prev.p[1]);
                        cur.p[2]=2*y+1<ny ? read(b,mb,2*x,prev.p[2]) : cur.p[0];
                        cur.p[3]=2*y+1==ny ? cur.p[1] :
                                 (2*x+1==nx?cur.p[2]:read(b,mb,2*x+1,prev.p[3]));
                        if(cur==prev) continue;
                        ++lane.lifted;
                        data.put(j,prev,cur);
                        const auto before=prev.bands(),now=cur.bands();
                        if (before.low!=now.low) {
                            dst.mask|=1u<<x;
                            dst.v[x]=pixel(now.low);
                        }
                        X.add(x,difference(now.x,before.x));
                        Y.add(x,difference(now.y,before.y));
                        XY.add(x,difference(now.xy,before.xy));
                    }
                    const U yy=y0/2+y,xx=x0/2,base=l*(w-k)+yy*w+xx;
                    X.emit(lane.fragments,block.output,2*yy+1,yy*(w-k)+xx,depth);
                    Y.emit(lane.fragments,block.output,2*(l+yy),base,depth);
                    XY.emit(lane.fragments,block.output,2*(l+yy)+1,base+k,depth);
                }
                if (pitch==1 || depth==1) {
                    const auto& low=lane.low[step&1][0];
                    if (low.mask) block.average=low.v[0];
                }
                x0/=2;y0/=2;offset+=pitch*pitch;
            }
            if(!data.count) {
                lane.release(block.detail);
                block.detail=nullptr;
            }
        }
    };
    // One owner walks time for an affected stripe. Each level publishes
    // only its changed low samples to the corresponding parent. Other
    // stripes never inspect or wait for a particular display time.
    struct Low {Low* next; U32 tick,x,value;};
    struct Live {Live* next; U32 tick; int change;};
    struct Band {
        Low *first,*last;
        Live *live;
        RowChanges::Series stage[shift];
        Work work;
        U restored;
    };
    struct Owner {
        tile::Arena records;
        tile::Buffer<U32> index;
        Owner(tile::Table& t):records(t),index(t) {}
    };
    struct Stripe {
        const Shape& g;
        Band& band;
        Grid grid;
        Lane lane;
        RowChanges rows;
        tile::Arena &records,&dest;
        Stripe(const Shape& shape,U depth,U y,U32 seed,Band& item,Owner& work,
               tile::Arena& output,tile::Table& storage):
            g(shape),band(item),grid(g,depth,y,seed,storage),lane(storage),
            rows(g,depth),records(work.records),dest(output) {}
        void set(U left,U top,U right,U bottom,U32 v) {
            ++band.work.rectangles;
            band.work.painted+=(right-left)*(bottom-top);
            grid.set(left,top,right,bottom,v);
        }
        void finish(U32 t) {
            auto& active=grid.pending;
            if(active.empty()) return;
            const U before=lane.claimed;
            std::sort(active.begin(),active.end());
            for(U i:active) {
                auto& b=grid[i];
                grid.reduce(i,lane);
                b.patch=nullptr;
                rows.join(b.output);
                if(b.average!=b.old) {
                    auto* v=records.emit<Low>();
                    *v={nullptr,t,U32(i),b.average};
                    if(band.last) band.last->next=v;else band.first=v;
                    band.last=v;
                }
            }
            if(lane.claimed!=before) {
                auto* v=records.emit<Live>();
                *v={band.live,t,int(lane.claimed)-int(before)};
                band.live=v;
            }
            rows.drain(band.stage,t,records,dest);
            active.clear();
            grid.patches.rewind();
            lane.fragments.rewind();
            band.work.lifted=lane.lifted;
        }
        void lower(std::span<const Band> children) {
            const Low* next[side];
            auto tick=UINT32_MAX;
            for(U i=0;i<children.size();++i) {
                next[i]=children[i].first;
                if(next[i]) tick=std::min(tick,next[i]->tick);
            }
            while(tick!=UINT32_MAX) {
                U32 later=UINT32_MAX;
                for(U i=0;i<children.size();++i) {
                    const auto y=(grid.band<<shift)+i;
                    auto& p=next[i];
                    while(p && p->tick==tick) {
                        set(p->x,y,p->x+1,y+1,p->value);
                        p=p->next;
                    }
                    if(p) later=std::min(later,p->tick);
                }
                finish(tick);
                tick=later;
            }
        }
    };
    const Shape& g;
    U32 seed;
    Planes& out;
    tile::Buffer<Band> bands;
    tile::Buffer<U> offset;
    std::vector<Owner> owners;
    void root(const Band& top) {
        const Low* p=top.first;
        U32 last=neutral;
        for(U32 t=0;t<g.n;) {
            const bool changed=p&&p->tick==t;
            const auto value=changed?p->value:seed;
            const auto delta=decorrelate(difference(channels(value),channels(last)));
            for(U c=0;c<4;++c) if(delta[c]) {
                Pack pack;
                pack.add(0,delta[c]);
                auto w=pack.write(out.stores[0],0,t);
                out.rows[c].push_back({});
                out.rows[c].back().append(w);
            }
            if(changed) p=p->next;
            if(!p) break;
            last=value;
            t=p->tick;
        }
    }
    void assemble(U lane,U group) {
        const auto depth=group/4,c=group%4;
        const auto stage=(g.depth()-depth)/shift,step=(g.depth()-depth)%shift;
        auto& row=out.rows[group];
        auto& index=owners[lane].index;
        if(index.empty()) std::fill_n(index.resize(g.n).data(),g.n,0);
        for(U part=0;part<2;++part)
            for(U a=offset[stage];a<offset[stage+1];++a)
                for(auto p=bands[a].stage[step].first;p;p=p->next) {
                    const auto& stripe=p->lanes[part][c];
                    if(!stripe.head) continue;
                    auto& j=index[p->tick];
                    if(j>=row.size() || Planes::tick(row[j])!=p->tick) {
                        j=U32(row.size());row.push_back({});
                    }
                    concatenate(row[j],stripe);
                }
        if(row.size()>1) std::sort(row.begin(),row.end(),[](const Track& a,const Track& b){
            return Planes::tick(a)<Planes::tick(b);
        });
    }
public:
    Work work;
    U restored=0,holds=0;
    Pyramid(const Shape& shape,U32 background,Planes& dest):
        g(shape),seed(background),out(dest),bands(*dest.table),offset(*dest.table) {
        U n=0;
        for(U d=g.depth();;d-=shift) {
            offset.push_back(n);
            n+=(g.ys[d]+side-1)>>shift;
            if(d<=shift) break;
        }
        offset.push_back(n);
        for(auto& b:bands.resize(n)) b={};
        const auto count=tile::partitions(std::max<U>(offset[1],out.rows.size()-4));
        owners.reserve(count);
        for(U i=0;i<count;++i) owners.emplace_back(*dest.table);
        while(dest.stores.size()<count) dest.stores.emplace_back(*dest.table);
    }
    template<class Source>
    void map(Source source) {
        for(U i=0;i+1<offset.size();++i) {
            const auto depth=g.depth()-i*shift,n=offset[i+1]-offset[i];
            tile::map_tiles({n,owners.size(),g.xs[depth]*side*sizeof(U32),sizeof(Stripe)},[&](U lane,U y) {
                Stripe stripe(g,depth,y,seed,bands[offset[i]+y],owners[lane],out.stores[lane],*out.table);
                if(!i) source(lane,y,stripe);
                else {
                    const U at=offset[i-1]+(y<<shift);
                    stripe.lower({bands.data()+at,std::min(side,offset[i]-at)});
                }
            });
        }
        root(bands.back());
        tile::map_tiles({out.rows.size()-4,owners.size(),sizeof(Track)*g.n},[&](U lane,U group) {
            assemble(lane,group+4);
        });
        tile::Buffer<int> live(*out.table);
        std::fill_n(live.resize(g.n).data(),g.n,0);
        for(auto& b:bands) {
            work.lifted+=b.work.lifted;
            work.rectangles+=b.work.rectangles;
            work.painted+=b.work.painted;
            restored+=b.restored;
            for(auto* p=b.live;p;p=p->next) live[p->tick]+=p->change;
        }
        int current=0;
        for(auto& delta:live) {
            current+=delta;
            work.peak=std::max(work.peak,U(current));
            delta=0;
        }
        for(const auto& r:out.rows) for(auto& t:r) {
            out.words+=t.words;out.count+=t.digits;
            out.bytes+=t.words*sizeof(Word)+t.digits+t.extra;
            live[Planes::tick(t)]=1;
        }
        holds=std::count(live.begin()+1,live.end(),0);
        work.live=current;
        work.events=out.count;
    }
};

// Exchange the time and block axes by merging occupied runs. The merge
// compares one key per support word, never one key per coefficient.
struct Blocks {
    struct Job {
        U begin,end,group;
        Word* result;
        U moving;
    };
    tile::Buffer<const Word*> input;
    tile::Buffer<Job> jobs;
    explicit Blocks(const Planes& src):input(*src.table),jobs(*src.table) {
        input.reserve(src.words);
        tile::Buffer<const Word*> heads(*src.table);
        const auto later=[](auto x,auto y){return x->base>y->base;};
        for(U g=0;g<src.rows.size();++g) {
            for(auto& track:src.rows[g]) heads.push_back(track.head);
            if(heads.empty()) continue;
            std::make_heap(heads.begin(),heads.end(),later);
            while (!heads.empty()) {
                const U base=heads[0]->base,begin=input.size();
                do {
                    auto v=heads[0];
                    input.push_back(v);
                    const auto* next=v->next;
                    if (!next) {
                        next=heads.back();heads.resize(heads.size()-1);
                        if (heads.empty()) break;
                    }
                    U i=0;
                    while(2*i+1<heads.size()) {
                        U j=2*i+1;
                        if (j+1<heads.size() && later(heads[j],heads[j+1])) ++j;
                        if (!later(next,heads[j])) break;
                        heads[i]=heads[j];i=j;
                    }
                    heads[i]=next;
                } while(heads[0]->base==base);
                jobs.push_back({begin,input.size(),g,nullptr,0});
            }
        }
    }
    std::span<const Word* const> view(const Job& j) const {return {input.data()+j.begin,j.end-j.begin};}
};

// Reduce into register groups instead of updating an array of sums on
// every incidence. The dependency graph is the same in both directions.
// A row stores its pivot and the list of arriving changes until consumed.
struct Projection {
    using Wide=ClockPlan::Wide;
    struct Node {
        U marks,own_mask,peak;
        U32 link;
        U taps;
        int32_t own[64];
    };
    struct Tap {U previous;U32 t;I64 weight;};
    U products=0;
    tile::Buffer<Node> nodes;
    tile::Buffer<U32> head;
    tile::Buffer<Tap> taps;
    explicit Projection(tile::Table& table,const ClockPlan& p):nodes(table),head(table),taps(table) {
        for(auto& node:nodes.resize(p.n)) node.marks=0;
        auto h=head.resize(p.rows.size());
        std::fill(h.begin(),h.end(),0);
    }
    // Binary64 exactly represents integers up through 2^53. Bound every
    // product and every partial sum by the absolute row sum. The exact
    // integer law includes decoding prefixes and wide arbitrary clocks.
    bool fits(const Node& a) const {
        Wide norm=0;
        for(U j=a.taps;j;j=taps[j-1].previous) {
            auto& tap=taps[j-1];
            norm+=Wide(std::abs(tap.weight))*nodes[tap.t].peak;
        }
        return norm<=(Wide(1)<<53);
    }
    template<bool Inverse,class Acc>
    void reduce(Node& a,Pack& pack) const {
        constexpr U width=std::is_same_v<Acc,double>?16:2;
        if constexpr(Inverse) a.peak=0;
        for(U lo=0;lo<64;lo+=width) {
            const U valid=(a.marks>>lo)&((U(1)<<width)-1);
            if (!valid) continue;
            Acc sum[width]{};
            for(U j=a.taps;j;) {
                const auto tap=taps[j-1];
                j=tap.previous;
                const auto& input=nodes[tap.t];
                if (!((input.own_mask>>lo)&valid)) continue;
                const auto w=Acc(tap.weight);
                // Integer address generation and mask evaluation for
                // the next row are independent of these accumulators.
                for(U i=0;i<width;++i) sum[i]+=w*Acc(input.own[lo+i]);
            }
            for (U bits=valid;bits;bits&=bits-1) {
                const auto i=std::countr_zero(bits);
                I64 rounded;
                if constexpr(std::is_same_v<Acc,double>)
                    rounded=(I64(sum[i])+ClockPlan::scale/2)>>32;
                else rounded=ClockPlan::nearest(sum[i]);
                const I64 v=a.own[lo+i]+(Inverse?-rounded:rounded);
                if (v<INT32_MIN || v>INT32_MAX) throw invalid_argument("temporal range");
                if constexpr(Inverse) {
                    a.own[lo+i]=int32_t(v);
                    a.peak=std::max(a.peak,U(std::abs(v)));
                }
                if(v) pack.add(lo+i,int32_t(v));
            }
        }
    }
    template<bool Inverse>
    void apply(const ClockPlan& p,std::span<const Word* const> x,Blocks::Job& job,tile::Arena& dst) {
        const auto base=x.front()->base;
        taps.clear();
        auto touch=[&](U32 t,U lanes)->Node& {
            auto& a=nodes[t];
            if (!a.marks) {
                auto& top=head[p.addresses[t].depth];
                a.link=top;top=t;
                a.own_mask=a.taps=a.peak=0;
                std::fill_n(a.own,64,0);
            }
            a.marks|=lanes;
            return a;
        };
        auto output=[&](Word* w){w->next=job.result;job.result=w;};
        for(auto* w:x) {
            if(!w->tick) {
                auto* copy=dst.emit<Word>(w->size()+w->extra);
                std::memcpy(copy,w,sizeof(Word)+w->size()+w->extra);
                output(copy);
                continue;
            }
            job.moving|=w->mask;
            auto& a=touch(w->tick,w->mask);
            a.own_mask=w->mask;
            w->each([&](U i,int32_t v){
                a.own[i]=v;
                if constexpr(!Inverse) a.peak=std::max(a.peak,U(std::abs(I64(v))));
            });
        }
        Pack pack;
        for(U level=head.size();level-->0;) {
            for(U32 t=std::exchange(head[level],0);t;t=nodes[t].link) {
                auto& a=nodes[t];
                if(fits(a)) reduce<Inverse,double>(a,pack);
                else reduce<Inverse,Wide>(a,pack);
                if constexpr(Inverse) a.own_mask=pack.mask;
                if(pack.mask) output(pack.write(dst,base,t));
                a.marks=0;
                if(!a.own_mask) continue;
                for(U32 parent=p.addresses[t].parent;parent;parent=p.addresses[parent].parent) {
                    const auto& addr=p.addresses[parent];
                    const auto w=p.filters[addr.filter][t-addr.start-1-(addr.depth && t>parent)];
                    if(!w) continue;
                    products+=std::popcount(a.own_mask);
                    auto& r=touch(parent,a.own_mask);
                    taps.push_back({r.taps,t,w});
                    r.taps=taps.size();
                }
            }
        }
    }
};

// Finite products are packed by max(space depth, time depth), then
// appearance before motion, then temporal support, color lane, y, x.
struct Layout {
    Shape g;
    ClockPlan time;
    struct Part {U start,stop,sd,td;};
    struct Layer {U size=0;std::vector<Part> parts;};
    std::vector<Frontier> space;
    std::vector<Layer> layers;
    explicit Layout(const Shape& shape):g(shape),time(g.n),
        layers(2*std::max(g.depth()+1,U(time.rows.size()))) {
        for(U sd=0;sd<=g.depth();++sd) space.push_back(g.shell(sd));
        for(U i=0;i<=time.rows.size();++i) {
            U td=i ? i-1 : 0;
            U ticks=i ? time.rows[td].size() : 1;
            if(!ticks) continue;
            for(U sd=0;sd<=g.depth();++sd) {
                auto& layer=layers[2*std::max(td,sd)+bool(i)];
                const U slice=space[sd].size*4;
                if (ticks && slice>(kMaxExtent-layer.size)/ticks) throw invalid_argument("field outside site domain");
                U extent=slice*ticks;
                layer.parts.push_back({layer.size,layer.size+extent,sd,td});
                layer.size+=extent;
            }
        }
    }
    template<bool Inverse,class Input>
    Planes transform(Input&& in,U* moving_rows=nullptr) const {
        Blocks blocks(in);
        constexpr U grain=16;
        const U work=(blocks.jobs.size()+grain-1)/grain;
        const U n=tile::partitions(work);
        Planes out(g,in.table,n);
        {
            std::vector<Projection> maps;
            maps.reserve(n);
            for(U i=0;i<n;++i) maps.emplace_back(*in.table,time);
            tile::map_tiles({work,n,grain*sizeof(Blocks::Job),time.n*sizeof(Projection::Node)},[&](U lane,U batch){
                const auto stop=std::min<U>(blocks.jobs.size(),(batch+1)*grain);
                for(U i=batch*grain;i<stop;++i) {
                    auto& job=blocks.jobs[i];
                    maps[lane].apply<Inverse>(time,blocks.view(job),job,out.stores[lane]);
                }
            },tile::Linear{},[&](U i){tile::retain(blocks.jobs.data()+i*grain);});
            for (auto& map:maps) out.products+=map.products;
        }
        if constexpr(std::is_rvalue_reference_v<Input&&>) in.retire();
        blocks.input.reset();
        // The exclusive destinations below are in canonical order
        // regardless of which lane completed first.
        tile::Buffer<U32> index(*out.table);
        index.resize(time.n);
        std::fill(index.begin(),index.end(),0);
        for(auto& job:blocks.jobs) {
            if (moving_rows) *moving_rows+=std::popcount(job.moving);
            auto& r=out.rows[job.group];
            for(auto* w=job.result;w;) {
                auto next=w->next;
                auto& i=index[w->tick];
                if(i>=r.size() || Planes::tick(r[i])!=w->tick) {i=U32(r.size());r.push_back({});}
                out.record(r[i],w);
                w=next;
            }
        }
        for (auto& r:out.rows) if (r.size()>1)
            std::sort(r.begin(),r.end(),[](const Track& a,const Track& b){return Planes::tick(a)<Planes::tick(b);});
        return out;
    }
    template<class Emit>
    void ordered(Planes& p,U id,Emit emit) const {
        for (auto part:layers.at(id).parts) {
            // The four increasing tick streams can be merged directly.
            // The rank within each temporal depth also increases by tick.
            std::array<std::span<Track>,4> lanes;
            for (U c=0;c<4;++c) lanes[c]=p.rows[part.sd*4+c];
            for (;;) {
                U32 first=UINT32_MAX;
                for (auto& lane:lanes) {
                    while (!lane.empty()) {
                        auto t=p.tick(lane.front());
                        if ((id&1) ? t && time.addresses[t].depth==part.td : !t) {
                            first=std::min(first,t);
                            break;
                        }
                        lane=lane.subspan(1);
                    }
                }
                if (first==UINT32_MAX) break;
                const auto k=time.addresses[first].rank;
                for (U c=0;c<4;++c) {
                    auto& lane=lanes[c];
                    if (lane.empty() || p.tick(lane.front())!=first) continue;
                    const U base=part.start+(4*U(k)+c)*space[part.sd].size;
                    emit(base,lane.front());
                    lane=lane.subspan(1);
                }
                if (!(id&1)) break;
            }
        }
    }
    void place(Planes& out,U layer,U ordinal,int32_t value) const {
        const auto& p=layers.at(layer).parts;
        auto it=std::lower_bound(p.begin(),p.end(),ordinal,[](const Part& p,U v){return p.stop<=v;});
        if (it==p.end()) throw invalid_argument("support outside stage");
        const U rank=ordinal-it->start, size=space[it->sd].size;
        const U lane=rank/size;
        const U32 t=(layer&1)?time.rows[it->td].at(lane/4):0;
        out.push(4*it->sd+lane%4,t,rank%size,value);
    }
};

struct LiveTrack {
    U next=0;
    std::vector<U8> data;
    void push(U rank,int32_t v) {
        append_varint(rank-next,data);
        append_varint(zigzag_nz_encode(v),data);
        next=rank+1;
    }
    struct Cursor {
        std::span<const U8> more;
        U rank=UINT64_MAX;
        Cursor()=default;
        explicit Cursor(const LiveTrack& t):more(t.data) {advance();}
        void advance() {
            if (!more.empty()) rank+=1+read_int(more);
            else rank=UINT64_MAX;
        }
        int32_t take() {
            auto v=int32_t(zigzag_nz_decode(read_int(more)));
            advance();
            return v;
        }
    };
    bool operator==(const LiveTrack&) const=default;
};

// Temporal updates and the active spatial coefficients are signed
// sparse streams. Merge an update without a width x height accumulator.
// Split the ordered spatial shell into horizontal and bottom strips so
// the inverse Haar pass needs only one row pair per admitted depth.
class Renderer {
    struct Live {
        LiveTrack held;
        U bottom_bytes=0,bottom_next=0;
        LiveTrack::Cursor x,bottom;
        void apply(const Track& delta,U split,LiveTrack& scratch) {
            LiveTrack::Cursor before(held);
            Track::Cursor change(delta);
            scratch.next=0;
            scratch.data.clear();
            bottom_bytes=bottom_next=0;
            while (before.rank!=UINT64_MAX || change.rank!=UINT64_MAX) {
                const U rank=std::min(before.rank,change.rank);
                int v=before.rank==rank ? before.take() : 0;
                if (change.rank==rank) v+=change.take();
                if (v) {
                    scratch.push(rank,v);
                    if (rank<split) {
                        bottom_bytes=scratch.data.size();
                        bottom_next=scratch.next;
                    }
                }
            }
            std::swap(held,scratch);
        }
        void rewind() {
            x=LiveTrack::Cursor(held);
            bottom.more=std::span(held.data).subspan(bottom_bytes);
            bottom.rank=bottom_next-1;
            bottom.advance();
        }
    };
    struct Pair {
        std::array<Live,4> lanes;
        struct Detail {Color x,y,xy;};
        std::vector<Detail> row;
        std::vector<Color> a,b;
        U split;
        Pair(const Shape& g,U d):row(g.xs[d-1]),a(g.xs[d]),b(g.xs[d]),
            split(g.ys[d-1]*(g.xs[d]-g.xs[d-1])) {}
    };
    Shape g;
    Color low{};
    std::vector<Pair> levels;
    LiveTrack scratch;
    std::vector<U32> cursor;
    void expand_rows(U d,U y,std::span<const Color> src,std::span<U8> pixels) {
        if (d>levels.size()) {
            // An unrefined region is a single inherited color. Emit the
            // requested pixels directly, including ragged right/bottom edges.
            const U side=U(1)<<(g.depth()-levels.size());
            auto* base=pixels.data()+(g.w*y*side)*4;
            for (U x=0;x<src.size();++x) {
                const U32 value=pixel(src[x]);
                for(U i=x*side;i<std::min(g.w,(x+1)*side);++i) store_le32(base+i*4,value);
            }
            for(U j=1;j<std::min(side,g.h-y*side);++j)
                std::memcpy(base+g.w*j*4,base,g.w*4);
            return;
        }
        auto& level=levels[d-1];
        auto& row=level.row;
        const U w=g.xs[d],k=g.xs[d-1], offset=y*(w-k),under=level.split+y*w;
        const bool bottom=2*y+1<g.ys[d];
        std::fill(row.begin(),row.end(),Pair::Detail{});
        for (U c=0;c<4;++c) {
            auto& side=level.lanes[c].x;
            auto& down=level.lanes[c].bottom;
            while (side.rank<offset+(w-k)) {
                const U i=side.rank-offset;
                row[i].x[c]=side.take();
            }
            if (bottom) {
                while (down.rank<under+k) {
                    const U i=down.rank-under;
                    row[i].y[c]=down.take();
                }
                while (down.rank<under+w) {
                    const U i=down.rank-under-k;
                    row[i].xy[c]=down.take();
                }
            }
        }
        for(U x=0;x<k;++x) {
            const auto& q=row[x];
            auto [l,r]=expand(src[x],correlate(q.x));
            auto [u,v]=expand(correlate(q.y),correlate(q.xy));
            std::tie(level.a[2*x],level.b[2*x])=expand(l,u);
            if (2*x+1<w) std::tie(level.a[2*x+1],level.b[2*x+1])=expand(r,v);
        }
        expand_rows(d+1,2*y,level.a,pixels);
        if (bottom) expand_rows(d+1,2*y+1,level.b,pixels);
    }
public:
    explicit Renderer(const Shape& shape):g(shape),cursor(4*(g.depth()+1)) {levels.reserve(g.depth());}
    void display(const Planes& p,U32 tick,std::span<U8> out) {
        bool dirty=!tick;
        for (U group=0;group<p.rows.size();++group) {
            const auto& time=p.rows[group];
            auto& i=cursor[group];
            if (i>=time.size() || p.tick(time[i])!=tick) continue;
            dirty=true;
            const auto& delta=time[i++];
            U sd=group/4;
            if (!sd) {
                low[group]+=Track::Cursor(delta).take();
                continue;
            }
            while(levels.size()<sd) levels.emplace_back(g,levels.size()+1);
            auto& l=levels[sd-1];
            l.lanes[group%4].apply(delta,l.split,scratch);
        }
        if (!dirty) return;
        for(auto& l:levels) for(auto& lane:l.lanes) lane.rewind();
        auto a=correlate(low),base=channels(neutral);
        for(int i=0;i<4;++i) a[i]+=base[i];
        expand_rows(1,0,std::span(&a,1),out);
    }
};
} // namespace cca::field
