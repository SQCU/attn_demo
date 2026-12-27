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

struct Work {U painted=0,lifted=0,live=0,peak=0,events=0;};
// For a fixed depth, band and y, the increasing quad-child walk
// visits x in order. The lower half has two bands in the same row,
// so keep their chains separate. Only occupied row keys need sorting.
// All storage is reused between display commits.
class RowChanges {
    struct Row {U head=0,tail=0;};
    struct Change {
        U rank,next;
        // An XY detail is in [-510,510]. Temporal subtraction and
        // green decorrelation bound each signed difference by 2040.
        std::array<int16_t,4> value;
    };
    const Shape& g;
    std::span<const Frontier> space;
    Index base;
    std::vector<Row> rows;
    std::vector<std::pair<U,U>> touched;
    std::vector<Change> changes;
public:
    RowChanges(const Shape& shape,std::span<const Frontier> shells):g(shape),space(shells) {
        U n=0;
        for (U h:g.ys) {base.push_back(n);n+=2*h;}
        rows.resize(n);
    }
    bool empty() const {return changes.empty();}
    void add(U d,U y,U x,Color delta) {
        if (!(delta[0]|delta[1]|delta[2]|delta[3])) return;
        const U key=base[d]+2*y+(d && x>=g.xs[d-1]);
        auto& row=rows[key];
        const auto c=decorrelate(delta);
        const U rank=space[d].rank(std::array<U,2>{y,x},0);
        changes.push_back({rank,0,{int16_t(c[0]),int16_t(c[1]),int16_t(c[2]),int16_t(c[3])}});
        if (row.tail) changes[row.tail-1].next=changes.size();
        else {
            row.head=changes.size();
            touched.emplace_back(d,key);
        }
        row.tail=changes.size();
    }
    template<class Emit>
    void drain(Emit emit) {
        std::sort(touched.begin(),touched.end());
        for (auto [d,key]:touched) {
            auto& row=rows[key];
            for (U i=row.head;i;) {
                auto& c=changes[i-1];
                for (U lane=0;lane<4;++lane)
                    if (c.value[lane]) emit(4*d+lane,c.rank,c.value[lane]);
                i=c.next;
            }
            row={};
        }
        touched.clear();
        changes.clear();
    }
};

class Pyramid {
    // The root stores one average. A constant region has no descendants.
    // Pending paints are coalesced until the display event is committed.
    static constexpr U32 empty=UINT32_MAX;
    struct Cell {U32 average=neutral, child=empty, paint=neutral;};
    struct Quad { Cell q[4]; U8 dirty=0; };
    std::vector<Quad> pool;
    U32 free=empty,root=empty,base=neutral,last=neutral;
    const Shape& g;
    U32 allocate(U32 value) {
        U32 i;
        if (free!=empty) {i=free;free=pool[i].q[0].child;}
        else {i=U32(pool.size());pool.emplace_back();}
        for (auto& c:pool[i].q) c={value,empty,value};
        pool[i].dirty=0;
        work.peak=std::max(work.peak,++work.live);
        return i;
    }
    void release(U32 i) {pool[i].q[0].child=free;free=i;--work.live;}

    // Split at existing scale boundaries, visiting each affected child
    // once. A solid rectangle covering a flat child changes its average
    // in place. It never allocates that child's constant descendants.
    void paint(U32 id,U shift,U left,U top,U right,U bottom,U32 value) {
        for (U yi=(top>>shift)&1;yi<=(((bottom-1)>>shift)&1);++yi) {
            const U y0=((top>>(shift+1))*2+yi)<<shift;
            const U y1=std::min(g.h,y0+(U(1)<<shift));
            for (U xi=(left>>shift)&1;xi<=(((right-1)>>shift)&1);++xi) {
                auto which=yi*2+xi;
                auto c=pool[id].q[which];
                if (c.child==empty && c.paint==value) continue;
                pool[id].dirty|=U8(1<<which);
                const U x0=((left>>(shift+1))*2+xi)<<shift;
                const U x1=std::min(g.w,x0+(U(1)<<shift));
                if (c.child==empty && left<=x0 && top<=y0 && right>=x1 && bottom>=y1) {
                    pool[id].q[which].paint=value;
                    continue;
                }
                if (c.child==empty) {
                    c.child=allocate(c.paint);
                    pool[id].q[which].child=c.child;
                }
                paint(c.child,shift-1,std::max(left,x0),std::max(top,y0),
                      std::min(right,x1),std::min(bottom,y1),value);
            }
        }
    }
    Bands bands(U32 id,bool right,bool bottom) const {
        auto& q=pool[id].q;
        return lift(channels(q[0].average),channels(q[right].average),
                    channels(q[bottom*2].average),channels(q[bottom*2+right].average));
    }
    U32 commit(U32& id,U d,U y,U x,RowChanges& out) {
        auto& a=pool[id];
        const bool right=2*x+1<g.xs[d],bottom=2*y+1<g.ys[d];
        auto before=bands(id,right,bottom);
        for(U i=0;i<4;++i) if (a.dirty&(1u<<i)) {
            auto& c=a.q[i];
            if (c.child!=empty) c.paint=commit(c.child,d+1,y*2+i/2,x*2+i%2,out);
            c.average=c.paint;
        }
        ++work.lifted;
        a.dirty=0;
        auto now=bands(id,right,bottom);
        if(right) out.add(d,y,x+g.xs[d-1],difference(now.x,before.x));
        if(bottom) out.add(d,y+g.ys[d-1],x,difference(now.y,before.y));
        if(right&&bottom) out.add(d,y+g.ys[d-1],x+g.xs[d-1],difference(now.xy,before.xy));
        const U32 value=pixel(now.low);
        bool flat=true;
        for(U i=0;i<4;++i) if (i%2<=right && i/2<=bottom)
            flat&=a.q[i].child==empty && a.q[i].average==value;
        if(flat) {release(id);id=empty;}
        return value;
    }
public:
    Work work;
    explicit Pyramid(const Shape& shape,U32 background):base(background),g(shape) {}
    U32 at(U x,U y) const {
        U32 i=root;
        for (U s=g.depth();i!=empty && s;) {
            --s;
            const auto& c=pool[i].q[2*((y>>s)&1)+((x>>s)&1)];
            if (c.child==empty) return c.paint;
            i=c.child;
        }
        return base;
    }
    void set(U left,U top,U right,U bottom,U32 value) {
        if (left>=right || top>=bottom || right>g.w || bottom>g.h)
            throw invalid_argument("field update outside declared image");
        work.painted+=(right-left)*(bottom-top);
        if(root==empty) {
            if (base==value) return;
            if (!left && !top && right==g.w && bottom==g.h) {base=value;return;}
            root=allocate(base);
        }
        paint(root,g.depth()-1,left,top,right,bottom,value);
    }
    void set(U y,U lo,U hi,U32 value) {set(lo,y,hi,y+1,value);}
    void finish(RowChanges& out) {
        if (root!=empty && pool[root].dirty) base=commit(root,1,0,0,out);
        out.add(0,0,0,difference(channels(base),channels(last)));
        last=base;
    }
};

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
    void append(Word* w) {
        if (tail) tail->next=w; else head=w;
        tail=w;
        w->next=nullptr;
    }
    bool operator==(const Track& r) const {
        auto a=head,b=r.head;
        for (;a&&b;a=a->next,b=b->next)
            if (a->base!=b->base || a->mask!=b->mask || a->tick!=b->tick ||
                a->extra!=b->extra || std::memcmp(a->digits(),b->digits(),a->size()+a->extra)) return false;
        return !a&&!b;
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

// One pivot owns all 64 accumulators of one spatial block. Only the
// closure of the occupied pivots is visited. A tick feeds its strict
// ancestors once. The inverse feeds recovered changes in the same DAG.
struct Projection {
    using Wide=ClockPlan::Wide;
    struct Node {
        U marks,own_mask;
        U32 link;
        int32_t own[64];
        Wide sum[64];
    };
    U products=0;
    tile::Buffer<Node> nodes;
    tile::Buffer<U32> head;
    explicit Projection(tile::Table& table,const ClockPlan& p):nodes(table),head(table) {
        nodes.resize(p.n);
        for(auto& node:nodes) node.marks=0;
        head.resize(p.rows.size());
        std::fill(head.begin(),head.end(),0);
    }
    template<bool Inverse>
    void apply(const ClockPlan& p,std::span<const Word* const> x,Blocks::Job& job,tile::Arena& dst) {
        const auto base=x.front()->base;
        auto touch=[&](U32 t,U lanes)->Node& {
            auto& a=nodes[t];
            if (!a.marks) {
                auto& top=head[p.addresses[t].depth];
                a.link=top;top=t;
                a.own_mask=0;
                std::fill_n(a.own,64,0);
                std::fill_n(a.sum,64,Wide(0));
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
            w->each([&](U i,int32_t v){a.own[i]=v;});
        }
        Pack pack;
        for(U level=head.size();level-->0;) {
            for(U32 t=std::exchange(head[level],0);t;t=nodes[t].link) {
                auto& a=nodes[t];
                for(U bits=a.marks;bits;bits&=bits-1) {
                    const auto i=std::countr_zero(bits);
                    const I64 v=I64(a.own[i])+(Inverse?-1:1)*ClockPlan::nearest(a.sum[i]);
                    if (v<INT32_MIN || v>INT32_MAX) throw invalid_argument("temporal range");
                    if constexpr(Inverse) a.own[i]=int32_t(v);
                    if (v) pack.add(i,int32_t(v));
                }
                const U lanes=Inverse ? pack.mask : a.own_mask;
                if(pack.mask) output(pack.write(dst,base,t));
                a.marks=0;
                if (!lanes) continue;
                for(U32 ancestor=p.addresses[t].parent;ancestor;ancestor=p.addresses[ancestor].parent) {
                    const auto& addr=p.addresses[ancestor];
                    const auto weight=p.filters[addr.filter][t-addr.start-1-(addr.depth && t>ancestor)];
                    if (!weight) continue;
                    products+=std::popcount(lanes);
                    auto& r=touch(ancestor,lanes);
                    for(U bits=lanes;bits;bits&=bits-1) {
                        auto i=std::countr_zero(bits);
                        r.sum[i]+=Wide(weight)*a.own[i];
                    }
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
        const U n=std::min<U>(work,tile::concurrency());
        Planes out(g,in.table,n);
        {
            std::vector<Projection> maps;
            maps.reserve(n);
            for(U i=0;i<n;++i) maps.emplace_back(*in.table,time);
            tile::map(work,n,[&](U lane,U batch){
                const auto stop=std::min<U>(blocks.jobs.size(),(batch+1)*grain);
                for(U i=batch*grain;i<stop;++i) {
                    auto& job=blocks.jobs[i];
                    maps[lane].apply<Inverse>(time,blocks.view(job),job,out.stores[lane]);
                }
            });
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
                    for(auto w=lane.front().head;w;w=w->next) emit(base+w->base,*w);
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
