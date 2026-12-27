// Inverse of a disclosed HC01 field. Source expansion and encoding
// live in the tile graph, independent of this display consumer.
#pragma once
#include "field_geometry.h"
#include <tuple>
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
inline auto expand(Color s,Color d) {
    Color a,b;
    for(int c=0;c<4;++c) {
        b[c]=s[c]-(d[c]>>1);
        a[c]=b[c]+d[c];
    }
    return std::pair(a,b);
}
inline Color correlate(Color c) {return {c[1]+c[0],c[0],c[2]+c[0],c[3]};}
constexpr U32 neutral=0xff808080;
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
    Word* write(tiles::Arena& arena,U base,U32 t) {
        auto w=::new(arena.get(sizeof(Word)+n+e,alignof(Word))) Word;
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
    tiles::Storage storage;
    std::span<tiles::List<Track>> rows;
    struct Pending:Pack {U base;U32 tick;};
    Pending* tails;
    U count=0,words=0,bytes=0;
    explicit Planes(const Shape& g) {
        auto& a=storage.arena();
        tiles::Size size=4*(g.depth()+1);
        rows={program::zeros<tiles::List<Track>>(a,size),size};
        for(auto& row:rows) row.arena=&a;
        tails=program::zeros<Pending>(a,size);
    }
    static U32 tick(const Track& t) {return t.head->tick;}
    void record(Track& row,Word* w) {
        row.append(w);
        count+=w->size();++words;
        bytes+=sizeof(Word)+w->size()+w->extra;
    }
    void flush(U group) {
        auto& v=tails[group];
        if(!v.mask) return;
        auto& r=rows[group];
        if(r.empty() || tick(r.back())!=v.tick) r.push_back({});
        record(r.back(),v.write(storage.arena(),v.base,v.tick));
    }
    // Preserve the packed rank tile and both sets of digits. Only the
    // channel coordinate and a possible boundary word need a change.
    void put(U group,U32 time,U rank,U bits,std::span<const U8> data,std::span<const U8>& carry) {
        auto& w=tails[group];
        while(bits) {
            const U base=rank&~U(63),shift=rank&63;
            if(w.tick!=time || base!=w.base) {flush(group);w.tick=time;w.base=base;}
            const auto live=bits<<shift;
            const auto n=U(std::popcount(live));
            w.mask|=live;
            tiles::copy_bytes(w.data+w.n,data.data(),n);
            if(std::memchr(data.data(),255,n)) {
                auto before=carry;
                for(auto d:data.first(n)) if(d==255) read_int(carry);
                const auto bytes=before.size()-carry.size();
                if(w.e+bytes>sizeof(w.carry)) throw invalid_argument("field carry range");
                tiles::copy_bytes(w.carry+w.e,before.data(),bytes);
                w.e+=bytes;
            }
            w.n+=n;
            data=data.subspan(n);
            bits=shift?bits>>(64-shift):0;
            rank=base+64;
        }
    }
    void finish() {
        for(U i=0;i<rows.size();++i) flush(i);
    }
    std::pair<U,U> tracks() const {
        U n=0,extent=0;
        for(auto& r:rows) if(!r.empty()) {
            U largest=0;
            for(auto& t:r) largest=std::max<U>(largest,tick(t));
            n+=r.size();extent+=1+largest;
        }
        return {n,extent};
    }
    U octets() const {return bytes;}
    bool operator==(const Planes& b) const {
        if(count!=b.count || rows.size()!=b.rows.size()) return false;
        for(U i=0;i<rows.size();++i) if(!std::ranges::equal(rows[i],b.rows[i])) return false;
        return true;
    }
};

// Group an admitted view by the 64-rank intervals that actually occur.
// The radix index has exactly one path per observed block. Each leaf
// assigns its chronological entries consecutive positions without a sort.
struct Blocks {
    struct Job {U group,begin,count;Word* result;};
    struct Branch {U live;void* next[64];};
    struct Leaf {U count,offset;};
    tiles::Storage store;
    tiles::List<Job> jobs;
    const Word** items;
    static Leaf& locate(Branch& root,tiles::Arena& a,U rank,int high) {
        auto* current=&root;
        for(int k=high;k>0;k-=6) {
            auto slot=(rank>>k)&63;
            auto*& next=current->next[slot];
            if(!next) {
                next=a.make<Branch>();
                current->live|=U(1)<<slot;
            }
            current=static_cast<Branch*>(next);
        }
        auto*& leaf=current->next[rank&63];
        if(!leaf) {
            leaf=a.make<Leaf>();
            current->live|=U(1)<<(rank&63);
        }
        return *static_cast<Leaf*>(leaf);
    }
    void order(Branch& b,U group,U& pos,int high) {
        for(U m=b.live;m;m&=m-1) {
            auto v=b.next[std::countr_zero(m)];
            if(high) order(*static_cast<Branch*>(v),group,pos,high-6);
            else {
                auto& p=*static_cast<Leaf*>(v);
                jobs.push_back({group,pos,p.count,nullptr});
                p.offset=pos;pos+=p.count;
            }
        }
    }
    explicit Blocks(const Planes& in):jobs{&store.arena(),nullptr,0,0} {
        auto& a=store.arena();
        items=a.array<const Word*>(in.words);
        U pos=0;
        tiles::Arena scratch;
        scratch.bind(store.pages());
        for(U group=0;group<in.rows.size();++group) {
            const auto& row=in.rows[group];
            if(row.empty()) continue;
            U largest=0;
            for(auto& t:row) largest=std::max(largest,t.tail->base>>6);
            int high=6*((std::max<U>(1,std::bit_width(largest))-1)/6);
            scratch.rewind();
            Branch root{};
            auto visit=[&](auto f) {
                for(auto& r:row) for(auto* p=r.head;p;p=p->next)
                    f(locate(root,scratch,p->base>>6,high),p);
            };
            visit([](Leaf& leaf,Word*){++leaf.count;});
            order(root,group,pos,high);
            visit([&](Leaf& leaf,Word* p){items[leaf.offset++]=p;});
        }
    }
    std::span<const Word* const> view(const Job& j) const {return {items+j.begin,j.count};}
};

// The structural pass takes the union of candidate supports along the
// inverse incidence. This includes cancellation sites. Allocate just
// one ranked cell per candidate, never a tick by width accumulator.
// Each independent panel advances on its own depth frontier.
struct Recovery {
    using Row=tiles::UndoRow;
    using Edge=tiles::UndoTerm;
    using W=tiles::Worker;
    struct Node {
        Node* next;
        const Word* input;
        Row row;
        U32 tick;
    };
    struct Binding {Blocks::Job* job;U base;U32 tick;};
    struct Level {
        tiles::List<Row> row;
        tiles::List<Binding> target;
        U sites,terms,links;
    };
    tiles::Arena arena;
    tiles::Arena* dest;
    Level* level;
    U32 depth;
    const program::Geometry* geometry;

    static U offset(const tiles::Pages& p,const void* v) {return tiles::byte_offset(p,v)/8;}
    static I64* values(const tiles::Pages& p,U i) {
        return reinterpret_cast<I64*>(p.data()+8*i);
    }
    void prepare(W& w,const program::Geometry& g,Blocks& source,tiles::Range jobs,tiles::Arena* dst) {
        const auto& p=w.team->pages();
        dest=dst;geometry=&g;
        arena.enter(w.output);
        depth=g.height+1;
        level=program::zeros<Level>(arena,depth);
        for(U32 i=0;i<depth;++i) level[i].row.arena=level[i].target.arena=&arena;
        const auto local=w.temporary.mark();
        auto** by_tick=program::zeros<Node*>(w.temporary,g.n);
        auto** by_depth=program::zeros<Node*>(w.temporary,depth);
        auto get=[&](U32 t)->Node& {
            auto*& v=by_tick[t];
            if(!v) {
                auto& head=by_depth[g.pivot[g.position[t]].depth];
                v=w.temporary.make<Node>();v->tick=t;
                v->next=head;head=v;
            }
            return *v;
        };
        for(U i=jobs.lo;i<jobs.hi;++i) {
            auto saved=w.temporary.mark();
            auto& job=source.jobs[i];
            auto items=source.view(job);
            const auto base=items.front()->base;
            for(auto* word:items) {
                if(!word->tick) {
                    const auto n=sizeof(Word)+word->size()+word->extra;
                    auto* x=static_cast<Word*>(dst[w.id].get(n,alignof(Word)));
                    std::memcpy(x,word,n);
                    x->next=job.result;job.result=x;
                    continue;
                }
                auto& v=get(word->tick);
                v.input=word;
                v.row.observed=word->mask;
                v.row.support|=word->mask;
            }
            for(U32 d=depth;d-->0;) {
                auto& L=level[d];
                for(auto* v=std::exchange(by_depth[d],nullptr);v;v=v->next) {
                    auto& row=v->row;
                    const auto t=v->tick;
                    by_tick[t]=nullptr;
                    const U occupied=std::popcount(row.support);
                    auto* x=arena.array<I64>(occupied);
                    row.values=offset(p,x);
                    if(v->input) v->input->each([&](unsigned j,int32_t value) {
                        x[tiles::Register::rank(row.support,j)]=value;
                    });
                    L.sites+=occupied;
                    L.row.push_back(row);
                    L.target.push_back({&job,base,t});
                    for(auto link:g.incoming[t]) {
                        const auto& pivot=g.pivot[link.target];
                        auto& q=get(pivot.tick).row;
                        q.support|=row.support;
                        auto* e=arena.make<Edge>(row.support,row.values,link.weight,q.first);
                        q.first=offset(p,e);
                        level[pivot.depth].terms+=occupied;
                        ++level[pivot.depth].links;
                    }
                }
            }
            w.temporary.restore(saved);
        }
        w.temporary.restore(local);
    }
    static void solve(const tiles::Pages& p,tiles::mesh_tile x,tiles::mesh_tile) {
        const auto& r=*tiles::row<Row>(p,x,0);
        auto* out=values(p,r.values);
        for(auto mask=r.support;mask;mask&=mask-1) {
            const auto bit=mask&-mask;
            __int128 sum=__int128(1)<<31;
            for(U at=r.first;at;) {
                auto& e=*reinterpret_cast<const Edge*>(p.data()+8*at);
                if(e.support&bit)
                    sum+=__int128(values(p,e.values)[std::popcount(e.support&(bit-1))])*e.weight;
                at=e.next;
            }
            auto& v=*out++;
            v=I64((r.observed&bit?v:0)-(sum>>32));
        }
    }
    void commit(W& w) {
        Pack out;
        for(U32 d=geometry->height+1;d-->0;) {
            auto& L=level[d];
            for(U i=0;i<L.row.size();++i) {
                const auto& b=L.target[i];
                const auto& r=L.row[i];
                const auto* src=values(w.team->pages(),r.values);
                for(auto mask=r.support;mask;mask&=mask-1) {
                    auto x=*src++;
                    if(x<INT32_MIN || x>INT32_MAX) throw invalid_argument("temporal range");
                    if(x) out.add(std::countr_zero(mask),int32_t(x));
                }
                if(out.mask) {
                    auto* word=out.write(dest[w.id],b.base,b.tick);
                    word->next=b.job->result;b.job->result=word;
                }
            }
        }
        arena.retire(w.output);
    }
    template<class Done> void advance(W& w,Done done) {
        while(depth && !level[depth-1].sites) --depth;
        if(!depth) {commit(w);done(w);return;}
        auto& L=level[--depth];
        auto n=L.row.size();
        auto rows=tiles::borrow(w.team->pages(),L.row.data,n,4,8,tiles::TILE_I64);
        const auto bytes=sizeof(Row)*n+16*L.sites+sizeof(Edge)*L.links+8*L.terms;
        const auto op=tiles::Kernel::Recover;
        tiles::devices().rows(w,rows,{},{op,L.sites,bytes,2*L.terms+L.sites},
            {op,nullptr,0,L.sites},solve,[this,done](W& q,const tiles::Operation&){advance(q,done);});
    }
};

struct Layout {
    Shape g;
    tiles::Storage owner;
    program::Geometry geometry{};
    explicit Layout(const Shape& shape):g(shape) {
        if(g.w>UINT32_MAX || g.h>UINT32_MAX) throw invalid_argument("HC01 spatial axis");
        geometry.build(owner.arena(),U32(g.w),U32(g.h),U32(g.n));
    }
    Planes recover(const Planes& coded) const {
        Blocks source(coded);
        Planes out(g);
        auto& team=tiles::Team::local();
        auto& w=team.begin();
        auto* buffers=w.output.array<tiles::Arena>(team.size());
        for(U i=0;i<team.size();++i) buffers[i].bind(out.storage.pages());
        const auto jobs=source.jobs.size();
        // Size panels by occupied words, respecting the address boundary
        // of each job. Long time series remain intact, including the tail.
        const auto grain=std::max<U>(1,tiles::hardware().share/
                          (sizeof(tiles::UndoRow)+sizeof(I64)*64+sizeof(tiles::UndoTerm)));
        tiles::List<tiles::Range> panels{&w.output,nullptr,0,0};
        for(U i=0;i<jobs;) {
            const auto first=i,limit=source.jobs[i].begin+grain;
            do {++i;} while(i<jobs && source.jobs[i].begin<limit);
            panels.push_back({first,i});
        }
        tiles::stream(w,panels.size(),[&](tiles::Worker& q,U i,auto done) {
            auto* op=q.output.make<Recovery>();
            op->prepare(q,geometry,source,panels[i],buffers);
            op->advance(q,done);
        });
        team.finish();
        auto* tick=program::zeros<Track>(out.storage.arena(),g.n);
        for(U i=0;i<jobs;) {
            auto group=source.jobs[i].group;
            U count=0;
            do {
                for(auto* h=source.jobs[i].result;h;) {
                    auto* next=h->next;
                    auto& dest=tick[h->tick];
                    count+=!dest.head;
                    out.record(dest,h);
                    h=next;
                }
            } while(++i<jobs && source.jobs[i].group==group);
            auto& tracks=out.rows[group];
            tracks.reserve(count);
            for(U t=0;t<g.n;++t) if(tick[t].head) {
                tracks.push_back(tick[t]);tick[t]={};
            }
        }
        return out;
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
