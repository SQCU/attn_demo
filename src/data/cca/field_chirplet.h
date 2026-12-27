// Inverse of a disclosed HC01 field. Source expansion and encoding
// live in the tile graph, independent of this display consumer.
#pragma once
#include "field_geometry.h"
#include "../tile_cohort.h"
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
        Values()=default;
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
    const tiles::Port *input,*target;
    Level* level;
    U32 depth;
    const program::Geometry* geometry;

    static U offset(const tiles::Pages& p,const void* v) {return tiles::byte_offset(p,v)/8;}
    static I64* values(const tiles::Pages& p,U i) {
        return reinterpret_cast<I64*>(p.data()+8*i);
    }
    void prepare(W& w,const program::Geometry& g,Blocks& source,tiles::Range jobs,
                 const tiles::Port* src,const tiles::Port* dst) {
        const auto& p=w.team->pages();
        input=src;target=dst;geometry=&g;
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
                auto& head=by_depth[g.analysis[t].depth];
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
                auto& v=get(word->tick);
                v.row.word=uintptr_t(word)-uintptr_t(src->pointer);
                v.row.occupied=word->mask;
                v.row.support|=word->mask;
            }
            for(U32 d=depth;d-->0;) {
                auto& L=level[d];
                for(auto* v=std::exchange(by_depth[d],nullptr);v;v=v->next) {
                    auto& row=v->row;
                    const auto t=v->tick;
                    by_tick[t]=nullptr;
                    const U occupied=std::popcount(row.support);
                    row.values=offset(p,arena.array<I64>(occupied));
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
    static void solve(const tiles::Pages& p,tiles::mesh_tile x,tiles::mesh_tile y) {
        auto& r=*tiles::row<Row>(p,x,0);
        auto* out=values(p,r.values);
        const auto* raw=reinterpret_cast<const Word*>(tiles::RowPool::source(p,y)+r.word);
        Word::Values incoming{};
        if(r.occupied) incoming=Word::Values(*raw);
        U live=0,carries=0;
        for(auto mask=r.support;mask;mask&=mask-1) {
            const auto bit=mask&-mask;
            __int128 sum=__int128(1)<<31;
            for(U at=r.first;at;) {
                auto& e=*reinterpret_cast<const Edge*>(p.data()+8*at);
                if(e.support&bit)
                    sum+=__int128(values(p,e.values)[std::popcount(e.support&(bit-1))])*e.weight;
                at=e.next;
            }
            const auto own=r.occupied&bit?incoming.take():0;
            const auto v=*out++=I64(own-(sum>>32));
            if(!v) continue;
            live|=bit;
            if(v<INT32_MIN || v>INT32_MAX) carries|=U(1)<<32;
            const auto z=zigzag_std_encode(v);
            if(z>=256) carries+=std::max(1u,(unsigned(std::bit_width(z-256))+6)/7);
        }
        r.occupied=live;r.word=carries;
    }
    static void digits(const tiles::Pages& p,tiles::mesh_tile x,tiles::mesh_tile y) {
        const auto& d=*tiles::row<Row>(p,x,0);
        auto* data=const_cast<tiles::Byte*>(tiles::RowPool::source(p,y))+d.target;
        auto* carry=data+std::popcount(d.occupied);
        const auto* v=values(p,d.values);
        for(auto m=d.occupied;m;m&=m-1) {
            const auto pos=std::popcount(d.support&((m&-m)-1));
            auto z=zigzag_nz_encode(v[pos]);
            *data++=U8(std::min<U>(255,z));
            if(z<255) continue;
            z-=255;
            while(z>=128) {*carry++=U8(z|128);z>>=7;}
            *carry++=U8(z);
        }
    }
    tiles::Size remaining=0;
    template<class Done> void commit(W& w,Done done) {
        // A dependent task may run on a different worker. All of the
        // descriptors are already here. Compact a level in its own
        // released row storage and publish its exact occupied prefix.
        remaining=geometry->height+1;
        auto release=[this,done](W& lane){
            lane.arrived(remaining,[this,done](W& q){arena.retire(q.output);done(q);});
        };
        for(U32 d=geometry->height+1;d-->0;) {
            auto& L=level[d];
            U n=0,sites=0,bytes=0;
            for(U i=0;i<L.row.size();++i) {
                const auto& b=L.target[i];
                auto r=L.row[i];
                if(!r.occupied) continue;
                if(r.word>UINT32_MAX) throw invalid_argument("temporal range");
                const U count=std::popcount(r.occupied);
                auto* word=::new(w.destination.get(sizeof(Word)+count+r.word,alignof(Word)))
                    Word{b.job->result,b.base,r.occupied,b.tick,U32(r.word)};
                b.job->result=word;
                r.target=tiles::byte_offset(*w.destination.backing(),word+1);
                L.row[n++]=r;
                sites+=count;bytes+=count+r.word;
            }
            if(!n) {release(w);continue;}
            auto view=tiles::borrow(w.team->pages(),L.row.data,n,sizeof(Row)/8,8,tiles::TILE_I64);
            tiles::RowPool::offer(w,tiles::Kernel::Redigit,digits,view,sites,
                      sizeof(Row)*n+8*sites+bytes,6*sites+3*bytes,release,target);
        }
    }
    template<class Done> void advance(W& w,Done done) {
        while(depth && !level[depth-1].sites) --depth;
        if(!depth) return commit(w,done);
        auto& L=level[--depth];
        auto n=L.row.size();
        auto rows=tiles::borrow(w.team->pages(),L.row.data,n,sizeof(Row)/8,8,tiles::TILE_I64);
        const auto bytes=sizeof(Row)*n+16*L.sites+sizeof(Edge)*L.links+8*L.terms;
        tiles::RowPool::offer(w,tiles::Kernel::Recover,solve,rows,L.sites,bytes,2*L.terms+8*L.sites,
                              [this,done](W& q){advance(q,done);},input);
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
        auto& w=team.begin(&out.storage.pages());
        auto* src=w.output.make<tiles::Port>(tiles::page_port(coded.storage.pages()));
        auto* dst=w.output.make<tiles::Port>(tiles::page_port(out.storage.pages(),tiles::target_slab));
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
            op->prepare(q,geometry,source,panels[i],src,dst);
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

// A display cursor keeps only the live words. Each newly touched
// group of 4096 ranks gets a directory. An occupied word has two
// compact value views, so no thread can replace a still-needed input.
// The requested BGRA surface is the only raster in this computation.
class Renderer {
    using Cell=tiles::DisplayCell;
    using Layer=tiles::DisplayLayer;
    using Delta=tiles::DisplayDelta;
    using Quad=std::array<U32,4>;
    using W=tiles::Worker;
    using Slab=tiles::Pages;
    using Size=tiles::Size;
    using View=tiles::mesh_tile;
    struct State {
        tiles::Team team;
        Layer* layers;
        Size* cursor;
        Delta* space=nullptr;
        Size extent=0;
        Delta* updates(W& w,Size n) {
            if(n>extent) space=w.output.array<Delta>(extent=std::bit_ceil(n));
            return space;
        }
        State(Slab& src,U width,U height,U depth) {
            Shape g(height,width,1);
            auto& a=team.begin(&src).output;
            cursor=program::zeros<Size>(a,4*(depth+1));
            layers=a.array<Layer>(depth+1);
            for(U d=0;d<=depth;++d) {
                auto& l=layers[d];
                l.width=g.xs[d];l.height=g.ys[d];
                const auto n=l.width*l.height-(d?g.xs[d-1]*g.ys[d-1]:0);
                for(auto& x:l.channel) x=tiles::byte_offset(team.pages(),
                        program::zeros<U>(a,tiles::ceil_div(n,4096)));
            }
        }
        Delta write(const Slab& src,U group,const Word* change) {
            auto& mem=team.pages();
            auto& a=team.resume().output;
            const auto pos=change->base;
            auto* pages=reinterpret_cast<U*>(mem.data()+layers[group>>2].channel[group&3]);
            auto& page=pages[pos>>12];
            if(!page) page=tiles::byte_offset(mem,program::zeros<Cell>(a,64));
            auto& cell=reinterpret_cast<Cell*>(mem.data()+page)[(pos>>6)&63];
            const U n=std::popcount(cell.mask|change->mask);
            const U prior=cell.values;
            if(n>cell.room) {
                cell.room=std::bit_ceil(n);
                cell.values=tiles::byte_offset(mem,a.array<U32>(2*cell.room));
                cell.spare=cell.values+4*cell.room;
            } else std::swap(cell.values,cell.spare);
            return {tiles::byte_offset(src,change),tiles::byte_offset(mem,&cell),prior};
        }
    };
    std::unique_ptr<State> view;
    U width,height,depth;
    static void accumulate(const Slab& s,View x,View bound) {
        const auto& delta=*tiles::row<Delta>(s,x,0);
        const auto& w=*reinterpret_cast<const Word*>(tiles::RowPool::source(s,bound)+delta.source);
        auto& c=*reinterpret_cast<Cell*>(s.data()+delta.cell);
        auto* prior=reinterpret_cast<const U32*>(s.data()+delta.prior);
        auto* target=reinterpret_cast<U32*>(s.data()+c.values);
        Word::Values incoming(w);
        U mask=0;
        for(U m=w.mask|c.mask;m;m&=m-1) {
            auto bit=m&-m;
            U32 value=(c.mask&bit)?*prior++:0;
            if(w.mask&bit) value+=U32(incoming.take());
            if(value) {mask|=bit;*target++=value;}
        }
        c.mask=mask;
    }
    static Quad read(const Slab& s,const Layer& l,U site) {
        Quad v{};
        const auto bit=U(1)<<(site&63);
        for(unsigned c=0;c<4;++c) {
            auto page=reinterpret_cast<const U*>(s.data()+l.channel[c])[site>>12];
            if(!page) continue;
            auto& cell=reinterpret_cast<const Cell*>(s.data()+page)[(site>>6)&63];
            if(cell.mask&bit) v[c]=reinterpret_cast<const U32*>(s.data()+cell.values)[
                std::popcount(cell.mask&(bit-1))];
        }
        return tiles::opponent(v);
    }
    static U32 clip(U32 v) {return std::clamp(int32_t(v),0,255);}
    // A coefficient is the difference between the first and second
    // child. The parent's mean therefore contributes with unit weight
    // at every depth. Only the side correction depends on the branch.
    void render(const Slab& s,Size j,U8* out) const {
        auto* layers=view->layers;
        const U end=std::min<U>(32*(j+1),width*((height+1)>>1));
        auto root=read(s,layers[0],0);
        for(unsigned c=0;c<4;++c) root[c]+=U8(neutral>>(8*c));
        for(U i=j*32;i<end;++i) {
            const U x=i%width,y=2*(i/width);
            auto a=root;
            Quad vertical{};
            for(U d=1;d<=depth;++d) {
                auto& l=layers[d];
                auto& p=layers[d-1];
                auto u=x>>(depth-d),v=y>>(depth-d),k=u>>1,t=v>>1;
                auto pitch=l.width-p.width,bottom=p.height*pitch+t*l.width;
                bool east=k<pitch,south=2*t+1<l.height;
                auto h=east?read(s,l,t*pitch+k):Quad{};
                auto low=south?read(s,l,bottom+k):Quad{};
                auto cross=east && south?read(s,l,bottom+p.width+k):Quad{};
                for(unsigned c=0;c<4;++c) {
                    a[c]+=tiles::haar_side(h[c],U32(u&1));
                    auto b=low[c]+tiles::haar_side(cross[c],U32(u&1));
                    if(d==depth) vertical[c]=b;
                    else a[c]+=tiles::haar_side(b,U32(v&1));
                }
            }
            U32 top=0,bottom=0;
            for(unsigned c=0;c<4;++c) {
                auto b=a[c]-tiles::half_floor(vertical[c]);
                top|=clip(b+vertical[c])<<(8*c);
                bottom|=clip(b)<<(8*c);
            }
            store_le32(out+4*(y*width+x),top);
            if(y+1<height) store_le32(out+4*((y+1)*width+x),bottom);
        }
    }
    void surface(W& w,std::span<U8> out) const {
        const Size n=width*((height+1)>>1);
        tiles::Vectors v{};
        v.threads=tiles::align(n,32);
        const auto& s=w.team->pages();
        v.args.shape[0]=width;v.args.shape[1]=height;
        v.args.shape[2]=depth;v.args.shape[3]=tiles::byte_offset(s,view->layers);
        v.input(w,0,s.data(),sizeof(Layer));
        v.output(w,1,out.data(),out.size());
        v.map(w,{tiles::Kernel::Display,n,n*(8+48*depth),n*(8+64*depth)},
              {tiles::ceil_div(n,32),0,0,32,256},[this,out](W& q,Size j) {
                render(q.team->pages(),j,out.data());
              },[](W&){});
    }
public:
    explicit Renderer(const Shape& shape):width(shape.w),height(shape.h),depth(shape.depth()) {}
    void display(const Planes& p,U32 tick,std::span<U8> out) {
        if(!view) view=std::make_unique<State>(p.storage.pages(),width,height,depth);
        auto& team=view->team;
        auto& w=team.resume();
        // The source cursor enumerates only packets issued at this
        // tick. One result cell has at most one producer at the tick.
        Size n=0,live=0;
        auto current=[&](U g)->const Track* {
            const auto& list=p.rows[g];
            const auto j=view->cursor[g];
            return j<list.size() && p.tick(list[j])==tick?&list[j]:nullptr;
        };
        for(U g=0;g<p.rows.size();++g) if(auto* t=current(g)) {n+=t->words;live+=t->digits;}
        if(!n && tick) return;
        auto& src=p.storage.pages();
        auto* rows=view->updates(w,n);
        Size j=0;
        for(U g=0;g<p.rows.size();++g) if(auto* t=current(g)) {
            for(auto* b=t->head;b;b=b->next) rows[j++]=view->write(src,g,b);
            ++view->cursor[g];
        }
        tiles::Team::Scratch scratch(team);
        if(!n) surface(w,out);
        else {
            auto& s=team.pages();
            auto* remote=w.output.make<tiles::Port>(tiles::page_port(src));
            auto grid=tiles::borrow(s,rows,n,sizeof(Delta)/8,8,tiles::TILE_I64);
            tiles::RowPool::offer(w,tiles::Kernel::Accumulate,accumulate,grid,live,
                n*(sizeof(Delta)+sizeof(Word)+sizeof(Cell))+live*9,live*12,[this,out](W& q){surface(q,out);},remote);
        }
        team.finish();
    }
};
} // namespace cca::field
