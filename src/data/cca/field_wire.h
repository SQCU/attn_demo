// The shared source profile for appearance and motion, sparse HC01 readback,
// and release cut counts.
#pragma once
#include "field_program.h"
#include <tuple>

namespace cca::field {
// Inverse of a disclosed HC01 field. Source expansion and encoding
// live in the tile graph, independent of this display consumer.

using U=U64;
using Index=std::vector<U>;
using std::invalid_argument;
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
};

constexpr U32 neutral=0xff808080;
inline U read_int(std::span<const U8>& b) {
    U v=0;
    const int st=read_varint(b,v);
    if (st<0) throw invalid_argument("invalid source coordinate");
    if (st==0) throw invalid_argument("incomplete source coordinate");
    return v;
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

namespace cca::field::program {
// Invert a disclosed field over its actual support, never its extent.
// Each accepted layer contributes one disjoint graph to the same team.

struct ReadLayer {
    using W=tiles::Worker;
    using Entry=tiles::WireWord;
    using Leaf=tiles::WireLeaf;
    using SpanRow=tiles::WireSection;
    const Geometry* geom;
    const Span* support;
    U32 id;
    Size height,words,internal,n,items,tracks,blocks;
    Bytes wire,carry;
    SpanRow* sections;
    Slot64* parents;
    Slot64* marks;
    Size *stops,*positions,*escapes,*starts;
    Leaf* leaves;
    Entry* entries;
    WireTrack* heads;
    U8* output;
    tiles::Arena target;
    Size pending=3,needed,available;
    Size size() const {return support->data_hi-support->data_lo;}
    const U8* digits() const {return wire.data()+support->wire_hi;}
    void begin(W& w) {
        const auto& s=*support;
        const auto& d=geom->domain[id];
        sections=w.output.array<SpanRow>(d.slots);
        for(auto* r=d.head;r;r=r->next)
            sections[r->slot]={r->base,geom->axis[r->d].width,4*r->d,id&1?r->first:UINT32_MAX};
        blocks=ceil_div(carry.size(),64);
        stops=w.output.array<Size>(blocks+1);
        marks=w.output.array<Slot64>(blocks);
        if(blocks) {
            Vectors v{};
            v.args.shape[0]=carry.size();
            v.threads=32*blocks;
            v.input(w,0,carry.data(),carry.size());
            v.set(w,1,marks,blocks,TILE_I64,false);
            v.set(w,2,stops,blocks,TILE_I64,false);
            v.map(w,{Kernel::WireStops,carry.size(),carry.size()+16*blocks,2*carry.size()},
                  {blocks,0,0,1,80},[this](W&,Size j) {
                auto bytes=carry.subspan(j*64,std::min<Size>(64,carry.size()-j*64));
                Slot64 bits=0;
                for(Size i=0;i<bytes.size();++i) bits|=Slot64(bytes[i]<128)<<i;
                marks[j]=bits;stops[j]=std::popcount(bits);
            },[this](W& q){
                ranks(q,blocks,stops,[this](W& r,Size k){available=k;join(r);});
            });
        } else {available=0;join(w);}
        const auto width=s.wire_hi-s.wire_lo;
        words=height>1?width/8:1;
        parents=w.output.array<Slot64>(words);
        const auto src=wire.subspan(s.wire_lo,width);
        if(words==1) {
            Slot64 mask=width?0:1;
            for(Size j=0;j<width;++j) mask|=Slot64(src[j])<<(8*j);
            parents[0]=mask;
            if(Size(std::popcount(mask))!=size()) throw invalid_argument("inconsistent field support");
            internal=0;
            auto* block=w.output.make<Size>();
            auto* local=w.output.make<Slot16>();
            unpack(w,block,local);
            return;
        }
        ByteTrees tree{src,{},{},nullptr};
        tree.words=words;
        tree.index(w,UINT64_MAX,false,true,[this](W& q,ByteTrees t,Size count) {
            if(count!=words-1+size()) throw invalid_argument("inconsistent field support");
            Size l=0,h=words;
            while(l<h) {
                auto m=(l+h)/2;
                if(t.rank(m)<words-1) l=m+1;else h=m;
            }
            internal=l;
            t.words=internal;
            t.expand(q,nullptr,parents+1,words-1,0,[this,t](W& r){unpack(r,t.block,t.local);});
        });
    }
    // Every internal edge has the child's absolute mask ordinal. The
    // path back to zero takes at most the declared number of levels.
    U base(Size j) const {
        U rank=0;
        for(unsigned shift=6;j;shift+=6) {
            const auto parent=parents[j];
            rank|=(parent&63)<<shift;
            j=parent>>6;
        }
        return rank;
    }
    U mask(Size j) const {
        return words==1?parents[0]:load_le64(digits()-8*(words-j));
    }
    const SpanRow& region(U site) const {
        return *(std::upper_bound(sections,sections+geom->domain[id].slots,site,
            [](U x,const SpanRow& s){return x<s.begin;})-1);
    }
    static bool first(U b,U m,U bit,U prior,U previous,U origin) {
        if(m&(bit-1)&~Register::below(unsigned(std::max(origin,b)-b))) return false;
        return prior+64<=origin || !(previous&~Register::below(unsigned(std::max(origin,prior)-prior)));
    }
    void unpack(W& w,const Size* block,const Slot16* local) {
        n=words-internal;
        leaves=w.output.array<Leaf>(n);
        positions=w.output.array<Size>(n+1);
        Vectors v{};
        v.args.shape[0]=internal;v.args.shape[1]=words;v.args.shape[2]=support->wire_hi;
        v.args.shape[3]=geom->domain[id].slots;
        v.threads=32*n;
        v.input(w,0,wire.data(),wire.size());
        v.set(w,1,local,words,TILE_I16,true);
        v.set(w,2,block,ceil_div(words,32),TILE_I64,true);
        v.set(w,3,parents,words,TILE_I64,true);
        v.set(w,4,sections,geom->domain[id].slots,TILE_I64,true);
        v.set(w,5,leaves,n,TILE_I64,false);
        v.set(w,6,positions,n,TILE_I64,false);
        v.map(w,{Kernel::WireLeaves,size(),n*(sizeof(Leaf)+26)+size(),size()*10},
              {n,0,0,1,sizeof(Leaf)+90},[this,block,local](W&,Size i) {
            const auto j=i+internal;
            U x=base(j),m=mask(j),rank=block[j>>5]+local[j]+1-words;
            U prev=i?mask(j-1):0,prior=i?base(j-1):0;
            U starts=0,extra=0;
            Register{{m}}.each([&](unsigned,unsigned k,unsigned ordinal) {
                const auto& s=region(x+k);
                U origin=x+k-(((x+k-s.begin)%s.width)&63),bit=U(1)<<k;
                if(first(x,m,bit,prior,prev,origin)) starts|=bit;
                if(digits()[rank+ordinal]==255) extra|=bit;
            });
            leaves[i]={x,m,rank,starts,extra};positions[i]=std::popcount(starts);
        },[this](W& q) {
            ranks(q,n,positions,[this](W& r,Size k){items=k;place(r);});
        });
    }
    void place(W& w) {
        entries=w.output.array<Entry>(items);
        escapes=w.output.array<Size>(items+1);
        starts=w.output.array<Size>(items+1);
        Vectors v{};
        v.args.shape[0]=n;v.args.shape[1]=geom->domain[id].slots;
        v.threads=n*32;
        v.set(w,0,leaves,n,TILE_I64,true);
        v.set(w,1,positions,n,TILE_I64,true);
        v.set(w,2,sections,geom->domain[id].slots,TILE_I64,true);
        if(id&1) v.set(w,3,geom->pivot,geom->n-1,TILE_I32,true);
        v.set(w,4,entries,items,TILE_I64,false);
        v.set(w,5,escapes,items,TILE_I64,false);
        v.set(w,6,starts,items,TILE_I64,false);
        v.map(w,{Kernel::WireWords,items,(sizeof(Leaf)+8)*n+(sizeof(Entry)+16)*items,items*24},
              {n,0,0,1,sizeof(Leaf)+sizeof(Entry)+24},[this](W&,Size i) {
            const auto& p=leaves[i];
            const auto x=p.base;
            const Leaf prior=i?leaves[i-1]:Leaf{};
            const Leaf next=i+1<n && leaves[i+1].base==x+64?leaves[i+1]:Leaf{};
            Register{{p.heads}}.each([&](unsigned,unsigned k,unsigned ordinal) {
                const auto j=positions[i]+ordinal;
                auto site=x+k;
                const auto& s=region(site);
                auto u=site-s.begin,lane=u/s.width,off=u%s.width;
                auto b=off&~U(63),origin=site-off,start=origin+b;
                auto right=std::max(start,x)-x,left=std::max(start,x)-start;
                const U valid=Register::below(unsigned(std::min<U>(64,s.width-b)));
                auto align=[&](U a,U h) {
                    return (((a>>right)|(right?h<<(64-right):0))<<left)&valid;
                };
                const U bits=align(p.mask,next.mask);
                const U time=s.first==UINT32_MAX?0:geom->pivot[s.first+lane/4].tick;
                entries[j]={((s.group+(lane&3))<<32)|time,b,bits,p.rank+Register::rank(p.mask,k)};
                escapes[j]=std::popcount(align(p.escapes,next.escapes));
                starts[j]=first(x,p.mask,U(1)<<k,prior.base,prior.mask,origin);
            });
        },[this](W& q) {
            ranks(q,items,escapes,[this](W& r,Size k){needed=k;join(r);});
            ranks(q,items,starts,[this](W& r,Size k){tracks=k;join(r);});
        });
    }
    Size locate(Size ordinal) const {
        if(!ordinal) return 0;
        auto j=Size(std::lower_bound(stops,stops+blocks+1,ordinal)-stops-1);
        auto bits=marks[j];
        Size n=ordinal-stops[j]-1,offset=0;
        for(unsigned k=32;k;k>>=1) {
            const Size q=std::popcount(bits&Register::below(k));
            if(n>=q) {bits>>=k;n-=q;offset+=k;}
        }
        return j*64+offset+1;
    }
    void join(W& w) {
        w.arrived(pending,[this](W& q){publish(q);});
    }
    void publish(W& w) {
        if(needed!=available || (blocks && carry.back()>=128))
            throw invalid_argument("inconsistent field carry");
        heads=w.output.array<WireTrack>(tracks);
        const auto bytes=(word_header_bytes+7)*items+size()+carry.size();
        output=static_cast<U8*>(target.get(bytes,alignof(Word)));
        auto& s=w.team->pages();
        auto at=[&](const void* p){return p?byte_offset(s,p)>>3:0;};
        auto* shape=w.output.make<WireTarget>(at(entries),at(escapes),at(marks),
                                              at(stops),at(starts),at(heads));
        Vectors v{};
        v.args.shape[0]=at(shape);v.args.shape[1]=items;
        v.args.shape[2]=uintptr_t(output);v.args.shape[3]=blocks;
        v.set(w,0,s.data(),1,TILE_U8,false);
        v.input(w,1,digits(),size());
        v.input(w,2,carry.data(),carry.size());
        v.output(w,3,output,bytes);
        v.threads=items*32;
        v.map(w,{Kernel::WireEmit,size(),(sizeof(Entry)+16)*items+2*bytes,4*items+size()},
              {items,0,0,1,sizeof(Entry)+sizeof(Word)+64},[this](W&,Size j) {
            const auto& e=entries[j];
            const auto first=locate(escapes[j]),end=locate(escapes[j+1]);
            const Size n=std::popcount(e.mask),begin=e.rank;
            const auto pos=wire_address(j,begin,first);
            bool last=j+1==items || e.key!=entries[j+1].key;
            auto* next=last?nullptr:reinterpret_cast<Word*>(output+wire_address(j+1,begin+n,end));
            ::new(output+pos) Word{next,e.base,e.mask,U32(e.key),U32(end-first)};
            auto* body=output+pos+sizeof(Word);
            copy_bytes(body,digits()+begin,n);
            if(first!=end) copy_bytes(body+n,carry.data()+first,end-first);
            auto& track=heads[starts[j+1]-1];
            if(starts[j]!=starts[j+1]) {track.first=pos;track.index=j;track.carry=first;}
            if(last) track.last=pos;
        },[](W&){});
    }
    void append(cca::field::Planes& dst) const {
        auto word=[&](Size off){return reinterpret_cast<Word*>(output+off);};
        for(Size i=0;i<tracks;++i) {
            const auto& x=heads[i];
            const auto& entry=entries[x.index];
            const auto next=i+1<tracks?heads[i+1].index:items;
            const auto count=(next<items?entries[next].rank:size())-entry.rank;
            const auto bytes=(next<items?heads[i+1].carry:carry.size())-x.carry;
            dst.rows[entry.key>>32].push_back({word(x.first),word(x.last),next-x.index,count,bytes});
        }
        dst.words+=items;dst.count+=size();dst.bytes+=items*sizeof(Word)+size()+carry.size();
    }
};
} // namespace cca::field::program

namespace cca::field {
// The shared source profile for appearance and motion. The caller supplies
// an event clock and sparse changes, independently of their transport.

using Buffer=std::vector<U8>;
using Bytes=std::span<const U8>;
struct Clock {
    U width=0,height=0;
    std::vector<U> delay;
    I64 loops=-1;
    U unit_num=1,unit_den=100;
    bool operator==(const Clock&) const=default;
    Shape shape() const {return Shape(height,width,delay.size());}
};
struct StageCut { U stage,bytes; };
struct Count {
    U image=0,motion=0,layers=0,carry_bytes=0;
    std::pair<U,U> tracks{};
    std::vector<StageCut> cuts;
};

inline Buffer byte_field(const Forest& f,const Span& s) {
    Buffer b(f.enclosures.at(s.owner).extent,0);
    if(!f.read_byte_sections({&s,1},b)) throw invalid_argument("inconsistent field support");
    return b;
}
inline Clock timing(const Forest& f,const Span& s) {
    const auto& e=f.enclosures.at(s.owner);
    if (e.meta_hi-e.meta_lo!=4 || std::memcmp(f.wire.data()+e.meta_lo,"HC01",4))
        throw invalid_argument("unknown field profile");
    const auto raw=byte_field(f,s);
    Bytes b=raw;
    Clock clock;
    clock.width=read_int(b); clock.height=read_int(b);
    const U n=read_int(b);
    clock.loops=I64(read_int(b))-1;
    clock.unit_num=read_int(b);clock.unit_den=read_int(b);
    for (U i=0;i<n;++i) clock.delay.push_back(read_int(b));
    if (!b.empty()) throw invalid_argument("unclaimed timing bytes");
    return clock;
}

struct Field {
    Clock clock;
    Layout layout;
    Planes changes;
    U image=0,motion=0;
    explicit Field(Clock c):clock(std::move(c)),layout(clock.shape()),changes(layout.g) {}
};
// Sparse readback is distinct from rendering. A finite prefix commits
// complete layers only. Nothing after the admitted cut is needed.
inline Planes measurements(Field& field,const Forest& f,U through=UINT64_MAX,bool key_only=false) {
    auto& team=tiles::Team::local();
    tiles::Team::Scratch scope(team);
    auto& w=team.resume();
    auto** spans=program::zeros<const Span*>(w.output,f.enclosures.size());
    for(const auto& s:f.spans) if(s.kind==SPAN_SUPPORT) spans[s.owner]=&s;
    auto& geom=field.layout.geometry;
    Planes coded(field.layout.g);
    auto** layers=w.output.array<program::ReadLayer*>(f.enclosures.size());
    auto* extra=w.output.array<Span>(f.enclosures.size());
    size_t n=0,count=0,bytes=0;
    for(size_t i=1;i<f.enclosures.size();++i) {
        const auto& e=f.enclosures[i];
        if(!e.complete || !e.intact || e.parent!=0) continue;
        Bytes role=Bytes(f.wire).subspan(e.meta_lo,e.meta_hi-e.meta_lo);
        const U id=read_int(role);
        if(id/2>through || (key_only && id%2)) continue;
        if(!role.empty() || !spans[i] || id>=geom.layers || e.extent!=geom.domain[id].extent)
            throw invalid_argument("field domain mismatch");
        const auto& s=*spans[i];
        const auto events=s.data_hi-s.data_lo;
        if(e.val_spec!=make_val_spec(8,false) || (events && !(e.mark&BIT_VALUES)) ||
           events>f.wire.size()-s.wire_hi)
            throw invalid_argument("incompatible field value");
        const bool aux=i+1<f.enclosures.size() && f.enclosures[i+1].parent==i && spans[i+1];
        size_t extent=aux?f.enclosures[i+1].extent:0;
        if(!events) {
            if(extent) throw invalid_argument("unclaimed excess");
            continue;
        }
        auto* graph=layers[n++]=w.output.make<program::ReadLayer>();
        graph->geom=&geom;graph->support=&s;graph->id=U32(id);
        graph->height=pyramid_height(e.extent);graph->wire=f.wire;
        graph->target.bind(coded.storage.pages());
        if(extent) {extra[count++]=*spans[i+1];bytes+=extent;}
        (id&1?field.motion:field.image)+=events;
    }
    auto* data=w.output.array<U8>(bytes);
    if(count && !f.read_byte_sections({extra,count},{data,bytes}))
        throw invalid_argument("inconsistent carry support");
    size_t at=0;
    for(size_t i=0;i<n;++i) {
        auto* g=layers[i];
        if(at<count && extra[at].owner==g->support->owner+1) {
            auto length=f.enclosures[extra[at++].owner].extent;
            g->carry={data,length};data+=length;
        }
        w.submit(w.near(i),[g](tiles::Worker& lane){g->begin(lane);});
    }
    team.finish();
    for(size_t i=0;i<n;++i) layers[i]->append(coded);
    return coded;
}
inline Field detokenize(const Forest& f,U through=UINT64_MAX,bool key_only=false) {
    for(const auto& s:f.spans) if(s.kind==SPAN_SUPPORT && !s.owner) {
        Field field(timing(f,s));
        auto coded=measurements(field,f,through,key_only);
        field.changes=field.layout.recover(coded);
        return field;
    }
    throw invalid_argument("clock unavailable");
}
class Displays {
    const Field& field;
    Renderer synth;
    U32 tick=0;
public:
    Buffer pixels;
    explicit Displays(const Field& f):field(f),synth(f.layout.g),pixels(f.layout.g.row_size()) {}
    bool next() {
        if (tick==field.layout.g.n) return false;
        synth.display(field.changes,tick++,pixels);
        return true;
    }
};

// Conventional contiguous byte sink and the release cuts. The encoder
// itself publishes ranked views and does not parse its own output.

inline Count counts(const program::Graph& g) {
    Count result;
    const auto& p=g.publication;
    for(U i=0;i<p.n;++i) {
        auto& row=p.layer[i];
        if(!row.values) continue;
        ++result.layers;
        (i&1?result.motion:result.image)+=row.values;
        result.carry_bytes+=row.carry;
    }
    p.cuts([&](U stage,U bytes,U){result.cuts.push_back({stage,bytes});});
    for(U d=0;d<=g.g.depth;++d) {
        const auto& group=g.plan.groups[d];
        result.tracks.first+=group.active_channels;
        result.tracks.second+=group.through;
    }
    return result;
}
} // namespace cca::field
