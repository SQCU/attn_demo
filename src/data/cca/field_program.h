// One field transformation. Input, page lifetimes and sink choice are
// explicit operands. No intermediate CCC document crosses this boundary.
#pragma once
#include "../clodtok.h"
#include <array>
#include <cmath>
#include <numbers>

namespace cca::field::program {
using namespace tiles;

// Reduction of changes on an occupied spatial interval. The only time
// index materialized is the incidence relation of the chirplet supports.

using Size=std::size_t;
using Bytes=tiles::Bytes;
template<class T> inline T* zeros(Arena& a,Size n) {
    auto* p=a.array<T>(n);
    std::fill_n(p,n,T{});
    return p;
}

struct Metrics {
    U64 painted,lifted,representatives,changes,products,packets,restored;
    tiles::RunStats device;
    Metrics& operator+=(const Metrics& m) {
        device+=m.device;
        painted+=m.painted;lifted+=m.lifted;representatives+=m.representatives;changes+=m.changes;
        products+=m.products;packets+=m.packets;restored+=m.restored;
        return *this;
    }
};

// Contiguous source incidence. Forward and inverse read the same
// sparse columns. A pivot's unit diagonal is implicit.
struct Pivot {
    U32 tick,lo,hi,depth,rank;
};
struct Link {I64 weight;U32 target;};
struct Axis {
    U32 x,y;
    U64 width;
};
// One declaration of the ordinal domain for both directions.
struct Section {
    Section* next;
    U64 base,limit;
    U32 d,first,count,slot;
};
struct Domain {
    Section *head,*tail;
    U64 extent;
    U32 slots;
};
struct Geometry {
    U32 n,depth,height;
    Axis* axis;
    U32* position;
    Pivot* pivot;
    std::span<Link>* incoming;
    Domain* domain;
    Section** basis;
    U32 layer(U32 d,U32 tick) const {
        return tick?2*std::max(d,pivot[position[tick]].depth)+1:2*d;
    }
    U64 address(U32 d,U32 tick) const {
        if(!tick) return 0;
        const auto& p=pivot[position[tick]];
        return basis[p.depth*(depth+1)+d]->base+4*axis[d].width*p.rank;
    }
    Size layers,filter_words;
    bool wide;
    // One compiled filter per distinct support shape, shared across every
    // spatial position. Parent indices refer to the enclosing filter.
    // Tick zero is the independent image.
    struct Analysis {
        const I64* weight;
        U32 begin,depth,bytes,parent=no_clock;
    };
    Analysis* analysis;
    FilterSpan* supports;
    // An isolated unit diagonal has neither another input nor a reader
    // in the temporal product. The spatial lift is its final coefficient.
    bool isolated(U32 t) const {
        return analysis[t].weight==analysis[0].weight && incoming[t].empty();
    }
    U32 tick(const Section& p,U32 j,U32 id) const {
        return id&1 ? pivot[p.first+j].tick : 0;
    }
    static constexpr I64 unit=I64(1)<<32;

    // One table per distinct (interval length, smooth or contrast).
    // A depth has at most two lengths, even for ragged clocks.
    struct Kernel {Kernel* next;U32 length;bool contrast;I64* coefficient;U32 bytes;};
    Kernel* sample(Arena& a,Kernel* known,U32 length,bool contrast) {
        for(auto* k=known;k;k=k->next)
            if(k->length==length && k->contrast==contrast) return k;
        auto* f=a.make<Kernel>(known,length,contrast,a.array<I64>(length));
        filter_words+=length-1-contrast;
        const U32 split=contrast?length/2:0;
        constexpr auto turn=2*std::numbers::pi;
        double dc=0,ac=0,d=0,e=0;
        for(U32 j=0;j<length;++j) {
            const auto [g,h]=tiles::chirp_sinusoid(turn,(j+.5)/length-.5);
            dc+=g;ac+=h;
            if(j>=split) {d+=g;e+=h;}
        }
        const double mean=ac/dc;
        const double norm=contrast?e-d*mean:dc;
        double integral=0;
        __int128 magnitude=0;
        for(U32 j=length;j-->1;) {
            const auto [g,h]=tiles::chirp_sinusoid(turn,(j+.5)/length-.5);
            integral+=contrast?h-g*mean:g;
            auto& k=f->coefficient[j];
            k=j==split?0:std::llround(unit*(integral/norm));
            magnitude+=k<0?-__int128(k):__int128(k);
        }
        // The diagonal is included exactly once in the forward sum. The
        // inverse adjacency excludes this coefficient.
        f->coefficient[split]=unit;
        const __int128 bound=(magnitude+unit)*2040+unit/2;
        wide|=bound>INT64_MAX;
        const U64 extra=2*U64(bound>>32)-256;
        f->bytes=4*U32(1+ceil_div(std::bit_width(extra),7));
        return f;
    }
    void build(Arena& a,U32 width,U32 rows,U32 frames) {
        n=frames;depth=std::bit_width(std::max(width,rows)-1);
        axis=a.array<Axis>(depth+1);
        U64 old=0;
        for(U32 d=0;d<=depth;++d) {
            const U64 step=U64(1)<<(depth-d);
            U32 x=ceil_div(width,step),y=ceil_div(rows,step);
            const U64 size=U64(x)*y;
            axis[d]={x,y,size-old};
            old=size;
        }
        incoming=zeros<std::span<Link>>(a,n);
        position=a.array<U32>(n);
        pivot=a.array<Pivot>(n-1);
        analysis=zeros<Analysis>(a,n);
        const auto* one=a.make<I64>(unit);
        analysis[0]={one,0,0,12};
        height=n>2?std::bit_width(n-2):0;
        auto* counts=zeros<U32>(a,height+1);
        U32 used=0;
        auto insert=[&](U32 from,U32 until,U32 d,U32 parent=no_clock) {
            const U32 at=d?from+(until-from)/2:from;
            position[at]=used;
            analysis[at]={one,at,d,12,parent};
            pivot[used++]={at,from,until,d,counts[d]++};
        };
        if(n>1) insert(1,n,0);
        if(n>2) insert(1,n,1,1);
        for(U32 i=1;i<used;++i) {
            auto [t,begin,end,d,r]=pivot[i];
            if(t-begin>=2) insert(begin,t,d+1,t);
            if(end-t>=2) insert(t,end,d+1,t);
        }
        Kernel* known=nullptr;
        auto** filters=zeros<Kernel*>(a,used);
        auto* degree=zeros<U32>(a,n);
        Size terms=0;
        for(U32 i=0;i<used;++i) {
            const auto [t,begin,end,d,r]=pivot[i];
            if(end-begin<=1+bool(d)) continue;
            auto* f=filters[i]=sample(a,known,end-begin,d!=0);
            if(f->next==known) known=f;
            analysis[t].weight=f->coefficient;analysis[t].begin=begin;analysis[t].bytes=f->bytes;
            for(U32 j=begin+1;j<end;++j) if(j!=t && f->coefficient[j-begin]) {++degree[j];++terms;}
        }
        auto* edge=a.array<Link>(terms);
        for(U32 i=0;i<n;++i) if(degree[i]) {
            incoming[i]={edge,degree[i]};
            edge+=degree[i];
        }
        for(U32 i=0;i<used;++i) if(auto* f=filters[i]) {
            const auto [t,begin,end,d,r]=pivot[i];
            for(U32 j=begin+1;j<end;++j) if(auto k=f->coefficient[j-begin];j!=t && k)
                incoming[j][--degree[j]]={k,i};
        }
        // Coefficients are indexed by source tick in a borrowed page.
        // The half-open source interval excludes boundary pivots. Only
        // the independent image and the first change include the left end.
        supports=a.array<FilterSpan>(n);
        for(U32 t=0;t<n;++t) {
            const auto& f=analysis[t];
            const auto* mark=t?pivot+position[t]:nullptr;
            const auto from=t?mark->lo+bool(f.depth):0u;
            supports[t]={byte_offset(*a.backing(),f.weight)/8-f.begin,from,t?mark->hi:1u,
                         f.parent,U32(incoming[t].size()),f.bytes,0};
        }
        layers=2*(1+std::max(height,depth));
        domain=zeros<Domain>(a,layers);
        basis=zeros<Section*>(a,(height+1)*(depth+1));
        U32 begin=0;
        for(U32 j=0;j<=height+1;++j) {
            const U32 count=j?counts[j-1]:1;
            if(!count) continue;
            for(U32 d=0;d<=depth;++d) {
                U32 id=2*std::max(j?j-1:0,d)+bool(j);
                auto& row=domain[id];
                if(4*axis[d].width>(kMaxExtent-row.extent)/count)
                    throw std::length_error("HC01 support exceeds the ordinal alphabet");
                const auto base=row.extent;
                row.extent+=count*4*axis[d].width;
                auto* q=a.make<Section>(nullptr,base,row.extent,d,begin,count,row.slots++);
                if(j) basis[(j-1)*(depth+1)+d]=q;
                if(row.tail) row.tail->next=q;else row.head=q;
                row.tail=q;
            }
            if(j) begin+=count;
        }
    }
};

using Quad=std::array<int16_t,4>;
constexpr U32 side=32,steps=5;
constexpr U32 root_slot=3*(side-1);
constexpr U32 first_row(U32 level) {return 3*(side-(side>>level));}
constexpr U32 row_number(U32 level,U32 y,U32 band) {
    return first_row(level)+(band?(side>>(level+1))+2*y+band-1:y);
}
struct Owner {
    U32 depth,x,y;
    U32 levels() const {return std::min(depth,steps);}
    U32 left() const {return x*side;}
    U32 top() const {return y*side;}
};
struct Rank {
    U32 depth;
    U64 base;
};
template<class F> inline void ranks(const Geometry& g,Owner owner,F send) {
    for(U32 k=0;k<owner.levels();++k) {
        U32 d=owner.depth-k;
        const auto hi=g.axis[d],lo=g.axis[d-1];
        U32 x=owner.left()>>(k+1),y=owner.top()>>(k+1);
        const U32 count=std::min(side>>(k+1),lo.y-y);
        for(U32 i=0;i<count;++i) {
            const U64 start=U64(lo.y)*(hi.x-lo.x)+U64(y+i)*hi.x+x;
            send(row_number(k,i,0),Rank{d,U64(y+i)*(hi.x-lo.x)+x});
            send(row_number(k,i,1),Rank{d,start});
            send(row_number(k,i,2),Rank{d,start+lo.x});
        }
    }
    if(owner.depth<=steps) send(root_slot,Rank{0,0});
}

// GIF89a front end. Descriptors share indexed palettes and borrow compressed
// sub-block views. An opaque run writes a local paint claim, a transparent run
// advances only the source ordinal. No index plane is allocated.

constexpr U32 transparent_white=0x00ffffffu;
inline U32 le(const U8* p) {return load_le16(p);}
struct Palette {
    const U8* base;
    U32 count;
    U32 at(U32 i) const {
        const auto* p=base+3*i;
        return 0xff000000u|(U32(p[0])<<16)|(U32(p[1])<<8)|p[2];
    }
};
struct Reader {
    Bytes bytes;
    auto take(Size count) {
        if(count>bytes.size()) throw std::invalid_argument("short indexed source");
        auto* p=bytes.data();
        bytes=bytes.subspan(count);
        return p;
    }
    U32 byte() {return *take(1);}
    Palette table(U32 flags) {
        if(!(flags&128)) return {};
        auto n=2u<<(flags&7);
        return {take(3*n),n};
    }
    void skip() {while(auto n=byte()) take(n);}
};

struct Frame;
struct Slice;
// One row is final on crossing a spatial tile or a source scanline.
// The header is followed by a start mask and exactly popcount(starts)
// colours. Frame order, including interlace, never revisits this row.
template<bool Low> inline void project_row(const Pages& slab,BufferView view,BufferView) {
    const auto& a=*tiles::row<RowProjection>(slab,view,0);
    auto* base=slab.data();
    if constexpr(Low) {
        auto* output=reinterpret_cast<U32*>(base+a.destination);
        auto* in=reinterpret_cast<const U32*>(base+a.source);
        U32 mask=0;
        for(U32 i=0;i<a.count;++i) mask|=1u<<(in[3*i+1]&31);
        output[0]=output[1]=mask;
        for(U32 i=0;i<a.count;++i) {
            auto bit=1u<<(in[3*i+1]&31);
            output[2+std::popcount(mask&(bit-1))]=in[3*i+2];
        }
    } else {
        auto* offsets=reinterpret_cast<U64*>(base+a.source);
        PaintCounts counts{};
        U64 slot[side];
        for(U32 j=0;j<a.count;++j) {
            auto* p=reinterpret_cast<const U32*>(base+offsets[j]);
            counts.invalid|=p[0]>>31;
            counts.runs+=(p[0]>>8)&127;
            if(p[1]) {
                counts.sites+=std::popcount(p[1]);
                U32 y=p[0]&31;
                slot[y]=offsets[j]+4;
                counts.rows|=1u<<y;
            }
        }
        U32 i=0;
        for(auto m=counts.rows;m;m&=m-1) offsets[i++]=slot[std::countr_zero(m)];
        *reinterpret_cast<PaintCounts*>(base+a.destination)=counts;
    }
}
template<bool Low,class Done>
inline void project_rows(Worker& w,RowProjection* rows,Size n,Size lanes,Done done) {
    if(!n) {done(w);return;}
    RowPool::offer_tiled(w,Low?Kernel::Promote:Kernel::PaintIndex,project_row<Low>,rows,n,
                         lanes,sizeof(RowProjection)*n+24*lanes,12*lanes,done);
}

struct Paint {
    Paint* neighbour;
    Slice* owner;
    const Frame* source;
    PaintCounts counts;
    U64* offsets;
};

struct Slice {
    Size readers;
    Arena pages;
    // Lookup is private to a single descriptor and expires with its
    // expansion. Only the linked occupied claims cross that boundary.
    Paint** lookup;
};
struct Frame {
    Frame* next;
    Palette colors;
    const Port* payload;
    List<U8> lengths;
    Size data;
    Size encoded;
    Arena grammar;
    Slice* slices;
    U32 tick,x,y,width,height,right,bottom,start,stop;
    U32 code_bits,dispose,delay,transparent;
    bool interlaced;
    U64 skipped,runs;

    Paint* activate(Worker& w,U32 col,U32 row) {
        auto& s=slices[row-start];
        if(!s.lookup) s.lookup=zeros<Paint*>(grammar,ceil_div(right,side)-x/side);
        auto*& cell=s.lookup[col-x/side];
        if(!cell) {
            s.pages.enter(w.output);
            cell=s.pages.make<Paint>();
            cell->source=this;
            cell->owner=&s;++s.readers;
        }
        return cell;
    }
    U32 outside(U32 background) const {return transparent<256?transparent_white:background;}
    template<class Submit> void read(Worker& w,CodeWindow* packet,Submit submit);
    template<class Submit> void map(Worker& w,const CodeWindow& packet,Submit submit);
    template<class Submit> void project(Worker& w,const PhraseTable& p,Submit submit);
    template<class Submit> void expand_present(Worker& w,Submit submit);
};

struct Source {
    Frame* head;
    Frame** frame;
    U32 width,height,background,loops,size;
    U64 indices;
    void parse_view(Worker& w,Bytes input) {
        auto& a=w.output;
        auto view=borrow(w.team->pages(),input.data(),input.size(),1,1);
        auto* port=a.make<Port>(bind_port(w,view,input.data()));
        Reader r{input};
        auto* file=r.take(13);
        if(std::memcmp(file,"GIF",3)) throw std::invalid_argument("expected indexed GIF stream");
        width=le(file+6);height=le(file+8);
        if(!width || !height) throw std::invalid_argument("empty canvas");
        const auto global=r.table(file[10]);
        background=file[11]<global.count?global.at(file[11]):transparent_white;
        U32 transparent=256,dispose=0,delay=0;
        auto** link=&head;
        for(;;) {
            auto label=r.byte();
            if(label==0x3b) break;
            if(label==0x21) {
                U32 tag=r.byte(),length=r.byte();
                const auto* data=r.take(length);
                if(tag==1) {transparent=256;dispose=delay=0;}
                if(tag==0xf9 && length==4) {
                    transparent=(data[0]&1)?data[3]:256;
                    dispose=(data[0]>>2)&7;delay=le(data+1);
                }
                if(tag==0xff && length==11 && (!std::memcmp(data,"NETSCAPE2.0",11)
                          || !std::memcmp(data,"ANIMEXTS1.0",11))) {
                    length=r.byte();auto* app=r.take(length);
                    if(length==3 && *app==1) loops=le(app+1)+1;
                }
                if(length) r.skip();
                continue;
            }
            if(label!=0x2c) throw std::invalid_argument("unknown indexed block");
            const auto* d=r.take(9);
            auto* f=a.make<Frame>();
            *link=f;link=&f->next;
            f->x=le(d);f->y=le(d+2);
            f->width=le(d+4);f->height=le(d+6);
            if(!f->width || !f->height) throw std::invalid_argument("empty graphic");
            f->right=std::min(width,f->x+f->width);
            f->bottom=std::min(height,f->y+f->height);
            if(f->x<f->right && f->y<f->bottom) {
                f->start=f->y/side;f->stop=U32(ceil_div(f->bottom,side));
                f->slices=zeros<Slice>(a,f->stop-f->start);
            }
            f->colors=d[8]&128?r.table(d[8]):global;
            f->interlaced=(d[8]&64)!=0;
            f->tick=size++;f->delay=delay;f->dispose=dispose;f->transparent=transparent;
            transparent=256;dispose=delay=0;
            f->code_bits=r.byte();
            if(!f->code_bits || f->code_bits>8) throw std::invalid_argument("indexed code width");
            f->payload=port;f->lengths.arena=&a;
            f->data=Size(r.bytes.data()-input.data())+1;
            while(auto length=r.byte()) {
                f->lengths.push_back(U8(length));
                f->encoded+=length;r.take(length);
            }
            indices+=U64(f->width)*f->height;
        }
        if(!size) throw std::invalid_argument("missing graphic");
        frame=a.array<Frame*>(size);
        for(auto* f=head;f;f=f->next) frame[f->tick]=f;
    }
};

// The two references are a shorter phrase and a dyadic prefix. Jumps
// can truncate a run on its right but never change its left endpoint.
inline IndexedWord select_run(const IndexedWord* words,IndexedWord word,U32 pos) {
    while(pos<word.size()-word.tail()) {
        const auto& skip=words[word.jump];
        word=pos<skip.size() && skip.size()<word.size()-word.tail()?skip:words[word.parent];
    }
    return word;
}

// A source packet ends between compressed sub-blocks. The four
// carried scalars describe the next bit and the current code width.
// No lane ever grows a dictionary. A new definition always points to
// the preceding observation, including the KwKwK case.
struct Phrases {
    static void codes(const Pages& s,BufferView x,BufferView y) {
        auto& a=*tiles::row<CodeWindow>(s,x,0);
        auto* dst=reinterpret_cast<U32*>(s.data()+a.links);
        const auto* len=s.data()+a.lengths;
        const auto* p=RowPool::source(s,y)+a.source;
        U32 spans[32],n=std::min<U64>(32,a.blocks),bytes=0;
        for(U32 i=0;i<n;++i) spans[i]=bytes+=len[i];
        const U32 clear=1u<<(a.minimum-1);
        U64 bits=a.carry;
        U32 have=a.filled,used=a.head,width=a.bits,epoch=a.epoch;
        for(U32 j=0;j<n;++j) {
            auto* last=p+spans[j]+j;
            auto* at=p+(j?spans[j-1]:0)+j;
            while(at<last || have>=width) {
                while(have<width && at<last) {
                    if(last-at>=4) {
                        U32 next;std::memcpy(&next,at,4);
                        bits|=U64(next)<<have;have+=32;at+=4;
                    } else {bits|=U64(*at++)<<have;have+=8;}
                }
                if(have<width) break;
                const U32 symbol=U32(bits)&((1u<<width)-1);
                have-=width;bits>>=width;
                if(symbol==clear) {width=a.minimum;epoch=0;continue;}
                if(symbol==clear+1 || symbol>=clear+2+epoch) {
                    a.head=used;a.blocks=0;return;
                }
                dst[used]=symbol<clear?symbol:code_link(used,epoch,symbol,clear);
                if(++used==a.capacity) {a.head=used;a.blocks=0;return;}
                if(++epoch>=std::max(2u,width_change(width,clear)) && width<12) ++width;
            }
        }
        a.lengths+=n;a.source+=bytes+n;a.blocks-=n;
        a.head=used;a.bits=width;a.epoch=epoch;
        a.carry=U32(bits);a.filled=have;
    }

    // Fused binary-lifting phrase expansion: ONE Router::route + ONE AIR
    // command buffer (encoder-internal barriers) or ONE SIMD team loop
    // with early-exit as soon as all pointers reach inf.
    template<class Done> struct ExpandState {
        struct PingPong {
            U32* buf[2]{};
            U32* at(unsigned k) const {return buf[k&1];}
        };
        PhraseTable* p;
        U32 *links,*starts,*hints,*up,*col;
        IndexedWord* words;
        PingPong dist,root,same,sdist,edge,run,hold;
        Size *len_sz,*run_sz,*hold_sz;
        Arena scratch;
        Size n,extent,alpha;
        unsigned rounds,up_done=0,same_done=0;
        bool precomputed=false;
        Done done;
        explicit ExpandState(Done d):done(d){}
        static constexpr U32 inf=UINT32_MAX;
        static Grid grid_for(Worker&,Size m,Size elem) {
            return {m,0,0,std::max<Size>(1,hardware().l1/std::max<Size>(1,elem*4)),elem};
        }
        void allocate_sizes(Pages& slab) {
            scratch.bind(slab);
            Size* sizes=scratch.array<Size>(3*(n+1));
            len_sz=sizes;run_sz=sizes+(n+1);hold_sz=sizes+2*(n+1);
        }
        void allocate_lift(Size planes) {
            U32* pool=scratch.array<U32>((planes+15)*n);
            auto take=[&](Size k=1){auto* x=pool;pool+=k*n;return x;};
            auto pair=[&]{return PingPong{{take(),take()}};};
            up=take(planes);col=take();
            dist=pair();root=pair();same=pair();sdist=pair();edge=pair();run=pair();hold=pair();
        }
        template<class Finish>
        void run_cpu(Worker& q,Finish finish) {
            const Size count=n;
            // Every LZW link satisfies ref - 256 < i (deferred-clear 12-bit
            // epochs can span >4096 entries, so index flat by i, not mod 4096).
            // Single fused pass computes lengths, runs, holds, cumulative ranks,
            // and jump pointers with ~22 B/code instead of 132 B/code + 37 passes.
            if(count<=262144) {
                U16* d0=scratch.array<U16>(count);
                U16* sd=scratch.array<U16>(count);
                U8* r0=scratch.array<U8>(count);
                U8* c0=scratch.array<U8>(count);
                U32* ed=scratch.array<U32>(count);
                U32* rn=scratch.array<U32>(count);
                U32* hl=scratch.array<U32>(count);
                U32* up16=scratch.array<U32>(count);
                const U32 a=U32(alpha);
                Size cum_len=0,cum_run=0,cum_hold=0;
                len_sz[0]=0;run_sz[0]=0;hold_sz[0]=0;starts[0]=0;
                for(Size i=0;i<count;++i) {
                    const U32 ref=links[i];
                    U32 len,root_c,c,tail,e,rv,hv;
                    if(ref<256) {
                        len=1;root_c=c=ref;tail=1;e=U32(i);
                        rv=U32(c!=a);hv=U32(c==a);
                        up16[i]=inf;
                    } else {
                        const U32 prev=ref-256;
                        len=U32(d0[prev])+1;
                        root_c=r0[prev];
                        c=prev+1==U32(i)?root_c:r0[prev+1];
                        const bool eq=c==c0[prev];
                        tail=eq?U32(sd[prev])+1:1;
                        e=eq?ed[prev]:U32(i);
                        rv=rn[prev]+U32(!eq && c!=a);
                        hv=hl[prev]+U32(c==a);
                        if(len>=16 && !(len&15)) {
                            U32 at=prev;
                            for(unsigned s=1;s<16;++s) at=links[at]-256;
                            up16[i]=at;
                        } else up16[i]=inf;
                    }
                    d0[i]=U16(len);r0[i]=U8(root_c);c0[i]=U8(c);
                    sd[i]=U16(tail);ed[i]=e;rn[i]=rv;hl[i]=hv;
                    const U32 er=links[e];
                    const U32 parent=er<256?e:er-256;
                    const U32 term=tail|(len<<12)|(c<<24);
                    U32 jmp=ref<256?U32(i):ref-256;
                    if(len>32 && !(len&1)) {
                        const U32 goal=std::has_single_bit(len)?len/2:(len&(len-1));
                        U32 steps=len-goal,at=U32(i),cl=len;
                        while(steps && (cl&15)) {at=links[at]-256;--cl;--steps;}
                        while(steps>=16) {at=up16[at];steps-=16;}
                        while(steps--) at=links[at]-256;
                        jmp=at;
                    }
                    cum_len+=len;cum_run+=rv;cum_hold+=hv;
                    words[i]={U32(cum_len),parent,term,jmp};
                    starts[i+1]=U32(cum_run);
                    len_sz[i+1]=cum_len;run_sz[i+1]=cum_run;hold_sz[i+1]=cum_hold;
                }
                precomputed=true;
                finish(q);
                return;
            }
            allocate_lift(std::max<Size>(1,rounds+1));
            auto jump=[count](Worker& w,U32* ui,U32* uo,U32* di,U32* d_o,U32* ri,U32* ro,auto next) {
                auto* live=w.output.make<std::atomic<bool>>(false);
                map_tiles(w,grid_for(w,count,24),[ui,uo,di,d_o,ri,ro,live](Worker&,Size i) {
                    const U32 pr=ui[i];
                    if(pr==inf) {uo[i]=inf;d_o[i]=di[i];ro[i]=ri[i];}
                    else {
                        const U32 gp=ui[pr];
                        uo[i]=gp;d_o[i]=di[i]+di[pr];ro[i]=ri[pr];
                        if(gp!=inf) live->store(true,std::memory_order_relaxed);
                    }
                },[live,next](Worker& r){next(r,live->load(std::memory_order_relaxed));});
            };
            // Nested CPS loops share one route reservation with zero router calls.
            auto after_sums=[this,finish](Worker& w) {
                U32 *d0=dist.at(up_done),*sd=sdist.at(same_done),*ed=edge.at(same_done);
                U32 *rn=run.at(up_done),*hl=hold.at(up_done);
                map_tiles(w,grid_for(w,n,44),[this,d0,sd,ed,rn,hl](Worker&,Size i) {
                    const U32 len=d0[i]+1,c=col[i],tail=sd[i];
                    const U32 e=ed[i],er=links[e];
                    const U32 parent=er<256?e:er-256;
                    const U32 term=tail|(len<<12)|(c<<24);
                    const U32 ref=links[i];
                    U32 jmp=ref<256?U32(i):ref-256;
                    if(len>32 && !(len&1)) {
                        const U32 goal=std::has_single_bit(len)?len/2:(len&(len-1));
                        const U32 steps=len-goal;
                        U32 at=U32(i);
                        for(unsigned b=0;b<up_done;++b)
                            if(steps&(1u<<b)) at=up[Size(b)*n+at];
                        jmp=at;
                    }
                    words[i]={0,parent,term,jmp};
                    len_sz[i]=Size(len);
                    run_sz[i]=rn[i];
                    hold_sz[i]=hl[i];
                },finish);
            };
            struct Loop {
                ExpandState* s;
                decltype(jump) jump_fn;
                decltype(after_sums) end_fn;
                void sums(Worker& w,unsigned k) const {
                    if(k>=s->up_done) {end_fn(w);return;}
                    U32 *uk=s->up+Size(k)*s->n,*ri=s->run.at(k),*ro=s->run.at(k+1),
                        *hi=s->hold.at(k),*ho=s->hold.at(k+1);
                    map_tiles(w,grid_for(w,s->n,20),[uk,ri,ro,hi,ho](Worker&,Size i) {
                        const U32 pr=uk[i];
                        if(pr==inf) {ro[i]=ri[i];ho[i]=hi[i];}
                        else {ro[i]=ri[i]+ri[pr];ho[i]=hi[i]+hi[pr];}
                    },[self=*this,k](Worker& r){self.sums(r,k+1);});
                }
                void same_step(Worker& w,unsigned k) const {
                    if(k>=s->rounds) {s->same_done=s->rounds;sums(w,0);return;}
                    jump_fn(w,s->same.at(k),s->same.at(k+1),s->sdist.at(k),s->sdist.at(k+1),
                            s->edge.at(k),s->edge.at(k+1),[self=*this,k](Worker& r,bool more) {
                                if(more) self.same_step(r,k+1);
                                else {self.s->same_done=k+1;self.sums(r,0);}
                            });
                }
                void finish_up(Worker& w) const {
                    const U32* r0=s->root.at(s->up_done);
                    map_tiles(w,grid_for(w,s->n,28),[self=*this,r0](Worker&,Size i) {
                        const U32 ref=self.s->links[i];
                        const U32 c=ref<256?ref:r0[(ref-256)+1==i?ref-256:ref-255];
                        self.s->col[i]=c;
                    },[self=*this](Worker& r) {
                        map_tiles(r,grid_for(r,self.s->n,28),[self](Worker&,Size i) {
                            const U32 ref=self.s->links[i],c=self.s->col[i];
                            const bool lit=ref<256;
                            const U32 prev=lit?0:ref-256;
                            const bool eq=!lit && c==self.s->col[prev];
                            self.s->same.buf[0][i]=eq?prev:inf;
                            self.s->sdist.buf[0][i]=1;self.s->edge.buf[0][i]=U32(i);
                            self.s->run.buf[0][i]=!eq && c!=self.s->alpha;
                            self.s->hold.buf[0][i]=c==self.s->alpha;
                        },[self](Worker& t){self.same_step(t,0);});
                    });
                }
                void up_step(Worker& w,unsigned k) const {
                    if(k>=s->rounds) {s->up_done=s->rounds;finish_up(w);return;}
                    jump_fn(w,s->up+Size(k)*s->n,s->up+Size(k+1)*s->n,
                            s->dist.at(k),s->dist.at(k+1),s->root.at(k),s->root.at(k+1),
                            [self=*this,k](Worker& r,bool more) {
                                if(more) self.up_step(r,k+1);
                                else {self.s->up_done=k+1;self.finish_up(r);}
                            });
                }
            };
            auto* loop=q.output.make<Loop>(this,jump,after_sums);
            map_tiles(q,grid_for(q,n,16),[this](Worker&,Size i) {
                const U32 ref=links[i];
                const bool lit=ref<256;
                up[i]=lit?inf:ref-256;
                dist.buf[0][i]=lit?0:1;
                root.buf[0][i]=lit?ref:0;
            },[loop](Worker& r){loop->up_step(r,0);});
        }
        void finish_after_core(Worker& r) {
            auto* left=r.output.make<Size>(Size(3));
            auto after=[this,left](Worker& u) {
                u.arrived(*left,[this](Worker& v){finish_indices(v);});
            };
            ranks(r,n,len_sz,[after](Worker& u,Size){after(u);});
            ranks(r,n,run_sz,[after](Worker& u,Size){after(u);});
            ranks(r,n,hold_sz,[after](Worker& u,Size){after(u);});
        }
        void finish_indices(Worker& q) {
            auto after_copy=[this](Worker& r){
                if(len_sz[n]<extent) {
                    p->used=0;p->active=U32(run_sz[n]);p->skipped=U32(hold_sz[n]);
                    scratch.retire(r.output);
                    done(r);
                    return;
                }
                const Size last_idx=Size(std::lower_bound(len_sz+1,len_sz+n+1,extent)-(len_sz+1));
                const Size used=last_idx+1;
                const U32 decoded_last=U32(len_sz[last_idx]);
                const U32 end_last=U32(len_sz[last_idx+1]);
                U32 skipped=U32(hold_sz[last_idx+1]);
                const Size nh=ceil_div(extent,Size(1)<<IndexedShape::shift);
                auto build_hints=[this,used,nh,skipped](Worker& t,U32 final_skipped){
                    p->used=U32(used);p->active=starts[used];p->skipped=final_skipped;
                    hints[nh]=U32(used);
                    if(!nh) {scratch.retire(t.output);done(t);return;}
                    auto search=[this,used](Worker&,Size h){
                        const U32 target=U32(h<<IndexedShape::shift);
                        Size lo=0,hi=used;
                        while(lo<hi) {
                            const Size mid=(lo+hi)>>1;
                            if(words[mid].end<=target) lo=mid+1; else hi=mid;
                        }
                        hints[h]=U32(lo);
                    };
                    if(nh*16<=hardware().l1) {
                        for(Size h=0;h<nh;++h) search(t,h);
                        scratch.retire(t.output);done(t);return;
                    }
                    Vectors v{};
                    v.threads=nh;
                    v.args.shape[0]=7;v.args.shape[1]=nh;
                    v.args.shape[2]=used;v.args.shape[3]=alpha;
                    v.set(t,0,reinterpret_cast<U32*>(words),used*4);
                    v.set(t,1,hints,nh);
                    v.map(t,{Kernel::Phrases,nh,nh*8+used*16,nh*16},grid_for(t,nh,8),search,
                          [this](Worker& u){scratch.retire(u.output);done(u);});
                };
                if(end_last<=extent) {build_hints(r,skipped);return;}
                const Size tail_n=end_last-extent;
                auto* drop=scratch.make<std::atomic<U32>>(U32(0));
                const IndexedWord last_word=words[last_idx];
                map_tiles(r,grid_for(r,tail_n,8),[this,drop,last_word,decoded_last](Worker&,Size k){
                    if(select_run(words,last_word,U32(extent+k)-decoded_last).index()==alpha)
                        drop->fetch_add(1,std::memory_order_relaxed);
                },[build_hints,skipped,drop](Worker& t){
                    build_hints(t,skipped-drop->load(std::memory_order_relaxed));
                });
            };
            if(precomputed) {after_copy(q);return;}
            starts[0]=0;
            map_tiles(q,grid_for(q,n,16),[this](Worker&,Size i){
                words[i].end=U32(len_sz[i+1]);
                starts[i+1]=U32(run_sz[i+1]);
            },after_copy);
        }
    };
    template<class Done>
    static void expand(Worker& w,PhraseTable* p,Done done) {
        const Size n=p->count,extent=p->extent,alpha=p->alpha;
        const unsigned rounds=n>1?std::min<unsigned>(12,std::bit_width(std::min<Size>(n-1,4094))):0;
        const Size planes=std::max<Size>(1,rounds+1);
        auto& slab=w.team->pages();
        auto* st=w.output.make<ExpandState<Done>>(done);
        st->p=p;st->n=n;st->extent=extent;st->alpha=alpha;st->rounds=rounds;
        st->links=reinterpret_cast<U32*>(slab.data()+p->links);
        st->words=reinterpret_cast<IndexedWord*>(slab.data()+p->words);
        st->starts=reinterpret_cast<U32*>(slab.data()+p->starts);
        st->hints=reinterpret_cast<U32*>(slab.data()+p->hints);
        st->allocate_sizes(slab);
        const Size total_bytes=n<=262144?n*66:n*(100+68*rounds);
        const Size total_ops=n<=262144?n*32:n*(46+22*rounds);
        Demand d{Kernel::Phrases,n,total_bytes,total_ops,n<=UINT32_MAX,
                 n<=262144?Size(1):std::min(ExpandState<Done>::grid_for(w,n,8).groups(),w.team->size())};
        devices().pool.map(w,d,[st](Worker& q,auto ready) {
            st->run_cpu(q,[ready](Worker& r){ready(r);});
        },[st,planes,rounds,n,alpha](Worker& q,Engine e,auto ready) {
            auto& slab=q.team->pages();
            st->scratch.enter(q.output);
            st->allocate_lift(planes);
            auto* plan=q.output.make<PhrasesPlan>();
            for(unsigned m=0;m<7;++m) {
                plan->cfg[m][0]=m;plan->cfg[m][1]=n;plan->cfg[m][2]=0;
                plan->cfg[m][3]=alpha;plan->cfg[m][4]=0;
            }
            auto off=[&](const void* ptr){return byte_offset(slab,ptr);};
            plan->links=off(st->links);plan->words=off(st->words);
            plan->up=off(st->up);plan->col=off(st->col);
            for(unsigned i=0;i<2;++i) {
                plan->dist[i]=off(st->dist.buf[i]);plan->root[i]=off(st->root.buf[i]);
                plan->same[i]=off(st->same.buf[i]);plan->sdist[i]=off(st->sdist.buf[i]);
                plan->edge[i]=off(st->edge.buf[i]);plan->run[i]=off(st->run.buf[i]);
                plan->hold[i]=off(st->hold.buf[i]);
            }
            plan->n=U32(n);plan->rounds=rounds;
            Operation op{Kernel::Phrases,nullptr,0,n};
            op.phrases=plan;op.rows=n;op.engine=e;
            devices().apply(q,{},{},op,[st,ready](Worker& r,const Operation&) {
                map_tiles(r,ExpandState<Done>::grid_for(r,st->n,24),[st](Worker&,Size i) {
                    st->len_sz[i]=Size((st->words[i].term>>12)&4095);
                    st->run_sz[i]=st->run.at(st->rounds)[i];
                    st->hold_sz[i]=st->hold.at(st->rounds)[i];
                },[ready](Worker& t){ready(t);});
            });
        },[st](Worker& r){
            if(st->precomputed) st->finish_indices(r);
            else st->finish_after_core(r);
        });
    }
};

// One square per row of the mesh view. The monotone endpoint index
// bounds each search by 128 phrases even on a literal source. Phrases
// straddling two cuts contribute capacity to both. The emitted palette
// starts can only be fewer after clipping and coalescing equal runs.
inline void index_shape(const Pages& slab,BufferView view,BufferView,Range rows) {
    const auto& a=*tiles::row<IndexedShape>(slab,view,0);
    auto* words=reinterpret_cast<const IndexedWord*>(slab.data()+a.words);
    auto* hints=reinterpret_cast<const U32*>(slab.data()+a.hints);
    auto* prefix=reinterpret_cast<const U32*>(slab.data()+a.starts);
    auto* hits=reinterpret_cast<IndexedHit*>(slab.data()+a.hits);
    auto* counts=reinterpret_cast<U32*>(slab.data()+a.counts);
    auto owner=[&](U32 at) {
        U32 k=at>>IndexedShape::shift,lo=hints[k],hi=hints[k+1];
        while(lo<hi) {
            U32 mid=lo+((hi-lo)>>1);
            if(words[mid].end<=at) lo=mid+1;else hi=mid;
        }
        return lo;
    };
    for(Size j=rows.lo;j<rows.hi;++j) {
        U32 dx=j%a.columns,dy=j/a.columns;
        U32 x=(a.x/side+dx)*side,y=(a.y/side+dy)*side;
        U32 left=std::max(a.x,x),n=std::min(a.right,x+side)-left;
        U32 start=std::max(a.y,y),stop=std::min(a.bottom,y+side);
        auto* item=hits+Size(dx)*(a.bottom-a.y)+start-a.y;
        U32 occupied=0,slots=0;
        for(U32 i=start;i<stop;++i) {
            U32 line=i-a.y;
            if(a.interlace) {
                if(line&1) line=(a.height+1)/2+line/2;
                else if(line&2) line=(a.height+3)/4+line/4;
                else if(line&4) line=(a.height+7)/8+line/8;
                else line/=8;
            }
            U32 begin=line*a.width+(left-a.x);
            U32 first=owner(begin),end=owner(begin+n-1)+1;
            const U32 capacity=std::min(n,prefix[end]-prefix[first]);
            if(!capacity) continue;
            U32 shape=left%side|((n-1)<<5)|((end-first-1)<<10)|((i%side)<<15)|
                      (slots<<20)|(U32(left==a.x)<<31);
            item[occupied++]={first,begin,shape};
            slots+=capacity+3;
        }
        counts[j]=occupied|(slots<<6);
    }
}
inline void index_rows(const Pages& slab,BufferView view,BufferView y,Range rows) {
    const auto& r=*tiles::row<IndexedRows>(slab,view,0);
    auto* words=reinterpret_cast<const IndexedWord*>(slab.data()+r.words);
    const Palette palette{RowPool::source(slab,y)+r.palette,r.colours};
    auto* groups=reinterpret_cast<const IndexedGroup*>(slab.data()+r.groups);
    auto* spans=reinterpret_cast<const SpanIndex*>(slab.data()+r.spans);
    for(Size k=rows.lo;k<rows.hi;++k) {
        const auto span=spans[k>>6];
        const auto& g=groups[span.base+std::popcount(span.ends&((U64(1)<<(k&63))-1))];
        const auto& a=reinterpret_cast<const IndexedHit*>(slab.data()+g.hits)[k-g.base];
        U64 dest=g.output+4*a.offset();
        reinterpret_cast<U64*>(slab.data()+g.offsets)[k-g.base]=dest;
        auto* out=reinterpret_cast<U32*>(slab.data()+dest);
        U32 draw=0,heads=0,count=0,last=256,status=a.line();
        U8 index[side];
        // Visit the homogeneous runs right to left. Merge equal neighbours
        // even when the phrase and the output cut cross in opposite orders.
        for(U32 j=a.count();j;--j) {
            auto word=words[a.first+j-1];
            const U32 origin=word.end-word.size();
            U32 hi=std::min(word.end,a.begin+a.length());
            const U32 lo=std::max(origin,a.begin);
            while(hi>lo) {
                word=select_run(words,word,hi-1-origin);
                const U32 start=origin+word.size()-word.tail(),bottom=std::max(start,lo);
                const U32 colour=word.index(),width=hi-bottom;
                const U32 x=a.left()+bottom-a.begin;
                const U32 bit=1u<<x,end=U32(U64(1)<<(x+width));
                if(colour!=r.alpha) {
                    count+=bottom==start || ((a.shape>>31) && bottom==a.begin);
                    if(colour>=r.colours) status|=1u<<31;
                    draw|=end-bit;
                    if(colour==last) heads&=~end;
                    heads|=bit;
                    index[x]=U8(colour);
                }
                last=colour;
                hi=bottom;
            }
        }
        out[0]=status|(count<<8);out[1]=draw;out[2]=heads;
        if(status>>31) continue;
        out+=3;
        for(auto m=heads;m;m&=m-1) *out++=palette.at(index[std::countr_zero(m)]);
    }
}

inline U32 interlace_row(U32 l,U32 h) {
    const U32 p0=(h+7)/8,p1=p0+(h+3)/8,p2=p1+(h+1)/4;
    if(l<p0) return l*8;
    if(l<p1) return (l-p0)*8+4;
    if(l<p2) return (l-p1)*4+2;
    return (l-p2)*2+1;
}

#if defined(__aarch64__)
inline U32 neon_mask32(uint8x16_t lo,uint8x16_t hi) {
    static constexpr uint8_t s[16]={1,2,4,8,16,32,64,128,1,2,4,8,16,32,64,128};
    const uint8x16_t w=vld1q_u8(s);
    const uint8x16_t p=vpaddq_u8(vandq_u8(lo,w),vandq_u8(hi,w));
    const uint8x16_t q=vpaddq_u8(p,p);
    const uint8x16_t r=vpaddq_u8(q,q);
    U32 m;
    std::memcpy(&m,&r,4);
    return m;
}
#endif

template<class Submit> inline void Frame::expand_present(Worker& w,Submit submit) {
    grammar.enter(w.output);
    auto& slab=w.team->pages();
    const Size extent=Size(width)*height;
    const Size capacity=std::min(extent,8*encoded/(code_bits+1));
    if(!capacity) throw std::invalid_argument("short index plane");
    // Fused L1 streaming LZW -> 32x32 strip decoder with 8-byte inline phrase
    // copies (fast8) and NEON 32-pixel run extraction in flush_row.
    if(encoded<=131072 && start<stop) {
        const U32 lo=x/side,hi=U32(ceil_div(right,side)),cols=hi-lo;
        const U32 clear=1u<<code_bits,eoi=clear+1,min_bits=code_bits+1;
        U16* prefix=grammar.array<U16>(4096);
        U16* plen=grammar.array<U16>(4096);
        U8* suffix=grammar.array<U8>(4096);
        U8* first_tbl=grammar.array<U8>(4096);
        U64* fast8=grammar.array<U64>(4096);
        U8* stack=grammar.array<U8>(4096);
        U8* row_buf=grammar.array<U8>(width+8);
        U32* pal_rgba=zeros<U32>(grammar,256);
        for(U32 i=0;i<colors.count;++i) pal_rgba[i]=colors.at(i);
        for(U32 i=0;i<clear;++i) {
            plen[i]=1;first_tbl[i]=U8(i);fast8[i]=U64(i);
        }
        U64** slots=zeros<U64*>(grammar,Size(stop-start)*cols);
        const U8* blk=static_cast<const U8*>(payload->pointer)+data;
        Size bidx=0,brem=lengths.size()?lengths.data[0]:0;
        U64 bits=0;
        U32 have=0,bits_w=min_bits,bits_mask=(1u<<min_bits)-1,next_grow=std::max(2u,width_change(min_bits,clear)),epoch=0,next=clear+2,prev=4096;
        auto refill=[&]() {
            while(have<bits_w) {
                if(!brem) {
                    if(++bidx>=lengths.size()) return false;
                    brem=lengths.data[bidx];++blk;
                }
                if(brem>=4 && have<=32) {
                    U32 chunk;std::memcpy(&chunk,blk,4);
                    bits|=U64(chunk)<<have;have+=32;blk+=4;brem-=4;
                } else {
                    bits|=U64(*blk++)<<have;have+=8;--brem;
                }
            }
            return true;
        };
        Size emitted=0;
        U64 skip_count=0;
        U32 l=0,rx=0;
#if defined(__aarch64__)
        const bool has_trans=transparent<256;
        const uint8x16_t trans_v=vdupq_n_u8(U8(has_trans?transparent:0));
#endif
        auto flush_row=[&]() {
            const U32 py=y+(interlaced?interlace_row(l,height):l);
            ++l;rx=0;
            if(py>=bottom) {
                if(transparent<256) {
                    U32 k=0;
#if defined(__aarch64__)
                    for(;k+16<=width;k+=16) {
                        uint8x16_t v=vld1q_u8(row_buf+k);
                        skip_count+=vaddvq_u8(vshrq_n_u8(vceqq_u8(v,trans_v),7));
                    }
#endif
                    for(;k<width;++k) skip_count+=row_buf[k]==transparent;
                }
                return;
            }
            const U32 sr=py/side,sy=py&31;
            const U32 rem_left=x&31,rem_right=right&31;
            (void)rem_left;(void)rem_right;
            for(U32 col=lo;col<hi;++col) {
                const U32 px0=std::max(x,col*side)-x;
                const U32 px1=std::min(right,(col+1)*side)-x;
                const U32 span=px1-px0;
                const U32 x0=std::max(x,col*side)&31;
                U32 draw=0,heads=0,pal_n=0,row_runs=0,pal[32];
#if defined(__aarch64__)
                if(span==32) {
                    const uint8x16_t lo16=vld1q_u8(row_buf+px0);
                    const uint8x16_t hi16=vld1q_u8(row_buf+px0+16);
                    if(has_trans) {
                        draw=~neon_mask32(vceqq_u8(lo16,trans_v),vceqq_u8(hi16,trans_v));
                        skip_count+=32-std::popcount(draw);
                        if(!draw) continue;
                    } else draw=~0u;
                    const uint8x16_t plo=vextq_u8(lo16,lo16,15);
                    const uint8x16_t phi=vextq_u8(lo16,hi16,15);
                    const U32 eq=neon_mask32(vceqq_u8(lo16,plo),vceqq_u8(hi16,phi))&~1u;
                    heads=draw&~eq;
                    row_runs=U32(std::popcount(heads));
                    for(U32 m=heads;m;m&=m-1) {
                        const U32 rgba=pal_rgba[row_buf[px0+std::countr_zero(m)]];
                        if(!rgba) throw std::invalid_argument("absent indexed colour");
                        pal[pal_n++]=rgba;
                    }
                } else
#endif
                {
                    U32 last=256;
                    for(U32 k=px0;k<px1;++k) {
                        const U32 c=row_buf[k];
                        if(c==transparent) {++skip_count;last=c;continue;}
                        const U32 rgba=pal_rgba[c];
                        if(!rgba) throw std::invalid_argument("absent indexed colour");
                        const U32 bit=1u<<(x0+(k-px0));
                        draw|=bit;
                        if(c!=last) {heads|=bit;pal[pal_n++]=rgba;++row_runs;}
                        last=c;
                    }
                    if(!draw) continue;
                }
                auto* p=activate(w,col,sr);
                const Size sidx=Size(sr-start)*cols+(col-lo);
                if(!slots[sidx]) slots[sidx]=zeros<U64>(grammar,32);
                auto* rec=p->owner->pages.array<U32>(2+pal_n);
                rec[0]=draw;rec[1]=heads;
                for(U32 k=0;k<pal_n;++k) rec[2+k]=pal[k];
                slots[sidx][sy]=byte_offset(slab,rec);
                p->counts.rows|=1u<<sy;
                p->counts.sites+=std::popcount(draw);
                p->counts.runs+=row_runs;
            }
            if(transparent<256 && right<x+width) {
                for(U32 k=right-x;k<width;++k) skip_count+=row_buf[k]==transparent;
            }
        };
        while(emitted<extent) {
            if(have<bits_w && !refill()) break;
            const U32 sym=U32(bits)&bits_mask;
            bits>>=bits_w;have-=bits_w;
            if(sym==clear) {
                bits_w=min_bits;bits_mask=(1u<<min_bits)-1;
                next_grow=std::max(2u,width_change(min_bits,clear));
                epoch=0;next=clear+2;prev=4096;continue;
            }
            if(sym==eoi || sym>=clear+2+epoch) break;
            if(sym<clear) {
                if(prev<4096 && next<4096) {
                    const U16 pl=plen[prev];
                    prefix[next]=U16(prev);suffix[next]=U8(sym);
                    first_tbl[next]=first_tbl[prev];plen[next]=U16(pl+1);
                    if(pl<8) fast8[next]=fast8[prev]|(U64(sym)<<(pl*8));
                    ++next;
                }
                prev=sym;
                row_buf[rx++]=U8(sym);++emitted;
                if(rx==width) flush_row();
            } else {
                if(prev>=4096 || sym>next || sym>=4096) break;
                const U8 fb=sym==next?first_tbl[prev]:first_tbl[sym];
                if(next<4096) {
                    const U16 pl=plen[prev];
                    prefix[next]=U16(prev);suffix[next]=fb;
                    first_tbl[next]=first_tbl[prev];plen[next]=U16(pl+1);
                    if(pl<8) fast8[next]=fast8[prev]|(U64(fb)<<(pl*8));
                    ++next;
                }
                prev=sym;
                const U32 n=plen[sym];
                if(rx+n<=width) {
                    if(n<=8) {
                        std::memcpy(row_buf+rx,&fast8[sym],8);
                    } else {
                        U8* dst=row_buf+rx+n;
                        U32 c=sym;
                        while(plen[c]>8) {*--dst=suffix[c];c=prefix[c];}
                        std::memcpy(row_buf+rx,&fast8[c],8);
                    }
                    rx+=n;emitted+=n;
                    if(rx==width) flush_row();
                } else {
                    U32 sp=0,c=sym;
                    while(c>=clear && sp<4096) {stack[sp++]=suffix[c];c=prefix[c];}
                    stack[sp++]=U8(c);
                    while(sp && emitted<extent) {
                        row_buf[rx++]=stack[--sp];++emitted;
                        if(rx==width) flush_row();
                    }
                }
            }
            if(++epoch>=next_grow && bits_w<12) {
                ++bits_w;bits_mask=(1u<<bits_w)-1;
                next_grow=width_change(bits_w,clear);
            }
        }
        if(emitted<extent) throw std::invalid_argument("short index plane");
        skipped=skip_count;
        if(dispose==2) for(U32 j=start;j<stop;++j)
            for(U32 i=lo;i<hi;++i) activate(w,i,j);
        for(U32 j=start;j<stop;++j) {
            auto& s=slices[j-start];
            if(s.lookup) {
                for(U32 i=0;i<cols;++i) if(auto* p=s.lookup[i]) {
                    const Size k=std::popcount(p->counts.rows);
                    if(k) {
                        p->offsets=s.pages.array<U64>(k);
                        const auto* sl=slots[Size(j-start)*cols+i];
                        U32 out=0;
                        for(auto m=p->counts.rows;m;m&=m-1) p->offsets[out++]=sl[std::countr_zero(m)];
                        runs+=p->counts.runs;
                    } else if(dispose!=2) {s.lookup[i]=nullptr;--s.readers;}
                }
                if(!s.readers) s.pages.retire(w.output);
            }
            for(U32 i=lo;i<hi;++i) submit(w,i,j,s.lookup?s.lookup[i-lo]:nullptr);
        }
        grammar.retire(w.output);
        return;
    }
    auto links=byte_offset(slab,grammar.array<U32>(capacity));
    auto* packet=grammar.make<CodeWindow>(byte_offset(slab,lengths.data),data,links,
        lengths.size(),code_bits+1,code_bits+1,0u,0u,U32(capacity),0u,0u,0u);
    read(w,packet,submit);
}
template<class Submit> inline void Frame::read(Worker& w,CodeWindow* packet,Submit submit) {
    const Size n=std::min<Size>(32,packet->blocks),bytes=std::min<Size>(255*n,encoded);
    RowPool::offer_tiled(w,Kernel::ReadCodes,Phrases::codes,packet,1,n,bytes+sizeof(CodeWindow),bytes*14,
        [this,packet,submit](Worker& q){
            if(packet->blocks) read(q,packet,submit);
            else map(q,*packet,submit);
        },payload);
}
template<class Submit> inline void Frame::map(Worker& w,const CodeWindow& pkt,Submit submit) {
    auto& slab=w.team->pages();
    const Size n=pkt.head,extent=Size(width)*height;
    if(!n) throw std::invalid_argument("short index plane");
    grammar.enter(w.output);
    auto* p=grammar.make<PhraseTable>();
    p->links=pkt.links;p->count=U32(n);p->alpha=transparent;p->extent=U32(extent);
    p->words=byte_offset(slab,grammar.array<IndexedWord>(n));
    p->starts=byte_offset(slab,grammar.array<U32>(n+1));
    p->hints=byte_offset(slab,grammar.array<U32>(ceil_div(extent,1<<IndexedShape::shift)+1));
    Phrases::expand(w,p,[this,p,submit](Worker& q) {
        if(!p->used) throw std::invalid_argument("short index plane");
        skipped=p->skipped;
        project(q,*p,submit);
    });
}
template<class Submit> inline void Frame::project(Worker& w,const PhraseTable& p,Submit submit) {
    grammar.enter(w.output);
    auto& mem=w.team->pages();
    if(start==stop) {grammar.retire(w.output);return;}
    const U32 lo=x/side,hi=U32(ceil_div(right,side)),columns=hi-lo;
    const Size squares=Size(columns)*(stop-start),bound=Size(columns)*(bottom-y);
    auto& slab=mem;
    const auto tape=p.words;
    const U64 palette=colors.base?U64(colors.base-static_cast<const U8*>(payload->pointer)):0;
    auto publish=[this,submit,lo,hi](Worker& q) {
        for(U32 j=start;j<stop;++j) {
            auto& s=slices[j-start];
            if(s.lookup) {
                for(U32 i=0;i<hi-lo;++i) if(auto* p=s.lookup[i]) {
                    if(p->counts.invalid) throw std::invalid_argument("absent indexed colour");
                    runs+=p->counts.runs;
                    if(!p->counts.rows && dispose!=2) {s.lookup[i]=nullptr;--s.readers;}
                }
                if(!s.readers) s.pages.retire(q.output);
            }
            for(U32 i=lo;i<hi;++i) submit(q,i,j,s.lookup?s.lookup[i-lo]:nullptr);
        }
        grammar.retire(q.output);
    };
    if(!p.active) {
        if(dispose==2) for(U32 j=start;j<stop;++j)
            for(U32 i=lo;i<hi;++i) activate(w,i,j);
        publish(w);
        return;
    }
    auto* hits=grammar.array<IndexedHit>(bound);
    auto* counts=grammar.array<U32>(squares);
    auto* shape=grammar.make<IndexedShape>(tape,p.hints,p.starts,
        byte_offset(slab,hits),byte_offset(slab,counts),width,height,x,y,right,bottom,columns,U32(interlaced));
    RowPool::offer_broadcast(w,Kernel::IndexShape,index_shape,shape,squares,bound,36*bound+4*squares,44*bound,
      [=,this](Worker& q) {
        grammar.enter(q.output);
        auto& pages=q.team->pages();
        auto* groups=grammar.array<IndexedGroup>(squares);
        auto* rows=grammar.array<RowProjection>(squares);
        SpanDirectory index(grammar,bound);
        Size addresses=0,occupied=0,work=0;
        // Only square ownership crosses the allocator boundary. All
        // row addresses inside the allocation are the tile's own ranks.
        for(U32 j=start;j<stop;++j) {
            const U32 top=std::max(y,j*side);
            for(U32 i=lo;i<hi;++i) {
                U32 shape=counts[Size(j-start)*columns+i-lo];
                const U32 count=shape&63;
                if(!count && dispose!=2) continue;
                auto* p=activate(q,i,j);
                if(!count) continue;
                auto& a=p->owner->pages;
                auto* out=a.array<U32>(shape>>6);
                p->offsets=a.array<U64>(count);
                auto* first=hits+Size(i-lo)*(bottom-y)+(top-y);
                const auto offsets=byte_offset(pages,p->offsets);
                groups[occupied]={byte_offset(pages,first),byte_offset(pages,out),offsets,addresses};
                rows[occupied++]={offsets,byte_offset(pages,&p->counts),count,0};
                work+=count*(std::min(right,(i+1)*side)-std::max(x,i*side));
                addresses+=count;
                index.end(addresses);
            }
        }
        if(!addresses) {publish(q);return;}
        auto* batch=grammar.make<IndexedRows>(tape,palette,byte_offset(pages,groups),
                                              byte_offset(pages,index.data),transparent,colors.count);
        RowPool::offer_broadcast(q,Kernel::IndexRuns,index_rows,batch,addresses,work,
            addresses*(sizeof(IndexedHit)+8)+occupied*sizeof(IndexedGroup)+work*sizeof(U32),work*12,
            [=](Worker& r){project_rows<false>(r,rows,occupied,addresses,publish);},payload);
      });
}

// Endomorphisms on sparse displayed and carried patches. The same
// temporal product applies to descriptors and promoted low assignments.

using Low=LowPoint;
struct Claim {
    U32 tick,rows;
    Paint* paint;
    U64 index;
    U32 low_bytes,dispose;
    Size live_bytes() const {
        if(!paint) return sizeof(Claim)+low_bytes;
        auto clear=dispose==2;
        auto cells=clear?side*side:paint->counts.sites;
        return sizeof(Claim)+sizeof(U32)*cells;
    }
};
struct Claims {
    Claim* data;
    Size size;
    static void project_carries(const Pages& s,BufferView x,BufferView,Range rows) {
        const auto& a=*tiles::row<CarryMap>(s,x,0);
        auto* source=reinterpret_cast<Claim*>(s.data()+a.input);
        auto* target=reinterpret_cast<Claim*>(s.data()+(a.output&~U64(1)));
        auto* offsets=reinterpret_cast<Size*>(s.data()+a.offsets);
        for(Size j=rows.lo;j<rows.hi;++j) {
            Size lo=j*32,hi=std::min<Size>(a.count,lo+32);
            Size rank=a.output && a.count>32?offsets[j]:0;
            for(Size i=lo;i<hi;++i) {
                const auto& claim=source[i];
                auto next=i+1<a.count?source[i+1].tick:a.clocks;
                auto inserted=insert_carry(claim.dispose,claim.tick,next);
                if(a.output) {
                    target[i+rank]=claim;
                    if(inserted) target[i+rank+1]={claim.tick+1,0,nullptr,0,0,0};
                }
                rank+=inserted;
            }
            if(!a.output || a.count<=32) offsets[j]=rank;
        }
    }
    // Only ranks of present facts participate. Temporary assignments
    // create one carry in a genuine gap, regardless of the gap's length.
    static void indexed(Worker& w,Arena& a,Arena& retained,Paint* list,U32 clocks,To<Claims> out) {
        Size n=0,possible=0;
        for(auto* p=list;p;p=p->neighbour) {
            ++n;
            possible+=insert_carry(p->source->dispose,p->source->tick,clocks);
        }
        possible=std::min(possible,clocks-n);
        const U32 bits=std::bit_width(clocks-1);
        // A radix pass exchanges two views. Retain exactly the final
        // one when disposal leaves the stream unchanged.
        const bool odd=n>1 && (ceil_div(bits,DigitRun::depth)&1);
        auto* x=(possible || odd?a:retained).array<Claim>(n);
        Size j=0;
        for(auto* p=list;p;p=p->neighbour)
            x[j++]={p->source->tick,p->counts.rows,p,byte_offset(*a.backing(),p->offsets),0,p->source->dispose};
        Order::by_key(w,a,x,n,bits,[=,&a,&retained](Worker& q,Claim* ordered) {
            if(!possible) {out(q,{ordered,n});return;}
            a.enter(q.output);
            const auto& s=q.team->pages();
            const Size groups=ceil_div(n,32);
            auto* offsets=a.array<Size>(groups+1);
            auto* m=a.make<CarryMap>(byte_offset(s,ordered),U64(0),byte_offset(s,offsets),U32(n),clocks);
            auto place=[=,&retained](Worker& u,Size gaps) {
                retained.enter(u.output);
                auto* claims=retained.array<Claim>(n+gaps);
                m->output=byte_offset(u.team->pages(),claims)|1;
                RowPool::offer_broadcast(u,Kernel::Carry,project_carries,m,groups,n,
                    (2*n+gaps)*sizeof(Claim)+8*groups,8*n,[=](Worker& t){
                        out(t,{claims,n+(groups==1?offsets[0]:gaps)});
                    });
            };
            if(groups==1) {place(q,possible);return;}
            RowPool::offer_broadcast(q,Kernel::Carry,project_carries,m,groups,n,8*n+8*groups,6*n,
                [=](Worker& t){tiles::ranks(t,groups,offsets,place);});
        },odd && !possible?&retained:nullptr);
    }
    // Row and clock starts come from the same stable rank query used
    // for coefficient records. Each clock owns at most 32 spatial rows.
    static void bind(const Pages& p,BufferView x,BufferView,Range rows) {
        const auto& m=*tiles::row<ClaimRows>(p,x,0);
        auto address=[&](U64 off){return p.data()+off;};
        auto* lows=reinterpret_cast<const Low*>(address(m.points));
        auto* first=reinterpret_cast<const Size*>(address(m.lines));
        auto* time=reinterpret_cast<const Size*>(address(m.time));
        auto* index=reinterpret_cast<U64*>(address(m.index));
        auto* targets=reinterpret_cast<RowProjection*>(address(m.maps));
        auto* claims=reinterpret_cast<Claim*>(address(m.claims));
        for(Size i=rows.lo;i<rows.hi;++i) {
            const Size lo=time[i],hi=time[i+1];
            U32 mask=0;
            for(Size k=lo;k<hi;++k) {
                const Size j=first[k];
                targets[k]={m.points+j*sizeof(Low),m.words+4*(j+2*k),U32(first[k+1]-j),0};
                mask|=1u<<(lows[j].site>>5);
            }
            for(Size k=lo;k<hi;++k) {
                U32 y=lows[first[k]].site>>5;
                index[lo+std::popcount(mask&((1u<<y)-1))]=targets[k].destination;
            }
            claims[i]={lows[first[lo]].tick,mask,nullptr,m.index+8*lo,U32(sizeof(Low)*(first[hi]-first[lo])),0};
        }
    }
    static void inherited(Worker& w,Arena& a,Arena& retained,Low* lows,Size n,To<Claims> ready) {
        if(!n) {ready(w,{});return;}
        Records::boundaries(w,a,lows,n,nullptr,[=,&a,&retained](Worker& q,Size* first,Size lines){
            a.enter(q.output);
            Records::boundaries(q,a,lows,lines,first,[=,&a,&retained](Worker& r,Size* time,Size ticks) {
                a.enter(r.output);
                const auto& s=r.team->pages();
                retained.enter(r.output);
                auto* claims=retained.array<Claim>(ticks);
                auto* maps=a.array<RowProjection>(lines);
                auto* m=a.make<ClaimRows>(byte_offset(s,lows),byte_offset(s,first),byte_offset(s,time),
                    byte_offset(s,claims),byte_offset(s,a.array<U64>(lines)),
                    byte_offset(s,a.array<U32>(n+lines*2)),byte_offset(s,maps));
                RowPool::offer_broadcast(r,Kernel::ClaimRows,bind,m,ticks,lines,lines*(sizeof(RowProjection)+28)+48*ticks,
                    12*lines,[=](Worker& u){
                        project_rows<true>(u,maps,lines,n,[=](Worker& v){ready(v,{claims,ticks});});
                    });
            });
        });
    }
};

struct Patch {
    using Row=PatchRow;
    Row row[side];
    static void overlay(const Pages& slab,BufferView view,BufferView) {
        const auto& a=*tiles::row<BlendMap>(slab,view,0);
        auto* base=slab.data();
        auto load=[&](U64 x)->Row& {return *reinterpret_cast<Row*>(base+x);};
        const auto l=load(a.earlier),r=load(a.later);
        auto& out=load(a.result);
        // A later assignment occludes all interior cuts in the
        // earlier run. At its end the earlier run can resume.
        out.mask=l.mask|r.mask;
        out.starts=r.starts|((l.starts|(r.mask<<1))&l.mask&~r.mask);
        auto* dest=reinterpret_cast<U32*>(base+out.colour);
        for(auto m=out.starts;m;m&=m-1) {
            const auto b=m&-m;
            *dest++=(r.mask&b?r:l).read(base,b,0);
        }
    }
};
struct Interval {
    Patch *shown=nullptr,*carry=nullptr;
    bool present=false;
};
struct ComposeInterval {
    template<class Publish>
    void operator()(Worker& w,Arena& a,Interval left,Interval right,Publish publish) const {
        if(!left.present || !right.present) {publish(w,left.present?left:right);return;}
        auto* prior=left.carry;
        if(!prior) {publish(w,right);return;}
        auto& slab=w.team->pages();
        auto offset=[&](auto* p){return byte_offset(slab,p);};
        Size n=0,work=0;
        auto* maps=a.array<BlendMap>(right.shown==right.carry?side:2*side);
        auto merge=[&](Patch* patch) {
            if(!patch || patch==prior) return prior;
            auto* out=a.array<Patch>(1);
            for(U32 y=0;y<side;++y) {
                auto &l=prior->row[y],&r=patch->row[y],&d=out->row[y];
                if(!r.mask) {d=l;continue;}
                if(!(l.mask&~r.mask)) {d=r;continue;}
                const auto capacity=std::popcount(l.starts|r.starts|((r.mask<<1)&l.mask));
                d.colour=offset(a.array<U32>(capacity));
                maps[n++]={offset(&l),offset(&r),offset(&d)};
                work+=capacity;
            }
            return out;
        };
        auto* show=merge(right.shown);
        auto* pass=right.shown==right.carry?show:merge(right.carry);
        auto send=[=](Worker& q){publish(q,Interval{show,pass,true});};
        if(!n) {send(w);return;}
        RowPool::offer_tiled(w,Kernel::Overlay,Patch::overlay,maps,n,work,n*(sizeof(BlendMap)+48)+work*8,work*10,send);
    }
};

struct Timeline {
    U64 mask;
    // The inherited value is rank zero. Later entries exist only at
    // active ranks. The two endpoints differ by a single membership bit.
    U64 offset;
    U32* data(const Pages& slab) const {return reinterpret_cast<U32*>(slab.data()+offset);}
    U32 initial(const Pages& slab) const {return *data(slab);}
    std::pair<U32,U32> pair(const Pages& slab,U64 bit) const {
        const auto i=std::popcount(mask&(bit-1));
        const auto* p=data(slab);
        return {p[i],p[i+bool(mask&bit)]};
    }
};
// A run is an assertion about identical operands, established by the
// producer's start/end events. Membership never depends on equality of
// projected coefficients. One timeline serves every column in the run.
struct Plane {
    BandRow band[side];
    Timeline* rows[side];
    void reset() {std::fill_n(band,side,BandRow{});}
    U32* reserve(Arena& a,U32 y,U32 pieces,U32 changes) {
        const U32 n=std::popcount(pieces);
        auto* mem=a.get(n*sizeof(Timeline)+(n+changes)*sizeof(U32),alignof(Timeline));
        auto* line=::new(mem) Timeline[n];
        rows[y]=line;
        return ::new(line+n) U32[n+changes];
    }
};

// A panel contains at most the number of bits in a register. Its local
// scan is a bit predecessor operation. There is no time recurrence.
struct Panel {
    // The two 32-bit rows are already the complete spatial assertions
    // of one time step. A query extracts a column in time only for an
    // occupied representative. There is no dense scan over the row.
    using Step=StepBits;
    struct Strip {
        Step* step;
        U64* runs;
        StripMask mask;
        TimeBits* temporal=nullptr;
    };
    struct Site {
        U64 draw,clear;
        const U64* runs;
        const Byte* base;
        U32 through;
        U32 literal(U64 bit) const {
            const auto* p=reinterpret_cast<const U32*>(base+runs[std::countr_zero(bit)]);
            return p[std::popcount(p[0]&through)];
        }
    };
    Arena pages;
    std::span<const Claim> events;
    Strip* row[side];
    U32 background[64];
    U64 keep=0,restore=0,independent=0;
    U64 painted=0,restored=0;

    // Bind time records by rank. An unoccupied strip has no Step,
    // no offsets and no temporal incidence, even inside a large square.
    static void bind_strip(const Pages& slab,BufferView view,BufferView) {
        const auto& a=*tiles::row<StripMap>(slab,view,0);
        auto* base=slab.data();
        auto* epochs=reinterpret_cast<const Epoch*>(base+a.events);
        auto* steps=reinterpret_cast<Step*>(base+a.steps);
        auto* runs=reinterpret_cast<U64*>(base+a.runs);
        U32 active=0,cuts=0;
        for(U32 i=0;i<a.count;++i) {
            const auto e=epochs[i];
            const U32 clear=e.discard&a.bit?e.clear:0;
            U32 draw=0;
            if(e.rows&a.bit) {
                const auto* offsets=reinterpret_cast<const U64*>(base+e.index);
                auto off=offsets[std::popcount(e.rows&(a.bit-1))];
                const auto* row=reinterpret_cast<const U32*>(base+off);
                draw=row[0];cuts|=row[1];
                runs[i]=off+4;
            }
            active|=clear|draw;
            cuts|=((draw<<1)&~draw)|(clear^(clear<<1));
            steps[i]={draw,clear};
        }
        *reinterpret_cast<StripMask*>(base+a.summary)={active,cuts};
    }
    template<class Done> void bind(Worker& w,Owner owner,const Geometry& g,U32 bg,Done done) {
        auto& slab=w.team->pages();
        auto* epochs=pages.array<Epoch>(events.size());
        U32 occupied=0;
        for(Size t=0;t<events.size();++t) {
            const auto& e=events[t];
            const auto bit=U64(1)<<t;
            if(g.isolated(e.tick)) independent|=bit;
            auto& epoch=epochs[t];
            epoch={e.index,e.rows,0,0,0};
            if(auto* p=e.paint) {
                auto* f=p->source;
                painted+=p->counts.sites;
                if(f->dispose==2) {
                    U32 lo=std::max(owner.top(),f->y)-owner.top();
                    U32 hi=std::min(owner.top()+side,f->bottom)-owner.top();
                    U32 l=std::max(owner.left(),f->x)-owner.left();
                    U32 r=std::min(owner.left()+side,f->right)-owner.left();
                    background[t]=f->outside(bg);
                    epoch.discard=U32((U64(1)<<hi)-(U64(1)<<lo));
                    epoch.clear=U32((U64(1)<<r)-(U64(1)<<l));
                    restored+=(hi-lo)*(r-l);
                } else if(f->dispose==3) {restore|=bit;restored+=p->counts.sites;}
                else keep|=bit;
            } else keep|=bit;
            occupied|=epoch.rows|epoch.discard;
        }
        std::fill_n(row,side,nullptr);
        if(!occupied) {done(w);return;}
        const Size n=std::popcount(occupied),lanes=n*events.size();
        auto* mem=pages.get(n*sizeof(Strip)+lanes*(sizeof(Step)+sizeof(U64)),alignof(Strip));
        auto* stripe=::new(mem) Strip[n];
        auto* steps=::new(stripe+n) Step[lanes];
        auto* runs=::new(steps+lanes) U64[lanes];
        auto* maps=pages.array<StripMap>(n);
        Size k=0;
        for(auto m=occupied;m;m&=m-1) {
            auto y=std::countr_zero(m);
            row[y]=stripe;
            *stripe={steps,runs,{}};
            maps[k]={byte_offset(slab,epochs),byte_offset(slab,steps),byte_offset(slab,runs),
                       byte_offset(slab,&stripe->mask),m&-m,Slot16(events.size()),Slot16(k)};
            ++k;++stripe;steps+=events.size();runs+=events.size();
        }
        RowPool::offer_tiled(w,Kernel::Bind,bind_strip,maps,n,lanes,
            n*(sizeof(StripMap)+8)+lanes*(sizeof(Epoch)+16+sizeof(Step)+sizeof(U64)),12*lanes,done,nullptr,2*events.size());
    }
    // Each set bit names one change in one column. The physical output
    // contains only representatives. Refinements of an inherited run
    // recover the same column by predecessor rank at either input cut.
    static void transpose(const Pages& slab,BufferView view,BufferView) {
        auto a=*tiles::row<Incidence>(slab,view,0);
        auto* domain=reinterpret_cast<const Step*>(slab.data()+a.step);
        auto* out=reinterpret_cast<TimeBits*>(slab.data()+a.output);
        U32 next=0;
        for(auto m=a.starts;m;m&=m-1) {
            const auto i=std::countr_zero(m);
            out[next++]={(domain[0].draw>>i)&1u,(domain[0].clear>>i)&1u};
        }
        for(U32 j=1;j<a.count;++j) {
            const auto b=U64(1)<<j;
            for(auto m=domain[j].draw&a.starts;m;m&=m-1)
                out[std::popcount(a.starts&((m&-m)-1))].draw|=b;
            for(auto m=domain[j].clear&a.starts;m;m&=m-1)
                out[std::popcount(a.starts&((m&-m)-1))].clear|=b;
        }
    }
    U32 changes(U32 y,U32 pieces) const {
        auto* s=row[y];
        if(!s) return 0;
        U32 amount=0;
        for(Size j=0;j<events.size();++j) {
            const auto [a,b]=s->step[j];
            amount+=std::popcount(a&pieces);
            if(j+1<events.size()) amount+=std::popcount(pieces&(b|((restore>>j)&1?a:0)));
        }
        return amount;
    }
    static U64 top(U64 m) {return std::bit_floor(m);}
    void release_inputs(Worker& w) const {
        for(auto& e:events) if(e.paint) {
            auto* s=e.paint->owner;
            w.arrived(s->readers,[s](Worker& r){s->pages.retire(r.output);});
        }
    }
    template<class Send> void summarize(Worker& w,Owner owner,const Geometry& g,U32 bg,bool successor,Send send) {
        pages.enter(w.output);
        bind(w,owner,g,bg,[this,successor,send](Worker& q){
            pages.enter(q.output);
            project(q,successor,send);
        });
    }
    template<class Send> void project(Worker& w,bool successor,Send send) {
        auto ready=[this,successor,send](Worker& r) {
            pages.enter(r.output);
            conclude(r,successor,send);
        };
        U32 n=0;
        if(events.size()>1) for(auto* p:row) n+=p && p->mask.occupied;
        // One time step already *is* the temporal address bit. It has no
        // inner dimension to contract or additional incidence data to own.
        if(!n) {ready(w);return;}
        auto& slab=w.team->pages();
        auto* tasks=pages.array<Incidence>(n);
        Size work=0,i=0;
        const auto width=ceil_div(events.size(),8);
        for(auto* p:row) if(p && p->mask.occupied) {
            const auto starts=p->mask.boundary&p->mask.occupied;
            const auto k=std::popcount(starts);
            p->temporal=pages.array<TimeBits>(k);
            tasks[i++]={byte_offset(slab,p->step),byte_offset(slab,p->temporal),starts,U16(events.size()),U16(work*width)};
            work+=k;
        }
        const Size bytes=n*(sizeof(Incidence)+events.size()*sizeof(Step))+work*sizeof(TimeBits);
        const auto lanes=work*events.size();
        RowPool::offer_tiled(w,Kernel::Incidence,transpose,tasks,n,lanes,bytes,4*lanes,ready,nullptr,work*width);
    }
    static Site event_site(const TimeView& a,const Byte* base,U32 pos) {
        const U32 through=pos|(pos-1);
        TimeBits bits{};
        if(pos&a.occupied) {
            if(a.count>1) {
                const auto* times=reinterpret_cast<const TimeBits*>(base+a.times);
                bits=times[std::popcount(a.boundary&through)-1];
            } else {
                const auto x=std::countr_zero(pos);
                const auto& step=*reinterpret_cast<const Step*>(base+a.times);
                bits={(step.draw>>x)&1u,(step.clear>>x)&1u};
            }
        }
        return {bits.draw,bits.clear,reinterpret_cast<const U64*>(base+a.runs),base,through};
    }
    static void endpoint(const Pages& slab,BufferView view,BufferView) {
        const auto& item=*tiles::row<EndpointMap>(slab,view,0);
        const auto& a=item.view;
        auto* base=slab.data();
        const auto* bg=reinterpret_cast<const U32*>(base+a.background);
        const auto final=U64(1)<<(a.count-1);
        auto write=[&](U64 off,U32 pos,U32 span,U32 value) {
            auto& o=*reinterpret_cast<PatchRow*>(base+off);
            reinterpret_cast<U32*>(base+o.colour)[std::popcount(o.starts)]=value;
            o.mask|=span;o.starts|=pos;
        };
        for(auto m=a.pieces;m;m&=m-1) {
            const U32 b=m&-m,next=a.cuts&-(b<<1),span=(next&-next)-b;
            auto s=event_site(a,base,b);
            auto assigned=(s.draw&a.keep)|s.clear;
            auto value=[&](U64 bit) {return s.clear&bit?bg[std::countr_zero(bit)]:s.literal(bit);};
            if(auto last=top(assigned)) write(item.carry,b,span,value(last));
            if(!item.shown) continue;
            if(s.draw&final) write(item.shown,b,span,s.literal(final));
            else if(auto prev=top(assigned&(final-1))) write(item.shown,b,span,value(prev));
        }
    }
    template<class Send> void conclude(Worker& w,bool successor,Send send) {
        // An exclusive prefix has no consumer of the terminal patch.
        if(!successor) {send(w,Interval{});return;}
        auto& slab=w.team->pages();
        auto offset=[&](auto* p){return byte_offset(slab,p);};
        auto* end=pages.make<Patch>();
        const bool keeps=(keep>>(events.size()-1))&1;
        auto* visible=keeps?end:pages.make<Patch>();
        auto* maps=pages.array<EndpointMap>(side);
        Size n=0,work=0;
        for(U32 y=0;y<side;++y) if(auto* s=row[y]) {
            const auto occupied=s->mask.occupied,cuts=s->mask.boundary,pieces=occupied&cuts;
            if(!pieces) continue;
            const auto k=std::popcount(pieces);
            end->row[y].colour=offset(pages.array<U32>(k));
            if(!keeps) visible->row[y].colour=offset(pages.array<U32>(k));
            maps[n++]={{occupied,pieces,pieces,cuts,s->temporal?offset(s->temporal):offset(s->step),
                offset(s->runs),offset(background),keep,restore,0,U32(events.size())},
                offset(&end->row[y]),keeps?0:offset(&visible->row[y])};
            work+=k;
        }
        auto done=[=](Worker& q){send(q,Interval{visible,end,true});};
        if(!n) {done(w);return;}
        const Size bytes=sizeof(EndpointMap)*n+40*work;
        if(bytes<=hardware().l1) {
            for(Size i=0;i<n;++i) endpoint(slab,borrow(slab,maps+i,1,sizeof(EndpointMap)/8,8),{});
            done(w);return;
        }
        RowPool::offer_tiled(w,Kernel::Endpoint,endpoint,maps,n,work,bytes,work*20,done);
    }
    static void emit_row(const Pages& slab,BufferView view,BufferView) {
        const auto& a=*tiles::row<TimelineMap>(slab,view,0);
        auto* base=slab.data();
        auto u32=[&](U64 off){return reinterpret_cast<U32*>(base+off);};
        auto* lines=reinterpret_cast<Timeline*>(base+a.heads);
        const Patch::Row shown{a.shown,a.visible,a.initial},pass{a.pass,a.carried,a.carry};
        const auto valid=UINT64_MAX>>(64-a.count);
        const auto* bg=u32(a.background);
        U64 offset=a.values;
        U32 active=0,starts=0,footprint=0,ln=0;
        U64 instants=0;
        for(U32 m=a.pieces;m;m&=m-1) {
            const U32 pos=m&-m;
            const auto s=event_site(a,base,pos);
            const U32 initial=shown.read(base,pos,a.seed),carry=pass.read(base,pos,a.seed);
            const U64 candidates=change_times(s.draw,s.clear,a.restore,U64(initial!=carry),U64(valid));
            const U64 assigned=(s.draw&a.keep)|s.clear;
            auto* values=u32(offset);
            values[0]=initial;
            U64 mask=0;
            U32 adjacent=initial,k=0;
            for(U64 live=candidates;live;live&=live-1) {
                const auto t=live&-live;
                const auto prev=top(assigned&(t-1));
                const U32 b=(s.draw&t)?s.literal(t):!prev?carry:
                      (s.clear&prev)?bg[std::countr_zero(prev)]:s.literal(prev);
                if(adjacent!=b) {mask|=t;values[++k]=b;}
                adjacent=b;
            }
            if(mask || initial!=a.seed) {
                const U32 next=a.cuts&-(pos<<1);
                lines[ln++]={mask,offset};
                const U32 span=(next&-next)-pos;
                active|=span;starts|=pos;instants|=mask;
                footprint+=U32(std::popcount(span))*k;
            }
            offset+=(1+std::popcount(candidates))*sizeof(U32);
        }
        *reinterpret_cast<BandRow*>(base+a.receipt)={active,starts,instants,footprint,0};
    }
    template<class Done>
    void expand(Worker& w,Arena& scratch,Plane& plane,Interval prefix,U32 seed,Done done) const {
        auto& slab=w.team->pages();
        auto offset=[&](const void* p){return p?byte_offset(slab,p):U64(0);};
        plane.reset();
        U32 rows=0;
        for(U32 y=0;y<side;++y)
            rows+=bool((row[y] && row[y]->mask.occupied) || (prefix.shown && prefix.shown->row[y].mask)
                     || (prefix.carry && prefix.carry->row[y].mask));
        if(!rows) {done(w);return;}
        auto* maps=scratch.array<TimelineMap>(rows);
        Size work=0,n=0;
        for(U32 y=0;y<side;++y) {
            auto shown=prefix.shown?prefix.shown->row[y]:Patch::Row{};
            auto pass=prefix.carry?prefix.carry->row[y]:Patch::Row{};
            const auto* strip=row[y];
            const U32 active=strip?strip->mask.occupied:0;
            const U32 inherited=shown.mask|pass.mask;
            const U32 edges=strip?strip->mask.boundary:0;
            const U32 cuts=edges|shown.edges()|pass.edges();
            const U32 pieces=(active|inherited)&cuts;
            if(!pieces) continue;
            const U32 changes=std::popcount(inherited&pieces)+this->changes(y,pieces);
            auto* values=plane.reserve(scratch,y,pieces,changes);
            work+=std::popcount(pieces)+changes;
            maps[n++]={{active,edges&active,pieces,cuts,
                strip?(strip->temporal?offset(strip->temporal):offset(strip->step)):0,
                strip?offset(strip->runs):0,offset(background),keep,restore,seed,U32(events.size())},
                shown.mask,shown.starts,shown.colour,pass.mask,pass.starts,pass.colour,
                offset(plane.rows[y]),offset(values),offset(&plane.band[y])};
        }
        const Size bytes=n*sizeof(TimelineMap)+work*20;
        if(bytes<=hardware().l1) {
            for(Size i=0;i<n;++i) emit_row(slab,borrow(slab,maps+i,1,sizeof(TimelineMap)/8,8),{});
            done(w);return;
        }
        RowPool::offer_tiled(w,Kernel::Timeline,emit_row,maps,n,work,bytes,work*24,done);
    }
};

inline std::span<Panel> partition_by_live_bytes(Arena& a,Claims input) {
    // The bit register and working-set budget determine physical splits.
    // A full or oversized claim is always consumed. No release is cut.
    const Size budget=hardware().l1/2;
    auto visit=[&](auto yield) {
        Size n=0;
        for(Size i=0;i<input.size;) {
            Size first=i,bytes=input.data[i++].live_bytes();
            while(i<input.size && i-first<64 && bytes+input.data[i].live_bytes()<=budget)
                bytes+=input.data[i++].live_bytes();
            yield(n++,std::span<const Claim>(input.data+first,i-first));
        }
        return n;
    };
    const auto n=visit([](Size,auto){});
    auto* p=a.array<Panel>(n);
    visit([&](Size j,auto events){p[j].events=events;});
    return {p,n};
}

// Rank queries on interval summaries feed independent integer lifts.

inline Quad unpack(U32 p) {
    return {U8(p),U8(p>>8),U8(p>>16),U8(p>>24)};
}
inline Quad delta(Quad now,const Quad& prior) {
    for(int c=0;c<4;++c) now[c]-=prior[c];
    return now;
}
// A row has one support. Its output is either final digits or an
// operand of the temporal contraction. Only the latter owns quad space.
struct LiftInput {
    using Row=SiteRun;
    LiftInput* next;
    std::span<Row> runs;
    Point* labels;
    LiftCounts sizes;
};
using Sample=Point;
struct Signal {
    Arena pages,inputs;
    LiftInput* groups;
    std::span<Sample> rows[root_slot+1];
    LowBand low;
    Size runs,digits,groups_count;
    Metrics tally;
};

// A parent owns the disjoint destinations of its child low rows.
// Only the root projects deltas here. All other rows retain the
// time and value views produced by the last occupied spatial rank.
inline void low_band(const Pages& s,BufferView x,BufferView) {
    const auto& r=*row<LowBand>(s,x,0);
    const auto* values=reinterpret_cast<const U32*>(s.data()+r.values);
    auto time=[&](U32 i){return *reinterpret_cast<const U32*>(s.data()+r.ticks+i*r.stride);};
    U32 k=0,n=0;
    auto put=[&](U32 tick,U32 before,U32 after) {
        auto d=delta(unpack(after),unpack(before));
        int raw[]={d[0],d[1],d[2],d[3]};
        Quad v{};
        U16 live=0;
        for(unsigned i=0;i<4;++i) {
            v[i]=int16_t(opponent_product(raw,i));
            live+=v[i]!=0;
        }
        if(!live) return;
        auto target=r.quads+n*sizeof(Quad);
        *reinterpret_cast<Quad*>(s.data()+target)=v;
        reinterpret_cast<Sample*>(s.data()+r.target)[n++]={tick,1,live,(target<<16)|1};
    };
    if(r.initial) put(0,neutral_bgra,values[!time(0) && (r.mask&1)]);
    for(auto m=r.mask;m;m&=m-1,++k) {
        const U32 t=time(std::countr_zero(m));
        if(!r.root) reinterpret_cast<Low*>(s.data()+r.target)[k]={t,r.site,values[k+1]};
        else if(t) put(t,values[k],values[k+1]);
    }
    if(r.root) *reinterpret_cast<Size*>(s.data()+r.receipt)=n;
}
template<class Done>
inline void low_bands(Worker& w,LowBand* rows,Size size,Size lanes,Done done) {
    if(!lanes) {done(w);return;}
    const Size bytes=size*sizeof(LowBand)+lanes*24;
    if(bytes<=hardware().l1) {
        auto& slab=w.team->pages();
        for(Size i=0;i<size;++i) low_band(slab,borrow(slab,rows+i,1,sizeof(LowBand)/8,8),{});
        done(w);return;
    }
    RowPool::offer_tiled(w,Kernel::LowBand,low_band,rows,size,lanes,bytes,12*lanes,done);
}

// A pair of 32-column rows contracts into 16 support lanes. All ranks
// address their original timelines. The same operation publishes the
// next sparse low row and the detail inputs at their final locations.
inline void support_row(const Pages& slab,BufferView view,BufferView) {
    const auto& a=*row<tiles::Support>(slab,view,0);
    const auto* empty=reinterpret_cast<const U32*>(slab.data()+a.empty);
    auto* heads=reinterpret_cast<Timeline*>(slab.data()+a.heads);
    auto* low=reinterpret_cast<U32*>(slab.data()+a.values);
    auto* desc=reinterpret_cast<SiteRun*>(slab.data()+a.runs);
    auto* data=reinterpret_cast<LiftSite*>(slab.data()+a.sites);
    struct Column {
        U64 mask[4];
        const U32* cur[4];
        U32* target;
        U32 span,span_n,changed_n;
        U64 changed;
    } column[16];
    U16 visits[64]{};
    BandRow next{};
    LiftCounts sizes{};
    for(U32 m=a.pieces;m;m&=m-1) {
        const U32 pos=m&-m,col=std::countr_zero(m),x=col>>1;
        const U32 tail=a.cuts&-(pos<<1),end=std::countr_zero(tail)>>1;
        auto& c=column[x];
        c.span=(1u<<end)-(1u<<x);c.span_n=U32(end-x);c.changed_n=0;c.changed=0;
        U64 history=0;
        for(unsigned z=0;z<4;++z) {
            const U32 bit=pos<<((z&1) && col+1<a.width);
            const U32 present=z<2?a.active0:a.active1,heads=z<2?a.starts0:a.starts1;
            const auto* lines=reinterpret_cast<const Timeline*>(slab.data()+(z<2?a.line0:a.line1));
            if(present&bit) {
                const auto& line=lines[std::popcount(heads&((bit<<1)-1))-1];
                c.cur[z]=line.data(slab);history|=c.mask[z]=line.mask;
            } else {c.cur[z]=empty;c.mask[z]=0;}
        }
        c.target=low;
        *low=U32(tiles::mean_pair(tiles::mean_pair(*c.cur[0],*c.cur[2]),tiles::mean_pair(*c.cur[1],*c.cur[3])));
        const U32 count=std::popcount(history);
        low+=1+count;
        next.lifted+=count*c.span_n;
        for(auto t=history;t;t&=t-1) visits[std::countr_zero(t)]|=U16(1u<<x);
    }
    for(auto rem=a.instants;rem;rem&=rem-1) {
        const auto t=rem&-rem;
        const U32 tick=std::countr_zero(t);
        const auto* time=reinterpret_cast<const U32*>(slab.data()+a.ticks+a.stride*tick);
        SiteRun run{byte_offset(slab,data),*time,0,0};
        for(U32 m=visits[tick];m;m&=m-1) {
            auto& c=column[std::countr_zero(m)];
            std::array<U64,4> values;
            for(unsigned z=0;z<4;++z) {
                const bool adv=(c.mask[z]&t)!=0;
                const auto* p=c.cur[z];
                values[z]=p[0]|(U64(p[adv])<<32);
                c.cur[z]=p+adv;
            }
            const auto [v,detail]=tiles::square(values,[](U64 a,U64 b){return tiles::mean_pair(a,b);});
            if(U32(v)!=U32(v>>32)) {
                c.changed|=t;
                c.target[++c.changed_n]=U32(v>>32);
            }
            if(!detail) continue;
            run.starts|=U16(m&-m);run.columns|=U16(c.span);
            data->pair[0]=values[0];data->pair[1]=values[1];
            data->pair[2]=values[2];data->pair[3]=values[3];
            ++data;
        }
        if(run.starts) {
            auto width=std::popcount(run.starts);
            sizes.sites+=width;
            if(a.independent&t) {
                sizes.direct|=U64(1)<<sizes.count;
                sizes.digit_units+=1+std::popcount(run.columns);
            } else sizes.temporal+=width;
            ++sizes.count;
            *desc++=run;
        }
    }
    for(U32 m=a.pieces;m;m&=m-1) {
        const U32 x=std::countr_zero(m)>>1;
        const auto& c=column[x];
        if(!c.changed && *c.target==*empty) continue;
        *heads++={c.changed,byte_offset(slab,c.target)};
        next.starts|=1u<<x;next.active|=c.span;next.instants|=c.changed;
        next.footprint+=c.changed_n*c.span_n;
    }
    if(a.instants) *reinterpret_cast<LiftCounts*>(slab.data()+a.runs-sizeof(LiftCounts))=sizes;
    *reinterpret_cast<BandRow*>(slab.data()+a.receipt)=next;
}

template<class Done> struct Spatial {
    Signal& output;
    const Geometry& g;
    Owner owner;
    Panel& interval;
    U32 seed;
    bool initial;
    Done done;
    Plane plane[2];
    Arena pages[2],table;
    struct Group {
        U32 y;
        LiftInput* inputs;
    };
    Group* groups;
    U32 k=0,ng=0;

    void start(Worker& w,Interval prefix) {
        output.pages.enter(w.output);
        output.inputs.enter(w.output);
        output.tally.painted=interval.painted;
        output.tally.restored=interval.restored;
        pages[0].enter(w.output);
        interval.expand(w,pages[0],plane[0],prefix,seed,[this](Worker& q) {
            interval.release_inputs(q);
            scale(q);
        });
    }
    void scale(Worker& w) {
        if(k==owner.levels()) {finish(w);return;}
        auto& slab=w.team->pages();
        auto& src=plane[k&1];
        auto& dst=plane[1-(k&1)];
        auto& store=pages[1-(k&1)];
        output.inputs.enter(w.output);
        output.pages.enter(w.output);
        store.enter(w.output);store.rewind();
        table.enter(w.output);table.rewind();
        dst.reset();
        const auto extent=g.axis[owner.depth-k];
        const U32 width=std::min(side>>k,extent.x-(owner.left()>>k));
        const U32 height=std::min(side>>k,extent.y-(owner.top()>>k));
        groups=table.array<Group>((height+1)/2);
        auto* rows=table.array<tiles::Support>((height+1)/2);
        ng=0;
        Size slots=0,work=0;
        for(U32 j=0;j<height;j+=2) {
            const U32 below=j+(j+1<height),y=j/2;
            const auto& a=src.band[j];
            const auto& b=src.band[below];
            const U32 sites=a.active|b.active;
            if(!sites) continue;
            const U32 edges=a.edges()|b.edges();
            const U32 cuts=(edges|(edges<<1)|(edges>>1))&0x55555555u;
            const U32 pieces=(sites|(sites>>1))&cuts;
            const U64 instants=a.instants|b.instants;
            const U32 n=std::popcount(instants),p=std::popcount(pieces);
            // Each changing pair uses at least one changed parent column.
            // The tighter of these bounds reserves the disjoint output.
            // No unused lane is initialized, visited or emitted.
            const U32 capacity=std::min(n*p,a.footprint+(j!=below?b.footprint:0));
            // The last low is consumed once, directly by the parent.
            auto& destination=k+1==owner.levels() && owner.depth>steps?output.pages:store;
            auto* low=dst.reserve(destination,y,pieces,capacity);
            LiftInput* input=nullptr;
            U64 runs=0,values=0;
            if(n) {
                auto bytes=sizeof(LiftInput)+n*sizeof(SiteRun)+capacity*sizeof(LiftSite);
                auto* mem=output.inputs.get(bytes,alignof(LiftInput));
                input=::new(mem) LiftInput;
                auto* desc=::new(input+1) SiteRun[n];
                auto* data=::new(desc+n) LiftSite[capacity];
                input->runs={desc,n};
                runs=byte_offset(slab,desc);
                values=byte_offset(slab,data);
            }
            rows[ng]={a.active,a.starts,b.active,b.starts,
                a.active?byte_offset(slab,src.rows[j]):0,b.active?byte_offset(slab,src.rows[below]):0,
                pieces,cuts,width,sizeof(Claim),byte_offset(slab,&seed),instants,
                byte_offset(slab,interval.events.data()),runs,values,byte_offset(slab,dst.rows[y]),
                byte_offset(slab,low),byte_offset(slab,&dst.band[y]),interval.independent};
            groups[ng++]={y,input};
            slots+=n;work+=p+capacity;
        }
        auto publish=[this](Worker& r){consume(r);};
        if(!ng) {publish(w);return;}
        auto bytes=ng*sizeof(tiles::Support)+slots*sizeof(SiteRun)+work*(sizeof(LiftSite)+4);
        if(bytes<=hardware().l1) {
            for(Size i=0;i<ng;++i) support_row(slab,borrow(slab,rows+i,1,sizeof(tiles::Support)/8,8),{});
            consume(w);return;
        }
        RowPool::offer_tiled(w,Kernel::Support,support_row,rows,ng,work,bytes,64*work,publish);
    }

    void consume(Worker& w) {
        auto& dst=plane[1-(k&1)];
        output.pages.enter(w.output);
        for(auto& group:std::span(groups,ng)) {
            output.tally.lifted+=dst.band[group.y].lifted;
            auto* input=group.inputs;
            if(!input) continue;
            const auto counts=input->sizes;
            const Size j=counts.count,signals=counts.temporal;
            output.tally.representatives+=counts.sites;
            output.digits+=digit_unit*counts.digit_units;
            if(!j) continue;
            auto* mem=output.pages.get(3*(j*sizeof(Sample)+signals*sizeof(Quad)),alignof(Sample));
            auto* labels=::new(mem) Sample[3*j];
            if(signals) ::new(labels+3*j) Quad[3*signals];
            output.runs+=j;++output.groups_count;
            *input={output.groups,input->runs.first(j),labels,counts};
            output.groups=input;
            for(U32 b=0;b<3;++b) output.rows[row_number(k,group.y,b)]={labels+b*j,j};
        }
        ++k;
        scale(w);
    }
    void finish(Worker& w) {
        output.pages.enter(w.output);
        auto& slab=w.team->pages();
        const Timeline empty{0,byte_offset(slab,&seed)};
        const auto& src=plane[k&1];
        const auto& low=src.band[0].active?src.rows[0][0]:empty;
        const U32 site=(owner.y%side)*side+owner.x%side;
        auto& m=output.low;
        m={low.mask,low.offset,byte_offset(slab,interval.events.data()),0,0,0,site,sizeof(Claim),0,0};
        if(owner.depth>steps) {release(w);return;}
        m.root=1;m.initial=initial;
        const Size n=std::popcount(low.mask)+initial;
        if(!n) {release(w);return;}
        auto* tail=output.pages.array<Sample>(n);
        table.enter(w.output);
        auto* count=table.make<Size>(Size(0));
        m.target=byte_offset(slab,tail);
        m.quads=byte_offset(slab,output.pages.array<Quad>(n));
        m.receipt=byte_offset(slab,count);
        low_bands(w,&m,1,n,[this,tail,count](Worker& q){
            output.rows[root_slot]={tail,*count};
            release(q);
        });
    }
    void release(Worker& w) {
        table.retire(w.output);
        for(auto& p:pages) p.retire(w.output);
        auto publish=done;
        publish(w);
    }
};

template<class Done>
inline void lift_changed_sites(Worker& w,Signal& output,const Geometry& g,Owner owner,
                               Panel& interval,Interval prefix,U32 seed,bool initial,Done done) {
    interval.pages.enter(w.output);
    auto* input=interval.pages.make<Spatial<Done>>(output,g,owner,interval,seed,initial,done);
    input->start(w,prefix);
}

// Only intersecting producers have a dependency edge to a spatial
// owner. Promotion targets one enclosing owner, never a canvas barrier.

struct Space;
struct Projected;
struct Square {
    Owner owner;
    Size pending;
    Paint* claims;
    Square *parent,*child,*sibling;
    Arena analysis,table,history;
    std::span<Signal> signals;
    Size readers;
    Metrics tally;
    Size index,lanes;
    Projected* dest;
    void consumed(Worker& w) {
        w.arrived(readers,[this](Worker& lane) {
            for(auto& signal:signals) signal.pages.retire(lane.output);
            history.retire(lane.output);
        });
    }
};

// A sparse row directory uses one bit per candidate owner. Its lifetime
// and ordering are independent of the arrival order of the descriptors.
struct Line {
    struct Word {U64 bits;U32 prefix;};
    Square* slots;
    Word* map;
    U32 n;
    struct Span {Span* next;U32 first,end;};
    Span* inputs;
    Square& at(U32 x) const {
        const auto m=map[x/64];
        return slots[m.prefix+std::popcount(m.bits&((U64(1)<<(x%64))-1))];
    }
    void build(Arena& a,U32 d,U32 y,U32 columns,const int* degree,Size& ordinal) {
        if(!columns) return;
        auto size=ceil_div(columns,64);
        n=0;
        int count=0;
        map=zeros<Word>(a,size);
        for(U32 x=0;x<columns;++x) {
            count+=degree[x];
            auto& b=map[x/64];
            if(x%64==0) b.prefix=n;
            if(count) {b.bits|=U64(1)<<(x%64);++n;}
        }
        slots=a.array<Square>(n);
        U32 i=0;
        count=0;
        for(U32 x=0;x<columns;++x) {
            count+=degree[x];
            if(!count) continue;
            auto& r=slots[i++];
            r.owner={d,x,y};r.pending=count;
            r.claims=nullptr;r.parent=r.child=r.sibling=nullptr;
            r.readers=1;r.index=ordinal++;r.lanes=0;
            r.tally={};
        }
    }
};
struct Space {
    U32 depth,columns,rows;
    Line* lines;
    Space* parent;
    Size squares;
};

struct TimeGrid {
    Source* source;
    const Geometry* geometry;
    U32 seed;
    Space* first;
    bool empty;
    void* context;
    void (*on_lift)(void*,Worker&,Square&);
    void plan(Worker& w,Source& input,const Geometry& g) {
        geometry=&g;source=&input;empty=true;
        seed=input.head->outside(input.background);
        auto& a=w.output;
        auto mark=w.temporary.mark();
        Space* below=nullptr;
        for(U32 d=g.depth;;d-=steps) {
            auto* s=a.make<Space>();
            if(below) below->parent=s;else first=s;
            s->depth=d;
            s->columns=U32(ceil_div(g.axis[d].x,side));
            s->rows=U32(ceil_div(g.axis[d].y,side));
            s->lines=zeros<Line>(a,s->rows);
            if(!below) for(auto* f=input.head;f;f=f->next)
                for(U32 y=f->start;y<f->stop;++y) {
                    empty=false;
                    auto*& link=s->lines[y].inputs;
                    link=w.temporary.make<Line::Span>(link,f->x/side,U32(ceil_div(f->right,side)));
                }
            auto* degree=w.temporary.array<int>(Size(s->columns)+1);
            for(U32 y=0;y<s->rows;++y) {
                auto& line=s->lines[y];
                auto children=[&](auto visit) {
                    for(U32 j=y*side;j<std::min((y+1)*side,below->rows);++j) {
                        const auto& row=below->lines[j];
                        for(U32 i=0;i<row.n;++i) visit(row.slots[i]);
                    }
                };
                std::fill_n(degree,Size(s->columns)+1,0);
                if(below) children([&](Square& child) {
                    auto x=child.owner.x/side;
                    ++degree[x];--degree[x+1];
                });
                else for(auto* f=line.inputs;f;f=f->next) {
                    ++degree[f->first];--degree[f->end];
                }
                line.inputs=nullptr;
                if(d<=steps && !degree[0]) {++degree[0];--degree[1];}
                line.build(a,d,y,s->columns,degree,s->squares);
                if(below) children([&](Square& child) {
                    auto& parent=line.at(child.owner.x/side);
                    child.parent=&parent;child.sibling=parent.child;
                    ++child.readers;
                    parent.child=&child;
                });
            }
            if(d<=steps) break;
            below=s;
        }
        w.temporary.restore(mark);
    }

    // All child inputs have already been lifted. Only their compact
    // low changes and ticks cross the square boundary.
    void promoted(Worker& w,Square& square,To<Claims> ready) {
        Size n=0,parts=0;
        for(auto* p=square.child;p;p=p->sibling)
            for(auto& s:p->signals) {n+=std::popcount(s.low.mask);parts+=s.low.mask!=0;}
        auto* data=square.analysis.array<Low>(n);
        auto* rows=square.analysis.array<LowBand>(parts);
        const auto& slab=w.team->pages();
        Size i=0,j=0;
        for(auto* p=square.child;p;p=p->sibling) {
            for(auto& s:p->signals) if(s.low.mask) {
                rows[j]=s.low;
                rows[j++].target=byte_offset(slab,data+i);
                i+=std::popcount(s.low.mask);
            }
        }
        low_bands(w,rows,parts,n,[this,&square,ready,data,n](Worker& lane) {
            for(auto* p=square.child;p;p=p->sibling) p->consumed(lane);
            square.analysis.enter(lane.output);
            Order::by_key(lane,square.analysis,data,n,std::bit_width(geometry->n-1),
                [ready,&square,n](Worker& q,Low* sorted){
                    square.analysis.enter(q.output);
                    Claims::inherited(q,square.analysis,square.history,sorted,n,ready);
                });
        });
    }

    void ready(Worker& w,Square& square) {
        w.submit(square.index,[this,&square](Worker& q){start(q,square);});
    }
    void start(Worker& w,Square& square) {
        auto& a=square.analysis;
        a.enter(w.output);
        square.history.enter(w.output);
        auto publish=To<Claims>::bind(w,[this,&square](Worker& q,Claims x){divide(q,square,x);});
        if(square.child) promoted(w,square,publish);
        else Claims::indexed(w,a,square.history,square.claims,geometry->n,publish);
    }
    void divide(Worker& w,Square& square,Claims in) {
        auto& a=square.analysis;
        a.enter(w.output);
        square.history.enter(w.output);
        if(!in.size) in={a.make<Claim>(),1};
        auto intervals=partition_by_live_bytes(a,in);
        auto n=intervals.size();
        square.signals={zeros<Signal>(square.history,n),n};
        auto use=[this,&square,intervals](Worker& r,Size i,Interval prefix,auto done) {
            lift_changed_sites(r,square.signals[i],*geometry,square.owner,intervals[i],prefix,seed,i==0,done);
        };
        auto release=[this,&square,intervals](Worker& r) {
            for(auto& p:intervals) p.pages.retire(r.output);
            for(auto& s:square.signals) {square.tally+=s.tally;square.lanes+=s.tally.representatives;}
            square.analysis.retire(r.output);
            if(auto* p=square.parent)
                r.arrived(p->pending,[this,p](Worker& lane){ready(lane,*p);});
            on_lift(context,r,square);
        };
        auto* scan=ordered_scan(a,w,n,Interval{},ComposeInterval{},use,release);
        map_tiles(w,{n,sizeof(Plane)*2,0,1,hardware().l1/2},
          [this,&square,scan,intervals](Worker& r,Size i) {
            intervals[i].summarize(r,square.owner,*geometry,source->background,i+1<intervals.size(),
                [scan,i](Worker& q,Interval item){scan->supply(q,i,item);});
          },[](Worker&){});
    }
    void expand(Worker& w) {
        // If every descriptor lies outside the canvas, the root still
        // describes the initial uniform appearance.
        if(empty) {
            auto* p=first;
            while(p->parent) p=p->parent;
            ready(w,p->lines[0].slots[0]);
        }
        map_tiles(w,{source->size,sizeof(CodeWindow),0,1,sizeof(Frame)},
          [this](Worker& r,Size i) {
            source->frame[i]->expand_present(r,[this](Worker& q,U32 x,U32 y,Paint* p) {
                auto& slot=first->lines[y].at(x);
                if(p) {
                    std::atomic_ref<Paint*> head(slot.claims);
                    p->neighbour=head.load(std::memory_order_relaxed);
                    while(!head.compare_exchange_weak(p->neighbour,p,std::memory_order_release,
                                                       std::memory_order_relaxed)) {}
                }
                q.arrived(slot.pending,[this,&slot](Worker& lane){ready(lane,slot);});
            });
          },[](Worker&){});
    }
};

// One candidate interval owns a position in the declared spatial rank.
// Both engines store the same compact result in the producing page.

struct RankWord:tiles::RankHeader {
    const U8* payload() const {return reinterpret_cast<const U8*>(this+1);}
    template<class F> inline void channels(F emit) const {
        auto* p=payload();
        for(U32 c=0;c<4;++c) {
            auto m=mask[c];
            if(!m) continue;
            const auto n=Size(std::popcount(m));
            emit(c,m,Bytes{p,n},Bytes{p+n,more[c]});
            p+=n+more[c];
        }
    }
};
struct Result {
    const Byte* bytes;
    U32 tick;
    const RankWord& word() const {return *reinterpret_cast<const RankWord*>(bytes);}
};
struct Neighbourhood;
struct Projected;
struct RankRow {
    Rank interval;
    Neighbourhood* neighbours;
    Projected* owner;
    std::span<ResultCell> results;
    std::span<Result> observed;
};
struct Projected {
    RankRow* row[root_slot+1];
    Arena pages,labels;
    Size fragments;
    Readers users;
    void init() {
        users={fragments,this,[](void* ctx,Worker& w) {
            auto* p=static_cast<Projected*>(ctx);
            p->pages.retire(w.output);
        }};
    }
};

struct Digits:tiles::Sites {
    U8 size[4],extra[4];
    U8 digit[4][16],carry[4][160];
    void begin() {
        std::memset(mask,0,sizeof(mask));
        std::memset(size,0,sizeof(size));
        std::memset(extra,0,sizeof(extra));
    }
    inline void add(U32 x,U32 c,I64 value) {
        if(!value) return;
        const U64 z=zigzag_nz_encode(value);
        mask[c]|=U16(1u<<x);
        digit[c][size[c]++]=U8(std::min<U64>(z,255));
        if(z>=255) extra[c]=U8(number(carry[c]+extra[c],z-255)-carry[c]);
    }

    const Byte* compact(Arena& a) const {
        Size n=0;
        for(U32 c=0;c<4;++c) n+=size[c]+extra[c];
        if(!n) return nullptr;
        return pack(static_cast<Byte*>(a.get(sizeof(RankWord)+n,alignof(RankWord))));
    }
    const Byte* pack(Byte* dst) const {
        if(!(mask[0]|mask[1]|mask[2]|mask[3])) return nullptr;
        auto* out=::new(dst) RankWord;
        auto* p=reinterpret_cast<U8*>(out+1);
        for(U32 c=0;c<4;++c) {
            out->mask[c]=mask[c];out->more[c]=extra[c];
            if(size[c]) {copy_bytes(p,digit[c],size[c]);p+=size[c];}
            if(extra[c]) {copy_bytes(p,carry[c],extra[c]);p+=extra[c];}
        }
        return reinterpret_cast<const Byte*>(out);
    }
    static const Byte* direct(Arena& a,const Pages& slab,const Sample& input) {
        Digits d;
        d.begin();
        auto* v=reinterpret_cast<const Quad*>(slab.data()+(input.source>>16));
        for(U32 m=input.mask();m;m&=m-1) {
            const auto& value=v[input.rank(m&-m)];
            for(U32 c=0;c<4;++c) d.add(std::countr_zero(m),c,value[c]);
        }
        return d.compact(a);
    }
};

// Each nonempty support is a contiguous range of the observed ticks.
// Its first tick owns the coefficient. All three runners use the same
// sparse spans, parent links, weights and ranked destinations.
struct Projector {
    struct Part {Square* owner;RankRow* rank;};
    Measurement* rows=nullptr;
    Point* points=nullptr;
    ClockRow* clocks=nullptr;
    Part* part=nullptr;
    Size nc=0,nr=0,np=0;
    BufferView x{},y{};

    static void fold(const Pages& slab,BufferView view,BufferView) {
        auto& a=*row<ClockRow>(slab,view,0);
        const auto* src=reinterpret_cast<const SampleRun*>(slab.data()+a.runs);
        const auto* filters=reinterpret_cast<const FilterSpan*>(slab.data()+a.filters);
        auto* points=reinterpret_cast<Point*>(slab.data()+a.points)+a.first;
        U32 previous=no_clock;
        Size ns=0,nd=0,nr=0,changes=0,terms=0,ops=0,packed=0;
        for(auto run:std::span(src,a.parts)) {
            const auto* from=reinterpret_cast<const Point*>(slab.data()+run.points);
            for(auto p:std::span(from,run.count)) {
                if(!p.mask()) continue;
                changes+=p.channels;
                if(!p.starts) {
                    p.channels=0;
                    points[a.bound-1-nd++]=p;
                    continue;
                }
                auto taps=filters[p.tick].taps;
                terms+=taps*p.channels;
                ops+=4*p.size()*(1+taps);
                packed+=std::popcount(p.starts);
                U16 fresh=0;
                for(U32 t=p.tick;t!=no_clock;t=filters[t].parent) {
                    if(previous!=no_clock && previous>=filters[t].begin) break;
                    ++fresh;
                }
                p.channels=fresh;
                nr+=fresh;
                previous=p.tick;
                points[ns++]=p;
            }
        }
        a.sources=ns;a.direct=nd;a.targets=nr;
        a.changes=changes;a.products=terms;a.operations=ops;a.quads=packed;
    }
    static void contrast(const Pages& slab,BufferView view,BufferView) {
        auto& a=*row<ClockRow>(slab,view,0);
        const auto* filters=reinterpret_cast<const FilterSpan*>(slab.data()+a.filters);
        auto* p=reinterpret_cast<const Point*>(slab.data()+a.points)+a.first;
        auto* rows=reinterpret_cast<Measurement*>(slab.data()+a.measures);
        auto* results=reinterpret_cast<ResultCell*>(slab.data()+a.results);
        const Size origin=byte_offset(slab,&a.storage);
        Size size=0,capacity=0,next=0;
        for(Size i=0;i<a.sources;++i) {
            auto tick=p[i].tick;
            for(U32 k=0;k<p[i].channels;++k) {
                const auto& f=filters[tick];
                U16 mask=0;
                auto stop=i;
                while(stop<a.sources && p[stop].tick<f.end) mask|=p[stop++].mask();
                capacity+=64*(stop-i);
                results[next]={size,tick,0};
                rows[next]={U32(a.first+i),U32(stop-i),f.weights,(origin<<16)|mask,
                            byte_offset(slab,results+next)};
                size+=sizeof(RankWord)+f.bytes*std::popcount(mask);
                ++next;
                tick=f.parent;
            }
        }
        for(Size i=0;i<a.direct;++i) {
            auto v=p[a.bound-1-i];
            results[next++]={v.source>>16,v.tick,0};
        }
        a.storage=size;a.capacity=capacity;
    }

    // Optional external projection observations retain their original
    // rank words past publication. They do not feed the spelling program.
    static void observe_row(Worker& w,Square& square,U32 i,Size count,RankRow& rank) {
        auto& slab=w.team->pages();
        auto* first=w.output.array<Result>(count);
        Size j=0;
        for(auto& sig:square.signals) for(const auto& p:sig.rows[i]) if(p.mask()) {
            auto* data=p.starts?Digits::direct(w.output,slab,p):slab.data()+(p.source>>16);
            first[j++]={data,p.tick};
        }
        rank.observed={first,j};
    }

    template<class Done>
    void begin(Worker& w,const Geometry& g,std::span<Square*> input,Arena& table,
               bool observe,Done done) {
        const auto& slab=w.team->pages();
        Size intervals=0,parts=0,samples=0;
        for(auto* s:input) {
            auto& out=*s->dest;
            for(U32 i=0;i<=root_slot;++i) if(out.row[i]) {
                auto prior=parts;
                for(const auto& sig:s->signals) {
                    parts+=!sig.rows[i].empty();
                    samples+=sig.rows[i].size();
                }
                intervals+=parts!=prior;
            }
        }
        if(!intervals) {done(w);return;}
        clocks=table.array<ClockRow>(intervals);
        part=table.array<Part>(intervals);
        auto* runs=table.array<SampleRun>(parts);
        points=table.array<Point>(samples);
        y=borrow(slab,points,samples,2,8);
        const auto filters=byte_offset(slab,g.supports);
        Size offset=0,columns=0;
        for(auto* s:input) {
            auto& out=*s->dest;
            for(U32 i=0;i<=root_slot;++i) if(auto* rank=out.row[i]) {
                auto* first=runs;
                const auto base=columns,lo=offset;
                for(auto& sig:s->signals) if(auto span=sig.rows[i];!span.empty()) {
                    *runs++={byte_offset(slab,span.data()),span.size()};
                    offset+=span.size();
                    columns+=ceil_div(span.size(),16);
                }
                if(first==runs) continue;
                if(observe) observe_row(w,*s,i,offset-lo,*rank);
                auto& a=clocks[nc];
                a.runs=byte_offset(slab,first);a.parts=runs-first;a.bound=offset-lo;
                a.filters=filters;a.points=y.offset;a.first=lo;a.column=base;
                part[nc++]={s,rank};
            }
        }
        const auto bytes=sizeof(ClockRow)*nc+sizeof(SampleRun)*parts+2*sizeof(Point)*samples;
        RowPool::offer_tiled(w,Kernel::FoldClock,fold,clocks,nc,samples,bytes,20*samples,
            [this,&table,done](Worker& q){assign(q,table,done);},nullptr,columns);
    }

    template<class Done> void assign(Worker& w,Arena& table,Done done) {
        const auto& slab=w.team->pages();
        Size columns=0,units=0;
        for(Size i=0;i<nc;++i) {
            auto& a=clocks[i];
            auto [square,rank]=part[i];
            auto& out=*square->dest;
            out.labels.enter(w.output);
            square->tally.changes+=a.changes;
            square->tally.products+=a.products;
            square->tally.device.identity_rows+=a.direct;
            const auto n=a.targets+a.direct;
            rank->results={out.labels.array<ResultCell>(n),n};
            a.results=n?byte_offset(slab,rank->results.data()):0;
            a.column=columns;columns+=ceil_div(a.sources,16);
            nr+=a.targets;np+=a.sources;
            units+=n;
        }
        if(!units) {done(w);return;}
        table.enter(w.output);
        rows=table.array<Measurement>(nr);
        if(nr) x=borrow(slab,rows,nr,4,8);
        Size first=0;
        for(auto& a:std::span(clocks,nc)) {
            a.measures=x.offset+first*sizeof(Measurement);
            first+=a.targets;
        }
        auto bytes=nc*sizeof(ClockRow)+nr*sizeof(Measurement)+units*sizeof(ResultCell)+np*sizeof(Point);
        RowPool::offer_tiled(w,Kernel::Contrast,contrast,clocks,nc,units,bytes,units*12,
            [this,done](Worker& q) {
                const auto& slab=q.team->pages();
                Size first=0;
                for(Size i=0;i<nc;++i) {
                    auto& a=clocks[i];
                    a.column=first-a.first;
                    first+=a.sources;
                    if(a.storage) {
                        auto& pages=part[i].owner->dest->pages;
                        pages.enter(q.output);
                        a.storage=byte_offset(slab,pages.get(a.storage,alignof(RankWord)));
                    }
                    // The count columns have no remaining local readers.
                    // Reuse them as exact endpoints for ragged subviews.
                    if(i) {
                        const auto& prev=clocks[i-1];
                        a.targets+=prev.targets;a.operations+=prev.operations;
                        a.products+=prev.products;a.quads+=prev.quads;
                        a.capacity+=prev.capacity;
                    }
                }
                done(q);
            },nullptr,columns);
    }
    // The exact integer product over the same pair of interval views.
    static void contract(const Pages& slab,BufferView a,BufferView b) {
        const auto m=*row<Measurement>(slab,a,0);
        const auto* points=row<Point>(slab,b,0);
        const auto* weights=reinterpret_cast<const I64*>(slab.data());
        auto value=[&](Point e,U32 bit)->const Quad& {
            auto* p=reinterpret_cast<const Quad*>(slab.data()+(e.source>>16));
            return p[e.rank(bit)];
        };
        Digits digits;
        digits.begin();
        for(U32 bits=U16(m.output);bits;bits&=bits-1) {
            const U32 bit=bits&-bits;
            __int128 sum[4]={};
            for(auto e:std::span(points+m.start,m.count)) if(e.source&bit) {
                const auto& v=value(e,bit);
                for(unsigned c=0;c<4;++c) sum[c]+=__int128(weights[m.weights+e.tick])*v[c];
            }
            for(unsigned c=0;c<4;++c) {
                digits.add(std::countr_zero(bit),c,I64((sum[c]+(__int128(1)<<31))>>32));
            }
        }
        auto* slot=reinterpret_cast<ResultCell*>(slab.data()+m.result);
        auto base=*reinterpret_cast<Size*>(slab.data()+(m.output>>16));
        auto offset=base+slot->address;
        slot->address=digits.pack(slab.data()+offset)?offset:0;
    }
};

// Projection pages are already compact. Ordered products below own
// just views, counts and at most two open edge words per height.

using Support=RankedMasks<ByteRun>;
struct CarryMask {
    std::span<const U64> occupancy;
    Size length;
    Readers* owner;
    Size size() const {return length;}
};
struct Carry:tiles::Run<CarryMask> {
    ByteRun data;
};
struct Fragment {
    Support support;
    ByteRun digits;
    Carry extra;
    void merge(Worker& w,Fragment r) {
        if(!r.digits.size) return;
        if(!digits.size) {*this=r;return;}
        support.merge(Plain{w.output},r.support);
        digits.join(w.output,r.digits);
        extra.join(w.output,r.extra);
        extra.data.join(w.output,r.extra.data);
    }
};
// Each tensor row contains the occupied interval of one temporal key.
// The endpoints are stable even if the underlying producer has moved to
// another queue. Every offset is relative to the borrowed Mesh slab.
using Ranked=tiles::RankItem;
using Columns=tiles::ChannelRow;
inline const RankWord& record(const Pages& slab,const Ranked& v) {
    return *reinterpret_cast<const RankWord*>(slab.data()+v.word);
}
inline std::span<const Ranked> records(const Pages& slab,const Columns& x) {
    return {reinterpret_cast<const Ranked*>(slab.data()+x.input),Size(x.count)};
}

inline void inventory(const Pages& slab,BufferView input,BufferView) {
    auto& x=*tiles::row<Columns>(slab,input,0);
    x.output=0;
#if defined(__aarch64__)
    uint32x4_t digits=vdupq_n_u32(0),more=vdupq_n_u32(0);
    for(const auto& r:records(slab,x)) {
        x.output+=r.air_bytes;
        const auto& p=record(slab,r);
        auto active=vcnt_u8(vreinterpret_u8_u16(vld1_u16(p.mask)));
        digits=vaddw_u16(digits,vpaddl_u8(active));
        U32 raw;
        std::memcpy(&raw,p.more,sizeof(raw));
        auto lengths=vreinterpret_u8_u32(vdup_n_u32(raw));
        more=vaddw_u16(more,vget_low_u16(vmovl_u8(lengths)));
    }
    vst1q_u32(x.digits,digits);vst1q_u32(x.more,more);
#else
    for(const auto& r:records(slab,x)) {
        x.output+=r.air_bytes;
        auto& p=record(slab,r);
        for(U32 c=0;c<4;++c) {
            x.digits[c]+=std::popcount(p.mask[c]);x.more[c]+=p.more[c];
        }
    }
#endif
}
inline void weave(const Pages& slab,BufferView input,BufferView) {
    const auto& x=*tiles::row<Columns>(slab,input,0);
    auto* base=slab.data()+x.output;
    U8 *data[4],*extra[4];
    for(U32 c=0;c<4;++c) {
        data[c]=base;extra[c]=base+x.digits[c];
        base=extra[c]+x.more[c];
    }
    for(const auto& r:records(slab,x)) {
        const auto& rw=record(slab,r);
        const auto* p=rw.payload();
        for(U32 c=0;c<4;++c) {
            const U16 m=rw.mask[c];
            if(!m) continue;
            const Size n=Size(std::popcount(m));
            auto* d=data[c];
            for(Size k=0;k<n;++k) d[k]=p[k];
            data[c]=d+n;p+=n;
            if(const Size ex=rw.more[c]) {
                auto* e=extra[c];
                for(Size k=0;k<ex;++k) e[k]=p[k];
                extra[c]=e+ex;p+=ex;
            }
        }
    }
}

struct Track {
    U32 key;
    Fragment* channel[4];
    void disclose(Worker& w,MaskColumn*& level,U32 height,
                  const Columns& x,OctetRow*& extra,Readers& users) {
        auto* data=w.team->pages().data()+x.output;
        for(U32 c=0;c<4;++c) if(x.digits[c]) {
            auto& f=*(channel[c]=w.output.make<Fragment>());
            f.support=Placement{level,height}.release(Plain{w.output},&users);
            level+=height;
            f.digits=ByteRun::published(w.output,{{data,x.digits[c]},&users});
            data+=x.digits[c];
            const Size bytes=x.more[c];
            if(!bytes) continue;
            auto n=ceil_div(bytes,64);
            const auto& row=*extra++;
            const auto* occupancy=reinterpret_cast<const U64*>(w.team->pages().data()+row.masks);
            const auto used=row.used;
            f.extra={tiles::Run<CarryMask>::published(w.output,{{occupancy,n},bytes,&users}),
                     ByteRun::published(w.output,{{data,used},&users})};
            data+=bytes;
        }
    }
};

// One order of header, support and value roles. Physical completion
// and dictionary boundaries have no authority to change this order.

struct Extents {
    Size bytes=0,ids=0;
};
struct Role {
    mutable clodtok::Interval words;
    SpanKind kind;
    ByteRun source;
    Size wire_offset;
    U16 scope;
    const U16* header_scopes;
    mutable Bytes decoded{};
    template<class F> void bytes(F f) const {source.visit(wire_offset,f);}
    template<class F> void scoped(const Vocab& v,F f) const {
        U64 off=0;
        Size pos=0;
        scope_slice(kind,off,words.encoded,v,[&](U64 i){return header_scopes?header_scopes[i]:scope;},
            false,0,[&](Size n,U16 key){
                f(View<U16>{words.dst+pos,words.encoded.subspan(pos,n)},key);
                pos+=n;
            });
    }
    void transfer(Worker& w,U8* dst=nullptr) const {
        source.distribute(w,[dst](Worker& q,Size,Size rank,Octets x) {
            auto release=[owner=x.owner](Worker& r){if(owner) owner->drop(r);};
            if(dst) tiles::transfer(q,x.bytes,{dst+rank,x.size()},{},0,release);
            else release(q);
        },{nullptr,[](void*,Worker&,Size){}});
    }
};
struct Disclosure {
    static constexpr Size capacity=10; // header, meta, support, data, child, close
    Role spans[capacity];
    ScopeKey key;
    Size length,index,pending=1;
    const Vocab* dictionary;
    void* owner;
    void (*counted)(void*,Worker&,Size,Extents);

    void commit(Worker& w) {
        w.arrived(pending,[this](Worker& q) {
            Extents sum{};
            for(Size i=0;i<length;++i) {
                sum.bytes+=spans[i].source.size;
                sum.ids+=spans[i].words.count;
            }
            counted(owner,q,index,sum);
        });
    }
    void append(Worker& w,SpanKind kind,ByteRun source) {
        if(!source.size) return;
        auto& r=spans[length++];
        r.kind=kind;r.source=source;
        r.scope=key.before(kind==SPAN_SUPPORT?FR_SUPPORT:kind==SPAN_VALUES?FR_VALUES:
                           kind==SPAN_META?FR_META:kind==SPAN_CLOSE?FR_BODY:FR_MAGIC);
        if(!dictionary) return;
        std::atomic_ref<Size>(pending).fetch_add(1,std::memory_order_relaxed);
        auto begin=[this,&r](Worker& q,Size) {
            clodtok::build(q,*dictionary,r.words,{this,[](void* p,Worker& lane,Size) {
                static_cast<Disclosure*>(p)->commit(lane);
            }});
        };
        if(source.leaves()==1) {
            r.words.input=source.root->item.bytes;
            begin(w,source.size);
        } else {
            auto* input=r.words.indexed=w.output.make<clodtok::Input>();
            input->index(w,source,To<Size>::bind(w,begin));
        }
    }
    void put(Worker& w,SpanKind kind,Bytes data) {
        append(w,kind,ByteRun::published(w.output,{data}));
    }
    void header(Worker& w,U64 extent,U64 parent,Bytes meta,bool leaf,bool valued) {
        auto* before=w.output.array<U16>(sizeof(Header::data));
        auto spec=make_val_spec(8,false);
        ScopeBindings inherited{parent,parent?spec:U8(0xff),parent!=0};
        auto* h=w.output.make<Header>(inherited,extent,spec,U8(BIT_EXTENT|BIT_SPEC),meta.size(),
                                       disclosure_bits(true,valued,leaf),&key,before);
        put(w,SPAN_HEADER,h->bytes());
        spans[length-1].header_scopes=before;
        put(w,SPAN_META,meta);
        key.metadata(meta);
    }
    void payload(Worker& w,std::span<U8> b) {
        auto& slab=w.team->pages();
        OctetRow entry{};
        auto* bitmap=w.output.array<Slot64>(ceil_div(b.size(),64));
        entry={byte_offset(slab,b.data()),b.size(),byte_offset(slab,bitmap),0,0};
        auto emit=[=,this](Worker& r,const OctetRow& row) {
            const Size n=ceil_div(b.size(),64),used=row.used;
            auto* bits=r.team->pages().data()+row.masks;
            auto h=pyramid_height(b.size());
            MaskProjection op{r.output.array<MaskColumn>(h)};
            op.append(r.output,b.size(),h,n,ClaimSource::Words,0,n);
            auto finish=[=,this](Worker& t) {
                auto mask=Placement{op.first,h}.release(Plain{t.output});
                append(t,SPAN_SUPPORT,mask.expose(Plain{t.output},b.size(),used!=0));
                put(t,SPAN_VALUES,b.first(used));
                commit(t);
            };
            if(b.size()<=hardware().l1) {
                for(Size i=0;i<op.count;++i) MaskProjection::project(bits,r.team->pages(),op.first[i]);
                finish(r);
            } else op.run(r,{bits,n*8},finish);
        };
        std::atomic_ref<Size>(pending).fetch_add(1,std::memory_order_relaxed);
        if(b.size()<=hardware().l1) {
            auto* row=w.output.make<OctetRow>(entry);
            OctetsMap::apply(slab,borrow(slab,row,1,sizeof(OctetRow)/8,8),{});
            emit(w,*row);
        } else {
            auto* row=w.output.make<OctetRow>(entry);
            OctetsMap bytes{row};bytes.count=1;bytes.bytes=b.size();bytes.columns=ceil_div(b.size(),1024);
            bytes.run(w,[emit,row](Worker& q){emit(q,*row);});
        }
    }
    void close(Worker& w) {put(w,SPAN_CLOSE,{&kClose,1});}
};

struct Layer {
    Disclosure out;
    U64 extent,clock;
    Size id,values,carry;
    Neighbours<Fragment> order;
    static Fragment adjacent(void*,Worker& w,Fragment left,Fragment right) {
        left.merge(w,right);
        return left;
    }
    void open(Arena& a,Size i,const Domain& d,U64 parent) {
        id=i;extent=d.extent;clock=parent;
        if(d.slots) order.open(a,d.slots,this,adjacent,[](void* ctx,Worker& w,Fragment f) {
            static_cast<Layer*>(ctx)->publish(w,f);
        });
    }

    // Raw excess is a child. Its own *relative* masks need the prefix
    // lengths of earlier excess fragments, independently of the digits.
    void additional(Worker& w,Carry run) {
        using Parts=tiles::Run<CarryMask>;
        auto local=[n=run.size](Worker& q,const Parts::Node* p,Size index,Size start,To<Support> done) {
            const auto h=pyramid_height(n);
            const auto max=ceil_div(p->size+(start&63),64);
            auto* claims=q.output.array<ClaimPair>(ceil_div(p->size,64)+p->leaves);
            Size count=0;
            Parts::each(p,index,start,[&](Size,Size base,const CarryMask& part) {
                for(auto bits:part.occupancy) {
                    if(bits) claims[count++]={base,bits};
                    base+=64;
                }
                part.owner->drop(q);
            });
            if(!count) {done(q,{});return;}
            MaskProjection op{q.output.array<MaskColumn>(h)};
            op.append(q.output,n,h,max,ClaimSource::Pairs,0,count,0,0,p->size);
            op.run(q,{reinterpret_cast<Byte*>(claims),count*sizeof(ClaimPair)},[=](Worker& r) {
                done(r,Placement{op.first,h}.release(Plain{r.output}));
            });
        };
        auto combine=[](Worker& q,Support l,Support r){l.merge(Plain{q.output},r);return l;};
        Parts::transform(w,run.root,0,0,32,local,combine,To<Support>::bind(w,[this,run](Worker& q,Support mask) {
            const auto parent=out.key;
            const bool live=run.data.size!=0;
            out.header(q,run.size,extent,{},true,live);
            out.append(q,SPAN_SUPPORT,mask.expose(Plain{q.output},run.size,live));
            out.append(q,SPAN_VALUES,run.data);
            out.key=parent;
            out.close(q);
            out.commit(q);
        }));
    }
    void publish(Worker& w,Fragment f) {
        values=f.digits.size;carry=f.extra.size;
        if(!values) {out.commit(w);return;}
        auto* key=w.output.array<U8>(10);
        const auto n=Size(number(key,id)-key);
        out.header(w,extent,clock,{key,n},false,true);
        out.append(w,SPAN_SUPPORT,f.support.expose(Plain{w.output},extent,true));
        out.append(w,SPAN_VALUES,f.digits);
        if(!carry) {out.close(w);out.commit(w);return;}
        additional(w,f.extra);
    }
};

struct Sink {
    enum Kind {BytesOnly,DictionaryIDs,Paired,Replay,TrainingWindow,ByteDestination,IDDestination};
    Kind kind=Paired;
    ActionViews* window=nullptr;
    std::span<U8> bytes{};
    std::span<U16> ids{},scopes{};
    bool spelling() const {return kind!=BytesOnly && kind!=ByteDestination;}
    bool keep_wire() const {return kind==Paired || kind==Replay || kind==BytesOnly;}
    void send(Worker& w,const Role& role,Size i,Size slots,const Vocab* v) const {
        if(kind==ByteDestination) {
            if(bytes.empty()) return; // owner supplies storage after sizing
            if(role.wire_offset>bytes.size() || role.source.size>bytes.size()-role.wire_offset)
                throw std::length_error("CCC byte destination");
            role.transfer(w,bytes.data()+role.wire_offset);
            return;
        }
        if(!spelling()) return;
        auto& x=role.words;
        U16* dst=nullptr;
        if(kind==IDDestination) {
            if(ids.empty()) return;
            if(x.dst>ids.size() || x.count>ids.size()-x.dst ||
                (!scopes.empty() && x.dst+x.count>scopes.size()))
                throw std::length_error("CCC ID destination");
            dst=ids.data()+x.dst;
        }
        auto done=[sink=*this,&role,i,slots,v](Worker& q,Size) {
            if(sink.kind==Replay) clodtok::Expansion{role.words.encoded,v}.into(q,role.decoded);
            if(!sink.keep_wire()) role.transfer(q);
            if(sink.kind!=TrainingWindow && sink.scopes.empty()) return;
            role.scoped(*v,[&](auto z,U16 scope) {
                if(sink.kind==TrainingWindow) {
                    const Size d=i/Disclosure::capacity;
                    sink.window->add(q,i,!d || d>slots?SIZE_MAX:(d-1)/2,role.kind,z,scope);
                } else {
                    tiles::transfer(q,{},{},sink.scopes.subspan(z.rank,z.items.size()),scope,
                                    [](Worker&){});
                }
            });
        };
        clodtok::place(w,*v,x,dst,To<Size>::bind(w,done));
    }
};

struct Publication {
    Disclosure root,end;
    Layer* layer;
    Size n,wire_bytes,id_count;
    Sink sink;
    Arena table;
    Disclosure& at(Size i) {return i==0?root:i==n+1?end:layer[i-1].out;}
    const Disclosure& at(Size i) const {return i==0?root:i==n+1?end:layer[i-1].out;}
    void publish(Worker& w,Size index,Extents start) {
        auto& d=at(index);
        for(Size i=0;i<d.length;++i) {
            auto& r=d.spans[i];
            r.wire_offset=start.bytes;r.words.dst=start.ids;
            start.bytes+=r.source.size;
            start.ids+=r.words.count;
            sink.send(w,r,index*Disclosure::capacity+i,n,d.dictionary);
        }
        if(index==n+1) {wire_bytes=start.bytes;id_count=start.ids;}
    }
    void open(Worker& w,Size layers,const Vocab* v,Sink target) {
        n=layers;sink=target;
        if(sink.kind==Sink::TrainingWindow) sink.window->open(Disclosure::capacity*(n+2));
        layer=zeros<Layer>(w.output,n);
        table.enter(w.output);
        auto* offsets=ordered_scan(table,w,n+2,Extents{},
            [](Worker& r,Arena&,Extents x,Extents y,auto publish) {
                publish(r,Extents{x.bytes+y.bytes,x.ids+y.ids});
            },
            [this](Worker& q,Size i,Extents offset,auto done){publish(q,i,offset);done(q);},
            [this](Worker& q){table.retire(q.output);});
        for(Size i=0;i<n+2;++i) {
            auto& d=at(i);
            d.index=i;d.owner=offsets;
            d.dictionary=sink.spelling()?v:nullptr;
            d.counted=[](void* p,Worker& q,Size index,Extents e) {
                static_cast<decltype(offsets)>(p)->supply(q,index,e);
            };
        }
    }
    template<class F> void visit(F send) const {
        for(Size index=0;index<n+2;++index) {
            const auto& d=at(index);
            for(Size j=0;j<d.length;++j) send(!index || index>n?SIZE_MAX:index-1,d.spans[j]);
        }
    }
    template<class F> void bytes(F send) const {
        visit([&](Size,const Role& r){r.bytes(send);});
    }
    template<class F> void ids(F send) const {
        visit([&](Size,const Role& r){r.words.emit(send);});
    }
    template<class F> void cuts(F send) const {
        for(Size i=0;i<n;i+=2) {
            const auto& d=at(i+(layer[i+1].values?2:1));
            if(!d.length) continue;
            const auto& last=d.spans[d.length-1];
            send(i/2,last.wire_offset+last.source.size,last.words.dst+last.words.count);
        }
    }
    template<class T> void write(Team& team,std::span<T> destination,std::span<U16> scopes={}) const {
        Sink target;
        if constexpr(std::is_same_v<T,U16>) {target.kind=Sink::IDDestination;target.ids=destination;target.scopes=scopes;}
        else {target.kind=Sink::ByteDestination;target.bytes=destination;}
        auto& w=team.resume();
        map_tiles(w,{n+2},[this,target](Worker& q,Size i) {
            const auto& d=at(i);
            for(Size j=0;j<d.length;++j) target.send(q,d.spans[j],i*Disclosure::capacity+j,n,d.dictionary);
        },[](Worker&){});
        team.finish();
    }
};

// The spatial ordinal maps each producer to its immediate neighbours.
// Only recipes and borrowed byte pointers cross an ordered fold.

struct Tracks {
    Arena pages;
    Track* first;
    Size size;
};
struct Scheme;
struct Neighbourhood {
    Scheme* owner;
    std::span<RankRow*> rows;
    Size pending,number;
    Arena ranks,staging;
    Readers readers;
    Tracks result{};
    Columns* columns=nullptr;
    Size pitch=0;
    MaskColumn* levels=nullptr;
    OctetsMap extra{};
    void combine(Worker&,Size);
    void publish(Worker&);
    void summarize(Worker& w);
    void order(Worker&,Ranked*,Size);
    void group(Worker&,Ranked*,Size,const Size*,Size);
    void arrive(Worker& w) {
        w.arrived(pending,[this](Worker& r) {
            r.submit(number,[this](Worker& q){summarize(q);});
        });
    }
};
struct Scheme {
    const Geometry* geometry;
    Publication* pub;
    U32 depth;
    U64 active_channels,through,occupied,air_payload;
    RankRow** grid;
    Size rows;
    Neighbours<Tracks> neighbours;

    // A merge touches only temporal addresses present in both operands.
    // Unrelated tracks pass through by reference. A consumed descriptor
    // table is returned to the last reader's cache at this join.
    static Tracks merge(void*,Worker& w,Tracks a,Tracks b) {
        if(!a.size) return b;
        if(!b.size) return a;
        Tracks r{};
        r.pages.enter(w.output);
        r.first=r.pages.array<Track>(a.size+b.size);
        Size i=0,j=0;
        while(i<a.size && j<b.size) {
            auto& x=a.first[i];auto& y=b.first[j];
            if(x.key<y.key) {r.first[r.size++]=x;++i;continue;}
            if(y.key<x.key) {r.first[r.size++]=y;++j;continue;}
            for(U32 c=0;c<4;++c) if(y.channel[c]) {
                if(x.channel[c]) x.channel[c]->merge(w,*y.channel[c]);
                else x.channel[c]=y.channel[c];
            }
            r.first[r.size++]=x;++i;++j;
        }
        while(i<a.size) r.first[r.size++]=a.first[i++];
        while(j<b.size) r.first[r.size++]=b.first[j++];
        a.pages.retire(w.output);b.pages.retire(w.output);
        return r;
    }
    struct SectionValue {
        Fragment data;
        U64 channels,high[4];
    };
    void disclose(Worker& w,Tracks tracks) {
        const auto& g=*geometry;
        const auto n=g.n>1?g.height+2:1;
        auto* pending=w.output.make<Size>(Size(n));
        auto* parts=w.output.array<SectionValue>(n);
        auto* pages=w.output.make<Arena>(tracks.pages);
        Size first=0;
        auto submit=[&](U32 j,U32 id,const Section& section,U32 end) {
            auto lo=first,hi=tracks.size;
            while(lo<hi) {
                const auto mid=lo+(hi-lo)/2;
                if(tracks.first[mid].key<end) lo=mid+1;else hi=mid;
            }
            Range range{first,lo};
            first=lo;
            auto complete=To<SectionValue>::bind(w,[=,this,slot=section.slot](Worker& q,SectionValue x) {
                parts[j]=x;
                pub->layer[id].order.offer(q,slot,x.data);
                q.arrived(*pending,[=,this](Worker& lane) {
                    U64 high[4]{};
                    for(Size i=0;i<n;++i) {
                        active_channels+=parts[i].channels;
                        for(U32 c=0;c<4;++c) high[c]=std::max(high[c],parts[i].high[c]);
                    }
                    for(auto finish:high) through+=finish;
                    pages->retire(lane.output);
                });
            });
            tiles::adjacent(w,range,4,
              [this,rows=tracks.first](Worker& q,Range r,To<SectionValue> out) {
                SectionValue part{};
                for(auto i=r.lo;i<r.hi;++i) {
                    auto& x=rows[i];
                    U32 tick=x.key?geometry->pivot[x.key-1].tick:0;
                    for(U32 c=0;c<4;++c) if(x.channel[c]) {
                        ++part.channels;part.high[c]=std::max(part.high[c],U64(tick)+1);
                        part.data.merge(q,*x.channel[c]);
                    }
                }
                out(q,part);
              },[](Worker& q,SectionValue a,SectionValue b) {
                a.data.merge(q,b.data);a.channels+=b.channels;
                for(U32 c=0;c<4;++c) a.high[c]=std::max(a.high[c],b.high[c]);
                return a;
              },complete);
        };
        submit(0,2*depth,*g.domain[2*depth].head,1);
        if(g.n>1) for(U32 d=0;d<=g.height;++d) {
            const auto& part=*g.basis[d*(g.depth+1)+depth];
            submit(d+1,2*std::max(depth,d)+1,part,1+part.first+part.count);
        }
    }
    void bind(Worker& w,const Geometry& g,Publication& publication,U32 d,Size capacity) {
        geometry=&g;pub=&publication;depth=d;
        grid=w.output.array<RankRow*>(capacity);
    }
    void launch(Worker& w) {
        if(!rows) {disclose(w,Tracks{});return;}
        const auto grain=hardware().l1/8;
        const auto record=sizeof(Ranked)+sizeof(Result)+sizeof(U64);
        const Size max_rows=std::max<Size>(1,grain/16);
        const Size span=std::clamp<Size>(hardware().share/(record*geometry->n),1,max_rows);
        auto n=ceil_div(rows,span);
        neighbours.open(w.output,n,this,merge,[](void* s,Worker& r,Tracks result) {
            static_cast<Scheme*>(s)->disclose(r,result);
        });
        for(Size j=0;j<n;++j) {
            const auto first=j*span,count=std::min(rows-first,span);
            auto* node=w.output.make<Neighbourhood>(this,std::span<RankRow*>(grid+first,count),count,j);
            for(auto* r:node->rows) r->neighbours=node;
        }
    }
};

inline void Neighbourhood::summarize(Worker& w) {
    const auto& g=*owner->geometry;
    auto& slab=w.team->pages();
    Size n=0,parts=0;
    for(auto* row:rows) {
        n+=row->results.size();
        parts+=!row->results.empty();
    }
    staging.enter(w.output);
    if(!n) {order(w,nullptr,0);return;}
    auto* ranges=staging.array<RankSegment>(parts);
    Size cursor=0,head=0;
    for(auto* row:rows) if(!row->results.empty()) {
        const auto base=(byte_offset(slab,row->results.data())>>3)-2*cursor;
        cursor+=row->results.size();
        ranges[head++]={base,row->interval.base,cursor};
    }
    Directory::index(w,staging,ranges,parts,n,[this,&g,n,ranges](Worker& q,SpanIndex* index) {
        staging.enter(q.output);
        auto* selected=staging.make<Records>();
        selected->open(q,staging,n,index,ranges,g.position);
        selected->select<Ranked>(q,staging,[this](Worker& r,Ranked* items,Size live){
            order(r,items,live);
        });
    });
}
inline void Neighbourhood::order(Worker& w,Ranked* items,Size live) {
    const auto& g=*owner->geometry;
    readers={1,this,[](void* ctx,Worker& lane) {
        auto* n=static_cast<Neighbourhood*>(ctx);
        n->ranks.retire(lane.output);
    }};
    for(auto* row:rows) {
        auto* p=row->owner;
        w.arrived(p->fragments,[p](Worker& q){p->labels.retire(q.output);});
    }
    if(!live) {publish(w);return;}
    std::atomic_ref<U64>(owner->occupied).fetch_add(live,std::memory_order_relaxed);
    staging.enter(w.output);
    Order::by_key(w,staging,items,live,std::bit_width(g.n-1),
        [this,live](Worker& q,Ranked* sorted) {
            if(sorted[0].tick==sorted[live-1].tick) {
                Size limits[]={0,live};
                group(q,sorted,live,limits,1);
                return;
            }
            staging.enter(q.output);
            auto* boundaries=staging.make<Records>();
            boundaries->open(q,staging,live,sorted);
            boundaries->select<Size>(q,staging,[=,this](Worker& r,Size* starts,Size count){
                group(r,sorted,live,starts,count);
            });
        });
}
inline void Neighbourhood::group(Worker& w,Ranked* items,Size live,const Size* starts,Size entries) {
    const auto& slab=w.team->pages();
    staging.enter(w.output);
    result.pages.enter(w.output);
    result.first=result.pages.array<Track>(entries);
    result.size=entries;
    columns=staging.array<Columns>(entries);
    for(Size j=0;j<entries;++j) {
        const Size start=starts[j],count=starts[j+1]-start;
        columns[j]={byte_offset(slab,items+start),count};
        columns[j].column=pitch;
        pitch+=12*ceil_div(count,16);
        result.first[j]={items[start].tick,{}};
    }
    const Size count_bytes=live*(sizeof(Ranked)+sizeof(RankWord))+entries*sizeof(Columns);
    if(count_bytes<=hardware().l1) {
        for(Size j=0;j<entries;++j) inventory(slab,borrow(slab,columns+j,1,sizeof(Columns)/8,8),{});
        combine(w,live);return;
    }
    RowPool::offer_tiled(w,Kernel::ChannelCount,inventory,columns,entries,live,
                   count_bytes,12*live,
                   [this,live](Worker& q){combine(q,live);},nullptr,pitch);
}
static inline U32 level_height(const Geometry& g,U32 d,U32 key) {
    return pyramid_height(g.domain[g.layer(d,key?g.pivot[key-1].tick:0)].extent);
}
inline void Neighbourhood::combine(Worker& w,Size live) {
    ranks.enter(w.output);
    const auto& slab=w.team->pages();
    const auto& g=*owner->geometry;
    const auto d=owner->depth;
    Size total=0,n=0,parts=0,air_bytes=0;
    for(Size i=0;i<result.size;++i) {
        auto& p=columns[i];
        const auto h=level_height(g,d,result.first[i].key);
        Size bytes=0;
        for(U32 c=0;c<4;++c) {
            bytes+=p.digits[c]+p.more[c];
            if(p.digits[c]) n+=h;
            parts+=p.more[c]!=0;
        }
        air_bytes+=p.output;
        p.output=byte_offset(slab,ranks.array<U8>(bytes));
        total+=bytes;
    }
    staging.enter(w.output);
    if(air_bytes) std::atomic_ref<U64>(owner->air_payload).fetch_add(air_bytes,std::memory_order_relaxed);
    levels=staging.array<MaskColumn>(n);
    extra.rows=staging.array<OctetRow>(parts);
    MaskProjection masks{levels};
    auto start=columns[0].input;
    for(Size i=0;i<result.size;++i) {
        const auto& p=columns[i];
        const auto k=result.first[i].key;
        const auto t=k?g.pivot[k-1].tick:0;
        const auto extent=g.domain[g.layer(d,t)].extent;
        const auto base=g.address(d,t),width=g.axis[d].width;
        const auto h=pyramid_height(extent);
        const auto domain=records(slab,p);
        const auto span=domain.back().base-domain.front().base+16;
        auto* cursor=slab.data()+p.output;
        for(U32 c=0;c<4;++c) if(p.digits[c]) {
            cursor+=p.digits[c];
            if(p.more[c]) extra.append(ranks,cursor,p.more[c]);
            cursor+=p.more[c];
            masks.append(ranks,extent,h,std::min<Size>(p.count*2,p.digits[c]),
                         ClaimSource::Channel,p.input-start,p.count,base+c*width,c,span);
        }
    }
    const Size place_bytes=live*(sizeof(Ranked)+sizeof(RankWord))+result.size*sizeof(Columns)+2*total;
    if(place_bytes<=hardware().l1) {
        const auto* raw=slab.data()+start;
        for(Size i=0;i<result.size;++i) weave(slab,borrow(slab,columns+i,1,sizeof(Columns)/8,8),{});
        for(Size i=0;i<parts;++i) OctetsMap::apply(slab,borrow(slab,extra.rows+i,1,sizeof(OctetRow)/8,8),{});
        for(Size i=0;i<masks.count;++i) MaskProjection::project(raw,slab,masks.first[i]);
        publish(w);return;
    }
    pending=2;
    auto done=[this](Worker& q){q.arrived(pending,[this](Worker& r){publish(r);});};
    RowPool::offer_tiled(w,Kernel::ChannelPlace,weave,columns,result.size,total,
                   place_bytes,
                   16*live+2*total,[this,done](Worker& q){extra.run(q,done);},nullptr,pitch);
    masks.run(w,{slab.data()+start,live*sizeof(Ranked)},done);
}
inline void Neighbourhood::publish(Worker& w) {
    ranks.enter(w.output);
    const auto& g=*owner->geometry;
    const auto d=owner->depth;
    auto* level=levels;
    auto* more=extra.rows;
    for(Size i=0;i<result.size;++i) {
        auto& x=result.first[i];
        x.disclose(w,level,level_height(g,d,x.key),columns[i],more,readers);
    }
    staging.retire(w.output);
    for(auto* row:rows) row->owner->users.drop(w);
    readers.drop(w);
    owner->neighbours.offer(w,number,result);
}

struct RankPlan {
    Scheme* groups;
    void build(Worker& w,TimeGrid& input,Publication& pub,U64 clock) {
        const auto& g=*input.geometry;
        groups=zeros<Scheme>(w.output,g.depth+1);
        for(Size i=0;i<g.layers;++i) pub.layer[i].open(w.output,i,g.domain[i],clock);
        for(Size i=0;i<g.layers;++i) if(!g.domain[i].slots) pub.layer[i].out.commit(w);
        for(auto* space=input.first;space;space=space->parent) {
            auto d=space->depth;
            auto levels=std::min(d,steps);
            for(U32 y=0;y<space->rows;++y) {
                const auto& line=space->lines[y];
                for(U32 i=0;i<line.n;++i) {
                    auto& slot=line.slots[i];
                    auto* p=slot.dest=w.output.make<Projected>();
                    ranks(g,slot.owner,[&](U32 j,Rank rank) {
                        p->row[j]=w.output.make<RankRow>();
                        p->row[j]->interval=rank;
                        p->row[j]->owner=p;
                        ++p->fragments;
                    });
                    p->init();
                }
            }
            for(U32 k=0;k<levels;++k) {
                auto& layer=groups[d-k];
                layer.bind(w,g,pub,d-k,space->squares*(3*side>>(k+1)));
                for(U32 phase=0;phase<2;++phase) {
                    const U32 split=first_row(k)+(side>>(k+1));
                    const auto start=phase?split:first_row(k),stop=phase?first_row(k+1):split;
                    for(U32 y=0;y<space->rows;++y) {
                        const auto& line=space->lines[y];
                        for(U32 j=start;j<stop;++j) for(U32 x=0;x<line.n;++x)
                            if(auto* row=line.slots[x].dest->row[j]) layer.grid[layer.rows++]=row;
                    }
                }
                layer.launch(w);
            }
            if(!space->parent) {
                groups[0].bind(w,g,pub,0,1);
                groups[0].grid[groups[0].rows++]=space->lines[0].slots[0].dest->row[root_slot];
                groups[0].launch(w);
            }
        }
    }
    static void publish(Worker& w,Square& tile) {
        for(auto* r:tile.dest->row) if(r) r->neighbours->arrive(w);
    }
};

// A ready row names a span of occupied sites in the original pages.
// Only its position in a physical submission depends on arrival order.
// Its coefficient addresses and disclosure rank come from the parser.

struct Machine {
    struct Batch {
        std::span<Square*> members;
        Arena table;
        Projector projector;
        RunStats& cost() {return members.front()->tally.device;}
    };
    Devices* engines;
    const Geometry* geometry;
    struct Member {Square* square;Member* next;};
    struct Ready {
        Machine* machine;
        Size size,sites;
        Member *first,*last;
        static void merge(Ready& a,const Ready& b) {
            a.last->next=b.first;a.last=b.last;
            a.size+=b.size;a.sites+=b.sites;
        }
        bool compatible(const Ready& b) const {return machine==b.machine;}
        bool full() const {
            return sites*sizeof(LiftSite)+size*sizeof(Member)>=hardware().share;
        }
    };
    bool observe;

    void open(Worker&,TimeGrid& grid,Devices& devices,bool audit) {
        engines=&devices;geometry=grid.geometry;observe=audit;
        grid.context=this;
        grid.on_lift=[](void* ctx,Worker& r,Square& s){
            auto& self=*static_cast<Machine*>(ctx);
            auto* member=r.output.make<Member>(&s,nullptr);
            coalesce(r,Kernel::Lift,Ready{&self,1,s.lanes,member,member},[](Worker& w,Ready group){
                auto* b=w.output.make<Batch>();
                auto** members=w.output.array<Square*>(group.size);
                b->members={members,group.size};
                for(auto* p=group.first;p;p=p->next) *members++=p->square;
                auto* machine=group.machine;
                machine->lift(w,*b,group.sites);
            });
        };
    }

    static void publish(Worker& w,Batch& batch) {
        batch.table.retire(w.output);
        for(auto* s:batch.members) {
            s->consumed(w);
            RankPlan::publish(w,*s);
        }
    }
    void project(Worker& w,Batch& b) {
        b.table.retire(w.output);
        b.table.enter(w.output);
        for(auto* s:b.members) for(auto& sig:s->signals) sig.inputs.retire(w.output);
        b.projector.begin(w,*geometry,b.members,b.table,observe,
            [this,&b](Worker& q){contract(q,b);});
    }
    // Each source interval is a single projection domain. A tensor
    // slice ends between intervals so every child sees all points in
    // its temporal support, with an unchanged logical measurement rank.
    void contract(Worker& w,Batch& b) {
        auto& p=b.projector;
        if(!p.nr) {publish(w,b);return;}
        auto segments=borrow(w.team->pages(),p.clocks,p.nc,sizeof(ClockRow)/8,8);
        const auto product=geometry->wide?Kernel::Wide:Kernel::Project;
        const ClockRow zero{};
        auto endpoint=[&](Size i)->const ClockRow& {return i?p.clocks[i-1]:zero;};
        auto column=[&](Size i) {
            const auto& a=endpoint(i);return a.column+a.first+a.sources;
        };
        auto grid=[&](Range x,Size bytes) {
            return Devices::row_grid(endpoint(x.hi).targets-endpoint(x.lo).targets,bytes,
                                     p.x.strides[0]+p.y.strides[0]);
        };
        auto price=[&](Range x) {
            const auto& a=endpoint(x.lo);
            const auto& z=endpoint(x.hi);
            const Size n=z.targets-a.targets;
            if(!n) return Demand{};
            const Size ops=z.operations-a.operations,columns=column(x.hi)-column(x.lo);
            const Size input=(sizeof(Measurement)+2*sizeof(U64))*n+
                             sizeof(Point)*columns+sizeof(Quad)*(z.quads-a.quads);
            Demand d{product,ops,input,(geometry->wide?8:2)*ops};
            d.parallelism=std::min(grid(x,input).groups(),w.team->size());
            d.columns=columns;
            return d;
        };
        auto fit=[&](Range x,Size pitch) {
            Size limit=column(x.lo)+pitch,lo=x.lo,hi=x.hi;
            while(hi-lo>1) {
                auto mid=lo+(hi-lo)/2;
                if(column(mid)<=limit) lo=mid;else hi=mid;
            }
            return Range{x.lo,lo};
        };
        Size* pending=nullptr;
        engines->pool.schedule(Range{0,p.nc},price,fit,
          [](Range& rest,Range prefix){rest.lo=prefix.hi;},
          [&](Range x,Demand d,Router::Route route,bool cut) {
            if(cut) {
                if(!pending) pending=w.output.make<Size>(Size(1));
                std::atomic_ref<Size>(*pending).fetch_add(1,std::memory_order_relaxed);
            }
            const auto& a=endpoint(x.lo);
            const auto& z=endpoint(x.hi);
            const Size terms=z.products-a.products,slots=z.capacity-a.capacity;
            Operation op{product,nullptr,0,d.lanes};
            op.segments=slice(segments,x.lo,0,x.hi-x.lo,segments.sizes[1]);
            op.columns=d.columns;
            auto measures=slice(p.x,a.targets,0,z.targets-a.targets,p.x.sizes[1]);
            engines->rows(w,measures,p.y,route,op,grid(x,d.bytes),Projector::contract,
                [&b,pending,terms,slots,n=measures.sizes[0],bytes=d.bytes](Worker& q,const Operation& result) {
                    auto& cost=b.cost();
                    auto add=[&](uint64_t& x,uint64_t n) {
                        if(pending) std::atomic_ref<uint64_t>(x).fetch_add(n,std::memory_order_relaxed);
                        else x+=n;
                    };
                    if(result.engine==Engine::Vector) {
                        add(cost.cpu_products,terms);
                        add(cost.cpu_wide_lanes,result.lanes);
                    } else {
                        add(cost.gpu_products,terms);
                        add(cost.gpu_lanes,result.lanes);add(cost.q32_slots,slots);
                        add(cost.q32_rows,n);add(cost.q32_inputs,bytes);
                        add(cost.gpu_calls,1);add(cost.gpu_ns,result.ns);
                    }
                    if(!pending || std::atomic_ref<Size>(*pending).fetch_sub(1,std::memory_order_acq_rel)==1)
                        publish(q,b);
                });
        });
    }
    static void lift_row(const Pages& slab,BufferView view,BufferView) {
        auto& r=*row<LiftRun>(slab,view,0);
        auto* cells=reinterpret_cast<LiftSite*>(slab.data()+r.offset);
        U32 head=0,mask[3]{},channels[3]{},n[3]{};
        auto* rows=reinterpret_cast<Sample*>(slab.data()+r.target);
        auto* values=reinterpret_cast<Quad*>(slab.data()+r.target+8*r.values);
        const U32 width=std::popcount(r.starts);
        const auto output=r.values?0:rows->source;
        Digits digits[3];
        if(!r.values) for(auto& d:digits) d.begin();
        for(U32 m=r.starts;m;m&=m-1) {
            const auto bit=m&-m,tail=m&(m-1);
            const auto span=r.columns&((tail&-tail)-bit);
            auto& cell=cells[head++];
            auto eval=[&](unsigned t) {
                std::array<int,16> x;
                for(unsigned i=0;i<16;++i) x[i]=U8(cell.pair[i/4]>>(32*t+8*(i%4)));
                return lift_round(lift_linear(x),[](int a,unsigned s){return a>>s;});
            };
            auto a=eval(0),b=eval(1);
            for(unsigned j=0;j<3;++j) {
                Quad quad;
                for(unsigned c=0;c<4;++c) quad[c]=int16_t(b[4*j+c]-a[4*j+c]);
                if(!std::bit_cast<U64>(quad)) continue;
                mask[j]|=span;
                for(auto v:quad) channels[j]+=(v!=0)*std::popcount(span);
                if(r.values) values[j*width+n[j]++]=quad;
                else for(auto m=span;m;m&=m-1)
                    for(U32 c=0;c<4;++c) digits[j].add(std::countr_zero(m),c,quad[c]);
            }
        }
        for(U32 j=0;j<3;++j) {
            const auto at=r.values?byte_offset(slab,values+j*width):
                                output+j*spatial_stride(std::popcount(r.columns));
            if(!r.values) digits[j].pack(slab.data()+at);
            rows[j*r.stride]={r.tick,U16(r.values?(r.starts&mask[j]):0),U16(channels[j]),
                              (at<<16)|mask[j]};
        }
    }
    static void layout(const Pages& slab,BufferView x,BufferView) {
        const auto& a=*row<LiftLayout>(slab,x,0);
        auto at=[&](Size p){return slab.data()+p;};
        const auto* input=reinterpret_cast<const SiteRun*>(at(a.runs));
        auto* label=reinterpret_cast<Sample*>(at(a.labels));
        auto* front=reinterpret_cast<LiftRun*>(at(a.front));
        auto* back=reinterpret_cast<LiftRun*>(at(a.back));
        auto digits=a.digits;
        U32 left=a.left,right=a.right;
        for(U32 j=0;j<a.count;++j) {
            auto source=input[j];
            U32 width=std::popcount(source.starts);
            bool solo=(a.direct>>j)&1;
            auto i=solo?left:right-width;
            auto* out=solo?front++:--back;
            auto skip=solo?0:2*(3*a.count-j)+3*(a.right-right);
            *out={source.offset,i,source.starts,source.columns,a.labels+j*sizeof(Sample),
                  source.tick,U16(a.count),U16(skip)};
            if(solo) {
                label[j].source=digits;digits+=source.digit_bytes();
                left+=width;
            } else right-=width;
        }
    }
    void lift(Worker& w,Batch& b,Size sites) {
        for(auto* s:b.members) s->dest->pages.enter(w.output);
        if(!sites) {project(w,b);return;}
        b.table.enter(w.output);
        auto& slab=w.team->pages();
        Size n=0,ng=0;
        for(auto* s:b.members) for(auto& sig:s->signals) {
            n+=sig.runs;ng+=sig.groups_count;
        }
        auto* runs=b.table.array<LiftRun>(n);
        auto* map=b.table.array<LiftLayout>(ng);
        U32 left=0,right=U32(sites),columns=0;
        auto* front=runs;
        auto* back=runs+n;
        auto* next=map;
        for(auto* s:b.members) for(auto& sig:s->signals) {
            auto& arena=observe?w.output:s->dest->pages;
            auto digits=sig.digits?byte_offset(slab,arena.get(sig.digits,alignof(RankWord))):0;
            for(auto* p=sig.groups;p;p=p->next) {
                auto a=p->sizes;
                *next++={byte_offset(slab,p->runs.data()),byte_offset(slab,p->labels),
                         digits,byte_offset(slab,front),byte_offset(slab,back),a.direct,
                         left,right,a.count,columns};
                auto count=std::popcount(a.direct);
                front+=count;back-=a.count-count;
                digits+=digit_unit*a.digit_units;
                left+=a.sites-a.temporal;right-=a.temporal;
                columns+=3*ceil_div(a.count,16);
            }
        }
        const auto bytes=ng*sizeof(LiftLayout)+n*(sizeof(SiteRun)+sizeof(LiftRun));
        RowPool::offer_tiled(w,Kernel::Layout,layout,map,ng,n,bytes,n*16,
            [this,&b,runs,n,sites,solo=Size(front-runs)](Worker& q) {
                apply_lift(q,b,runs,n,sites,solo);
            },nullptr,columns);
    }
    void apply_lift(Worker& w,Batch& b,LiftRun* runs,Size n,Size sites,Size solo) {
        auto& slab=w.team->pages();
        auto x=borrow(slab,runs,n,4,8);
        Operation op{Kernel::Lift,nullptr,0,sites};
        op.isolated_rows=solo;
        engines->lift_grid(w,x,op,lift_row,
          [this,&b](Worker& q,const Operation& result) {
            b.cost().cpu_color+=result.vector_sites;
            b.cost().air_color+=result.lanes-result.tensor_sites-result.vector_sites;
            b.cost().ane_color+=result.tensor_sites;
            b.cost().ane_lanes+=result.planes*engines->spatial;
            if(result.planes) {
                b.cost().ane_calls+=result.planes;
                b.cost().ane_ns+=result.ns;
                b.cost().ane_submit_ns+=result.submit_ns;
                b.cost().gather_ns+=result.gather_ns;
                b.cost().ready_ns+=result.ready_ns;
                b.cost().queue_ns+=result.queue_ns;
                b.cost().reply_ns+=result.reply_ns;
                b.cost().scatter_ns+=result.scatter_ns;
            }
            project(q,b);
        });
    }
};

// One field transformation. Input, page lifetimes and sink choice are
// explicit operands. No intermediate CCC document crosses this boundary.

struct Release {
    Bytes source;
    const Vocab* dictionary=nullptr;
    bool observe=false;
};
struct Graph {
    Source source;
    Geometry g;
    TimeGrid grid;
    RankPlan plan;
    Machine machine;
    Publication publication;
    Size clock_size;

    void disclose_clock(Worker& w) {
        auto& pub=publication;
        const auto& [head,frame,width,height,background,loops,size,indices]=source;
        auto* b=w.output.array<U8>(32+3*Size(size));
        auto* p=b;
        for(U32 v:{width,height,size,loops,1u,100u}) p=number(p,v);
        for(auto* f=head;f;f=f->next) p=number(p,f->delay);
        static constexpr U8 tag[]={'H','C','0','1'};
        clock_size=Size(p-b);
        pub.root.put(w,SPAN_HEADER,{kMagic,4});
        // The positive clock numerator already proves nonempty payload.
        // Inherited scopes do not require the finished body.
        pub.root.header(w,clock_size,0,tag,false,true);
        pub.root.payload(w,{b,clock_size});
        for(Size i=1;i<=pub.n+1;++i) pub.at(i).key=pub.root.key;
        pub.end.close(w);
        pub.root.commit(w);
        pub.end.commit(w);
    }
    void start(Worker& w,Release release,Sink sink,Devices& devices) {
        source.parse_view(w,release.source);
        g.build(w.output,source.width,source.height,source.size);
        grid.plan(w,source,g);
        machine.open(w,grid,devices,release.observe);
        publication.open(w,g.layers,release.dictionary,sink);
        disclose_clock(w);
        plan.build(w,grid,publication,clock_size);
        grid.expand(w);
    }
    Metrics report() const {
        Metrics result{};
        for(auto* space=grid.first;space;space=space->parent)
            for(U32 y=0;y<space->rows;++y) {
                const auto& line=space->lines[y];
                for(U32 x=0;x<line.n;++x) result+=line.slots[x].tally;
            }
        // Each measurement writes an eight-byte rank pointer and its
        // four-byte length receipt, including empty results.
        result.device.q32_outputs=(sizeof(U64)+sizeof(U32))*result.device.q32_rows;
        for(U32 d=0;d<=g.depth;++d) {
            result.packets+=plan.groups[d].occupied;
            result.device.q32_outputs+=plan.groups[d].air_payload;
        }
        return result;
    }
    // The independent projection report consumes changes in tick,
    // spatial-rank order. Only that consumer requests these references.
    template<class F> void observations(Worker& w,F visit) const {
        struct Ref {U32 tick;U64 base;const RankWord* word;};
        Team::Scratch scratch(*w.team);
        auto result=w.output.array<std::span<const Ref>>(g.depth+1);
        for(U32 d=0;d<=g.depth;++d) {
            const auto& group=plan.groups[d];
            Size n=0;
            for(Size i=0;i<group.rows;++i) n+=group.grid[i]->observed.size();
            auto* items=w.output.array<Ref>(n);
            Size used=0;
            for(Size i=0;i<group.rows;++i) {
                const auto& row=*group.grid[i];
                for(const auto& v:row.observed)
                    if(v.bytes) items[used++]={v.tick,row.interval.base,&v.word()};
            }
            Order::by_key(w,w.output,items,used,std::bit_width(g.n-1),
                [=](Worker&,Ref* sorted){result[d]={sorted,used};});
        }
        w.team->finish();
        for(U32 d=0;d<=g.depth;++d)
            for(const auto& r:result[d]) visit(d,r.tick,r.base,*r.word);
    }
};

inline const Graph& issue(Release input,Sink sink,Team& team) {
    if(sink.spelling() && !input.dictionary) throw std::invalid_argument("dictionary required for ID sink");
    auto& engine=tiles::devices();
    auto& w=team.begin(sink.kind==Sink::TrainingWindow?&sink.window->retained.pages():nullptr);
    auto* graph=w.output.make<Graph>();
    team.share(engine.supply);
    w.submit(w.id,[graph,input,sink,&engine](Worker& lane){graph->start(lane,input,sink,engine);});
    return *graph;
}
inline const Graph& encode(Release input,Sink sink,Team& team=Team::local()) {
    auto& graph=issue(input,sink,team);
    team.finish();
    return graph;
}
} // namespace cca::field::program
