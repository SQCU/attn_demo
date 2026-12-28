// Flat JAX/XLA-dialect BufferView (memref) tile DAG for CCA3 Bricken field
// enclosures (ccctok) and CCV1 dictionary actions (clodtok). Zero multi-layer
// OOP wrappers, zero CPU-only bypass loops, zero target-specific SIMD.
#pragma once
#include "../clodtok.h"
#include <array>
#include <cmath>
#include <numbers>

namespace cca::field::program {
using namespace tiles;

using Size=std::size_t;
using Bytes=tiles::Bytes;
using Quad=std::array<int16_t,4>;
using Sample=Point;

template<class T> inline T* zeros(Arena& a,Size n) {
    auto* p=a.array<T>(n);
    std::fill_n(p,n,T{});
    return p;
}

struct Metrics {
    U64 painted=0,lifted=0,representatives=0,changes=0,products=0,packets=0,restored=0;
    tiles::RunStats device{};
    Metrics& operator+=(const Metrics& m) {
        device+=m.device;
        painted+=m.painted;lifted+=m.lifted;representatives+=m.representatives;changes+=m.changes;
        products+=m.products;packets+=m.packets;restored+=m.restored;
        return *this;
    }
};

// Contiguous source incidence and monotonic (depth, temporal-key) -> group_id
// bijection so every CCA3 layer packs directly into contiguous slab slices.
struct Pivot { U32 tick,lo,hi,depth,rank; };
struct Link { I64 weight;U32 target; };
struct Axis { U32 x,y;U64 width; };
struct Section { Section* next;U64 base,limit;U32 d,first,count,slot; };
struct Domain { Section *head,*tail;U64 extent;U32 slots; };

struct Geometry {
    U32 n=0,depth=0,height=0,num_groups=0;
    Axis* axis=nullptr;
    U32* position=nullptr;
    Pivot* pivot=nullptr;
    std::span<Link>* incoming=nullptr;
    Domain* domain=nullptr;
    Section** basis=nullptr;
    U32 *group_id=nullptr,*group_tick=nullptr,*group_depth=nullptr;
    U32 *layer_g_lo=nullptr,*layer_g_hi=nullptr;
    U64* group_meta=nullptr;
    Size layers=0,filter_words=0;
    bool wide=false;

    struct Analysis {
        const I64* weight;
        U32 begin,depth,bytes,parent=no_clock;
    };
    Analysis* analysis=nullptr;
    FilterSpan* supports=nullptr;

    U32 layer(U32 d,U32 tick) const {
        return tick?2*std::max(d,pivot[position[tick]].depth)+1:2*d;
    }
    U64 address(U32 d,U32 tick) const {
        if(!tick) return 0;
        const auto& p=pivot[position[tick]];
        return basis[p.depth*(depth+1)+d]->base+4*axis[d].width*p.rank;
    }
    bool isolated(U32 t) const {
        return analysis[t].weight==analysis[0].weight && incoming[t].empty();
    }
    U32 tick(const Section& p,U32 j,U32 id) const {
        return id&1 ? pivot[p.first+j].tick : 0;
    }
    static constexpr I64 unit=I64(1)<<32;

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
        pivot=n>1?a.array<Pivot>(n-1):nullptr;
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
        num_groups=(depth+1)*n;
        group_id=a.array<U32>(num_groups);
        group_tick=a.array<U32>(num_groups);
        group_depth=a.array<U32>(num_groups);
        group_meta=a.array<U64>(num_groups*2);
        layer_g_lo=a.array<U32>(layers);
        layer_g_hi=a.array<U32>(layers);
        U32 gid=0;
        for(U32 id=0;id<layers;++id) {
            layer_g_lo[id]=gid;
            for(auto* sec=domain[id].head;sec;sec=sec->next) {
                for(U32 r=0;r<sec->count;++r) {
                    const U32 k=(id&1)?(1+sec->first+r):0;
                    const U32 t=k?pivot[k-1].tick:0;
                    group_id[sec->d*n+k]=gid;
                    group_tick[gid]=t;
                    group_depth[gid]=sec->d;
                    group_meta[gid*2+0]=address(sec->d,t);
                    group_meta[gid*2+1]=axis[sec->d].width;
                    ++gid;
                }
            }
            layer_g_hi[id]=gid;
        }
    }
};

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
struct Rank { U32 depth;U64 base; };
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

// Compact rank word and zigzag-nonzero digit packer shared by pool lowerings.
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

// GIF89a descriptor parser into flat BufferView metadata. Zero pixel loops.
constexpr U32 transparent_white=0x00ffffffu;
inline U32 le16(const U8* p) {return load_le16(p);}
inline U32 interlace_row(U32 l,U32 h) {
    const U32 p0=(h+7)/8,p1=p0+(h+3)/8,p2=p1+(h+1)/4;
    if(l<p0) return l*8;
    if(l<p1) return (l-p0)*8+4;
    if(l<p2) return (l-p1)*4+2;
    return (l-p2)*2+1;
}
struct Palette {
    const U8* base=nullptr;
    U32 count=0;
    U32 at(U32 i) const {
        const auto* p=base+3*i;
        return 0xff000000u|(U32(p[0])<<16)|(U32(p[1])<<8)|p[2];
    }
};
struct FrameMeta {
    U32 x,y,width,height,right,bottom,start,stop;
    U32 code_bits,dispose,delay,transparent,outside_bg;
    bool interlaced;
    Palette colors;
    Size data_off,encoded;
    U8* lengths;
    U32 num_blocks;
};
struct SourceInfo {
    U32 width=0,height=0,background=0,loops=0,size=0;
    U64 indices=0,skipped=0,runs=0;
    FrameMeta* frames=nullptr;
    const Port* raw_port=nullptr;

    void parse(Worker& w,Bytes input) {
        auto& a=w.output;
        auto view=borrow(w.team->pages(),input.data(),input.size(),1,1);
        raw_port=a.make<Port>(bind_port(w,view,input.data()));
        Bytes cur=input;
        auto take=[&](Size cnt) {
            if(cnt>cur.size()) throw std::invalid_argument("short indexed source");
            auto* p=cur.data();cur=cur.subspan(cnt);return p;
        };
        auto byte=[&]()->U32{return *take(1);};
        auto table=[&](U32 flags)->Palette {
            if(!(flags&128)) return {};
            U32 n=2u<<(flags&7);
            return {take(3*n),n};
        };
        auto* file=take(13);
        if(std::memcmp(file,"GIF",3)) throw std::invalid_argument("expected indexed GIF stream");
        width=le16(file+6);height=le16(file+8);
        if(!width || !height) throw std::invalid_argument("empty canvas");
        const auto global=table(file[10]);
        background=file[11]<global.count?global.at(file[11]):transparent_white;
        U32 transparent=256,dispose=0,delay=0;
        List<FrameMeta> list{&a};
        for(;;) {
            auto label=byte();
            if(label==0x3b) break;
            if(label==0x21) {
                U32 tag=byte(),len=byte();
                const auto* data=take(len);
                if(tag==1) {transparent=256;dispose=delay=0;}
                if(tag==0xf9 && len==4) {
                    transparent=(data[0]&1)?data[3]:256;
                    dispose=(data[0]>>2)&7;delay=le16(data+1);
                }
                if(tag==0xff && len==11 && (!std::memcmp(data,"NETSCAPE2.0",11) ||
                                            !std::memcmp(data,"ANIMEXTS1.0",11))) {
                    len=byte();auto* app=take(len);
                    if(len==3 && *app==1) loops=le16(app+1)+1;
                }
                if(len) while(auto n=byte()) take(n);
                continue;
            }
            if(label!=0x2c) throw std::invalid_argument("unknown indexed block");
            const auto* d=take(9);
            FrameMeta f{};
            f.x=le16(d);f.y=le16(d+2);f.width=le16(d+4);f.height=le16(d+6);
            if(!f.width || !f.height) throw std::invalid_argument("empty graphic");
            f.right=std::min(width,f.x+f.width);
            f.bottom=std::min(height,f.y+f.height);
            if(f.x<f.right && f.y<f.bottom) {
                f.start=f.y/side;f.stop=U32(ceil_div(f.bottom,side));
            }
            f.colors=(d[8]&128)?table(d[8]):global;
            f.interlaced=(d[8]&64)!=0;
            f.delay=delay;f.dispose=dispose;f.transparent=transparent;
            f.outside_bg=transparent<256?transparent_white:background;
            transparent=256;dispose=delay=0;
            f.code_bits=byte();
            if(!f.code_bits || f.code_bits>8) throw std::invalid_argument("indexed code width");
            f.data_off=Size(cur.data()-input.data())+1;
            List<U8> blks{&a};
            while(auto len=byte()) {
                blks.push_back(U8(len));
                f.encoded+=len;take(len);
            }
            f.lengths=blks.data;f.num_blocks=U32(blks.size());
            indices+=U64(f.width)*f.height;
            list.push_back(f);
        }
        if(!list.size()) throw std::invalid_argument("missing graphic");
        size=U32(list.size());
        frames=list.data;
    }
};

// Pool-boundary lowerings for BufferView tile operators. Every operator
// has an AIR/ANE implementation and a clean portable reference lowering.
namespace lower {

inline void decode_frame(const Pages& slab,BufferView view,BufferView src_port) {
    const auto& t=*tiles::row<FrameTask>(slab,view,0);
    const U8* raw=RowPool::source(slab,src_port);
    Byte* base=slab.data();
    auto* stats=reinterpret_cast<U64*>(base+t.stats);
    if(t.start>=t.stop) {stats[0]=stats[1]=stats[2]=0;return;}

    const Size len_off=t.lengths&0xffffffffffULL;
    const U32 num_blocks=U32(t.lengths>>40);
    const Size pal_off=t.palette&0xffffffffffffULL;
    const U32 colors_n=U32(t.palette>>48);
    const U32 code_bits=t.flags&255,transparent=(t.flags>>16)&4095;

    Byte* scr=base+t.scratch;
    auto* pal_rgba=reinterpret_cast<U32*>(scr);
    auto* pixels=reinterpret_cast<U8*>(scr+33792);
    U16 prefix[4096],plen[4096];
    U8 suffix[4096],first_tbl[4096],stack[4096];
    U64 fast8[4096];
    const U8* lengths=reinterpret_cast<const U8*>(base+len_off);

    std::memset(pal_rgba,0,256*sizeof(U32));
    for(U32 i=0;i<colors_n;++i) {
        const U8* p=raw+pal_off+3*i;
        pal_rgba[i]=0xff000000u|(U32(p[0])<<16)|(U32(p[1])<<8)|p[2];
    }
    const U32 clear=1u<<code_bits,eoi=clear+1,min_bits=code_bits+1;
    for(U32 i=0;i<clear;++i) {plen[i]=1;first_tbl[i]=U8(i);fast8[i]=U64(i);}

    const Size extent=Size(t.width)*t.height;
    const U8* blk=raw+t.data;
    Size bidx=0,brem=num_blocks?lengths[0]:0,emitted=0;
    U64 bits=0;
    U32 have=0,bits_w=min_bits,bits_mask=(1u<<min_bits)-1;
    U32 next_grow=std::max(2u,width_change(min_bits,clear)),epoch=0,next=clear+2,prev=4096;

    auto refill=[&]() {
        while(have<bits_w) {
            if(!brem) {
                if(++bidx>=num_blocks) return false;
                brem=lengths[bidx];++blk;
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
            pixels[emitted++]=U8(sym);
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
            if(emitted+n<=extent) {
                if(n<=8) std::memcpy(pixels+emitted,&fast8[sym],8);
                else {
                    U8* dst=pixels+emitted+n;
                    U32 c=sym;
                    while(plen[c]>8) {*--dst=suffix[c];c=prefix[c];}
                    std::memcpy(pixels+emitted,&fast8[c],8);
                }
                emitted+=n;
            } else {
                U32 sp=0,c=sym;
                while(c>=clear && sp<4096) {stack[sp++]=suffix[c];c=prefix[c];}
                stack[sp++]=U8(c);
                while(sp && emitted<extent) pixels[emitted++]=stack[--sp];
            }
        }
        if(++epoch>=next_grow && bits_w<12) {
            ++bits_w;bits_mask=(1u<<bits_w)-1;
            next_grow=width_change(bits_w,clear);
        }
    }
    const U32 comp_rows=U32(emitted/t.width);
    const Size valid_pix=Size(comp_rows)*t.width;
    U64 skip_count=0;
    if(transparent<256)
        for(Size k=0;k<valid_pix;++k) skip_count+=pixels[k]==transparent;
    stats[0]=skip_count;
    stats[1]=U64(comp_rows);
    stats[2]=emitted<extent?1:0;
}

inline void paint_tiles(const Pages& slab,BufferView view,BufferView) {
    Byte* base=slab.data();
    const auto& pt=*tiles::row<PaintTileTask>(slab,view,0);
    const auto& t=*reinterpret_cast<const FrameTask*>(base+pt.frame_task);
    const U32 colors_n=U32(t.palette>>48);
    const U32 dispose=(t.flags>>8)&255,transparent=(t.flags>>16)&4095;
    const bool interlaced=(t.flags>>28)!=0;
    const auto* pal_rgba=reinterpret_cast<const U32*>(base+t.scratch);
    const auto* pixels=reinterpret_cast<const U8*>(base+t.scratch+33792);
    auto* stats32=reinterpret_cast<U32*>(base+t.stats);
    const U32 comp_rows=stats32[2],lzw_bad=stats32[4];
    const U32 lo=t.x/side,hi=U32(ceil_div(t.right,side)),cols=hi-lo;
    const U32 sr=t.start+pt.tidx/cols,col=lo+pt.tidx%cols;
    const U32 py_lo=std::max(t.y,sr*side),py_hi=std::min(t.bottom,(sr+1)*side);
    const U32 px0=std::max(t.x,col*side)-t.x,px1=std::min(t.right,(col+1)*side)-t.x;
    const U32 x0=std::max(t.x,col*side)&31;
    const U32 p0=(t.height+7)>>3,p1=p0+((t.height+3)>>3),p2=p1+((t.height+1)>>2);
    auto scanline_of=[&](U32 py)->U32 {
        const U32 rel=py-t.y;
        if(!interlaced) return rel;
        if((rel&7)==0) return rel>>3;
        if((rel&7)==4) return p0+(rel>>3);
        if((rel&3)==2) return p1+(rel>>2);
        return p2+(rel>>1);
    };
    U32 rmask=0,sites=0,truns=0,pwords=0,bad=0;
    for(U32 py=py_lo;py<py_hi;++py) {
        const U32 l=scanline_of(py);
        if(l>=comp_rows) continue;
        const U8* row=pixels+Size(l)*t.width;
        U32 draw=0,pal_n=0,last=256;
        for(U32 k=px0;k<px1;++k) {
            const U32 c=row[k];
            if(c==transparent) {last=c;continue;}
            const U32 rgba=pal_rgba[c];
            if(c>=colors_n || !rgba) bad|=2;
            draw|=1u<<(x0+(k-px0));
            if(c!=last) ++pal_n;
            last=c;
        }
        if(!draw) continue;
        rmask|=1u<<(py&31);
        sites+=U32(std::popcount(draw));
        truns+=pal_n;
        pwords+=2+pal_n;
    }
    if(bad) std::atomic_ref<U32>(stats32[4]).fetch_or(bad,std::memory_order_relaxed);
    U64 offs_b=0;
    if(rmask) {
        const U32 k=U32(std::popcount(rmask));
        const U32 aligned_w=(pwords+1)&~1u;
        const U32 base_u32=std::atomic_ref<U32>(stats32[3]).fetch_add(aligned_w+k*2,std::memory_order_relaxed);
        offs_b=t.pool+U64(base_u32+aligned_w)*4;
        auto* pool32=reinterpret_cast<U32*>(base+t.pool);
        auto* offs64=reinterpret_cast<U64*>(base+offs_b);
        U32 cur=base_u32,ord=0;
        for(U32 m=rmask;m;m&=m-1) {
            const U32 sy=std::countr_zero(m),py=sr*side+sy,l=scanline_of(py);
            const U8* row=pixels+Size(l)*t.width;
            U32 draw=0,heads=0,pal_n=0,pal[32],last=256;
            for(U32 j=px0;j<px1;++j) {
                const U32 c=row[j];
                if(c==transparent) {last=c;continue;}
                const U32 bit=1u<<(x0+(j-px0));
                draw|=bit;
                if(c!=last) {heads|=bit;pal[pal_n++]=pal_rgba[c];}
                last=c;
            }
            pool32[cur]=draw;pool32[cur+1]=heads;
            for(U32 j=0;j<pal_n;++j) pool32[cur+2+j]=pal[j];
            offs64[ord++]=t.pool+U64(cur)*4;
            cur+=2+pal_n;
        }
    }
    auto* claims=reinterpret_cast<FrameClaim*>(base+t.claims);
    claims[pt.tidx]={offs_b,t.tick,rmask,sites,truns,dispose,lzw_bad|bad};
}

inline void bind_strip(const Pages& slab,BufferView view,BufferView) {
    const auto& a=*tiles::row<StripMap>(slab,view,0);
    auto* base=slab.data();
    const auto* epochs=reinterpret_cast<const Epoch*>(base+a.events);
    auto* steps=reinterpret_cast<StepBits*>(base+a.steps);
    auto* runs=reinterpret_cast<U64*>(base+a.runs);
    U32 active=0,cuts=0,chg=0;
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
        chg+=U32(std::popcount(draw));
        if(i+1<a.count) chg+=U32(std::popcount(clear|(((a.restore>>i)&1)?draw:0u)));
    }
    *reinterpret_cast<StripMask*>(base+a.summary)={active,cuts,chg,0};
}

inline void incidence(const Pages& slab,BufferView view,BufferView) {
    auto a=*tiles::row<Incidence>(slab,view,0);
    const auto* domain=reinterpret_cast<const StepBits*>(slab.data()+a.step);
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

struct EventSite {
    U64 draw,clear;
    const U64* runs;
    const Byte* base;
    U32 through;
    U32 literal(U64 bit) const {
        const auto* p=reinterpret_cast<const U32*>(base+runs[std::countr_zero(bit)]);
        return p[std::popcount(p[0]&through)];
    }
};
inline EventSite event_site(const TimeView& a,const Byte* base,U32 pos) {
    const U32 through=pos|(pos-1);
    TimeBits bits{};
    if(pos&a.occupied) {
        if(a.count>1) {
            const auto* times=reinterpret_cast<const TimeBits*>(base+a.times);
            bits=times[std::popcount(a.boundary&through)-1];
        } else {
            const auto x=std::countr_zero(pos);
            const auto& step=*reinterpret_cast<const StepBits*>(base+a.times);
            bits={(step.draw>>x)&1u,(step.clear>>x)&1u};
        }
    }
    return {bits.draw,bits.clear,reinterpret_cast<const U64*>(base+a.runs),base,through};
}

inline void endpoint(const Pages& slab,BufferView view,BufferView) {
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
        auto value=[&](U64 bit){return s.clear&bit?bg[std::countr_zero(bit)]:s.literal(bit);};
        if(auto last=std::bit_floor(assigned)) write(item.carry,b,span,value(last));
        if(!item.shown) continue;
        if(s.draw&final) write(item.shown,b,span,s.literal(final));
        else if(auto prev=std::bit_floor(assigned&(final-1))) write(item.shown,b,span,value(prev));
    }
}

inline void overlay(const Pages& slab,BufferView view,BufferView) {
    const auto& a=*tiles::row<BlendMap>(slab,view,0);
    auto* base=slab.data();
    auto load=[&](U64 x)->PatchRow& {return *reinterpret_cast<PatchRow*>(base+x);};
    const auto l=load(a.earlier),r=load(a.later);
    auto& out=load(a.result);
    out.mask=l.mask|r.mask;
    out.starts=r.starts|((l.starts|(r.mask<<1))&l.mask&~r.mask);
    auto* dest=reinterpret_cast<U32*>(base+out.colour);
    for(auto m=out.starts;m;m&=m-1) {
        const auto b=m&-m;
        *dest++=(r.mask&b?r:l).read(base,b,0);
    }
}

struct Timeline {
    U64 mask,offset;
    U32* data(const Pages& slab) const {return reinterpret_cast<U32*>(slab.data()+offset);}
};

inline void timeline(const Pages& slab,BufferView view,BufferView) {
    const auto& a=*tiles::row<TimelineMap>(slab,view,0);
    auto* base=slab.data();
    auto u32=[&](U64 off){return reinterpret_cast<U32*>(base+off);};
    auto* lines=reinterpret_cast<Timeline*>(base+a.heads);
    const PatchRow shown{a.shown,a.visible,a.initial},pass{a.pass,a.carried,a.carry};
    const auto valid=UINT64_MAX>>(64-a.count);
    const auto* bg=u32(a.background);
    U64 offset=a.values,instants=0;
    U32 active=0,starts=0,footprint=0,ln=0;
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
            const auto prev=std::bit_floor(assigned&(t-1));
            const U32 b=(s.draw&t)?s.literal(t):!prev?carry:
                  (s.clear&prev)?bg[std::countr_zero(prev)]:s.literal(prev);
            if(adjacent!=b) {mask|=t;values[++k]=b;}
            adjacent=b;
        }
        if(mask || initial!=a.seed) {
            const U32 next=a.cuts&-(pos<<1),span=(next&-next)-pos;
            lines[ln++]={mask,offset};
            active|=span;starts|=pos;instants|=mask;
            footprint+=U32(std::popcount(span))*k;
        }
        offset+=(1+std::popcount(candidates))*sizeof(U32);
    }
    *reinterpret_cast<BandRow*>(base+a.receipt)={active,starts,instants,footprint,0};
}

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
            const U32 present=z<2?a.active0:a.active1,hbits=z<2?a.starts0:a.starts1;
            const auto* lines=reinterpret_cast<const Timeline*>(slab.data()+(z<2?a.line0:a.line1));
            if(present&bit) {
                const auto& line=lines[std::popcount(hbits&((bit<<1)-1))-1];
                c.cur[z]=line.data(slab);history|=c.mask[z]=line.mask;
            } else {c.cur[z]=empty;c.mask[z]=0;}
        }
        c.target=low;
        *low=U32(tiles::mean_pair(tiles::mean_pair(*c.cur[0],*c.cur[2]),
                                  tiles::mean_pair(*c.cur[1],*c.cur[3])));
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
            const auto [v,detail]=tiles::square(values,[](U64 x,U64 y){return tiles::mean_pair(x,y);});
            if(U32(v)!=U32(v>>32)) {c.changed|=t;c.target[++c.changed_n]=U32(v>>32);}
            if(!detail) continue;
            run.starts|=U16(m&-m);run.columns|=U16(c.span);
            for(unsigned i=0;i<4;++i) data->pair[i]=values[i];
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

inline void low_band(const Pages& s,BufferView x,BufferView) {
    const auto& r=*row<LowBand>(s,x,0);
    const auto* values=reinterpret_cast<const U32*>(s.data()+r.values);
    auto time=[&](U32 i){return *reinterpret_cast<const U32*>(s.data()+r.ticks+i*r.stride);};
    U32 k=0,n=0;
    auto put=[&](U32 tick,U32 before,U32 after) {
        int raw[4];
        for(unsigned c=0;c<4;++c) raw[c]=int((after>>(8*c))&255)-int((before>>(8*c))&255);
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
        if(!r.root) reinterpret_cast<LowPoint*>(s.data()+r.target)[k]={t,r.site,values[k+1]};
        else if(t) put(t,values[k],values[k+1]);
    }
    if(r.root) *reinterpret_cast<Size*>(s.data()+r.receipt)=n;
}

inline void layout(const Pages& slab,BufferView x,BufferView) {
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
        if(solo) {label[j].source=digits;digits+=source.digit_bytes();left+=width;}
        else right-=width;
    }
}

inline void lift_row(const Pages& slab,BufferView view,BufferView) {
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
        const auto bit=m&-m,tail=m&(m-1),span=r.columns&((tail&-tail)-bit);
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
            else for(auto sm=span;sm;sm&=sm-1)
                for(U32 c=0;c<4;++c) digits[j].add(std::countr_zero(sm),c,quad[c]);
        }
    }
    for(U32 j=0;j<3;++j) {
        const auto at=r.values?byte_offset(slab,values+j*width):
                               output+j*spatial_stride(std::popcount(r.columns));
        if(!r.values) digits[j].pack(slab.data()+at);
        rows[j*r.stride]={r.tick,U16(r.values?(r.starts&mask[j]):0),U16(channels[j]),(at<<16)|mask[j]};
    }
}

inline void fold_clock(const Pages& slab,BufferView view,BufferView) {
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
            if(!p.starts) {p.channels=0;points[a.bound-1-nd++]=p;continue;}
            auto taps=filters[p.tick].taps;
            terms+=taps*p.channels;
            ops+=4*p.size()*(1+taps);
            packed+=std::popcount(p.starts);
            U16 fresh=0;
            for(U32 t=p.tick;t!=no_clock;t=filters[t].parent) {
                if(previous!=no_clock && previous>=filters[t].begin) break;
                ++fresh;
            }
            p.channels=fresh;nr+=fresh;previous=p.tick;
            points[ns++]=p;
        }
    }
    a.sources=ns;a.direct=nd;a.targets=nr;
    a.changes=changes;a.products=terms;a.operations=ops;a.quads=packed;
}

inline void contrast(const Pages& slab,BufferView view,BufferView) {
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
            ++next;tick=f.parent;
        }
    }
    for(Size i=0;i<a.direct;++i) {
        auto v=p[a.bound-1-i];
        results[next++]={v.source>>16,v.tick,0};
    }
    a.storage=size;a.capacity=capacity;
}

inline void contract(const Pages& slab,BufferView a,BufferView b) {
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
        for(unsigned c=0;c<4;++c)
            digits.add(std::countr_zero(bit),c,I64((sum[c]+(__int128(1)<<31))>>32));
    }
    auto* slot=reinterpret_cast<ResultCell*>(slab.data()+m.result);
    auto base=*reinterpret_cast<Size*>(slab.data()+(m.output>>16));
    auto offset=base+slot->address;
    slot->address=digits.pack(slab.data()+offset)?offset:0;
}

} // namespace lower

// Flat CCA3 closure table: contiguous slab byte slices + single batched
// clodtok dictionary build/place.
struct Sink {
    enum Kind {BytesOnly,DictionaryIDs,Paired,Replay,TrainingWindow,ByteDestination,IDDestination};
    Kind kind=Paired;
    ActionViews* window=nullptr;
    std::span<U8> bytes{};
    std::span<U16> ids{},scopes{};
    bool spelling() const {return kind!=BytesOnly && kind!=ByteDestination;}
    bool keep_wire() const {return kind==Paired || kind==Replay || kind==BytesOnly;}
};

struct SpanSlice {
    mutable clodtok::Interval words{};
    SpanKind kind=SPAN_LITERAL;
    Bytes data{};
    Size wire_offset=0,layer_id=SIZE_MAX;
    U16 scope=0;
    const U16* header_scopes=nullptr;
    mutable Bytes decoded{};
    Size byte_size() const {return data.size();}
    template<class F> void bytes(F f) const {
        if(!data.empty()) f(View<U8>{wire_offset,data});
    }
    template<class F> void scoped(const Vocab& v,F f) const {
        U64 off=0;
        Size pos=0;
        scope_slice(kind,off,words.encoded,v,
            [this](U64 i){return header_scopes?header_scopes[i]:scope;},
            false,0,[&](Size n,U16 key){
                f(View<U16>{words.dst+pos,words.encoded.subspan(pos,n)},key);
                pos+=n;
            });
    }
};

struct StageEntry { Size stage,wire_bytes,id_count; };

struct ClosureTable {
    SpanSlice* spans=nullptr;
    Size span_count=0;
    StageEntry* stages=nullptr;
    Size stage_count=0;
    Size n_layers=0,wire_bytes=0,id_count=0;
    Size active_layers=0,image_values=0,motion_values=0,carry_bytes=0;
    U64 active_channels=0,through=0,occupied_packets=0,air_payload=0;
    const Vocab* vocab=nullptr;
    mutable bool placed_ids=false;

    Size total_values() const {return image_values+motion_values;}
    template<class F> void visit(F send) const {
        for(Size i=0;i<span_count;++i) send(spans[i].layer_id,spans[i]);
    }
    template<class F> void bytes(F send) const {
        for(Size i=0;i<span_count;++i) spans[i].bytes(send);
    }
    template<class F> void ids(F send) const {
        for(Size i=0;i<span_count;++i) spans[i].words.emit(send);
    }
    template<class F> void cuts(F send) const {
        for(Size i=0;i<stage_count;++i)
            send(stages[i].stage,stages[i].wire_bytes,stages[i].id_count);
    }

    void write(Team& team,std::span<U8> destination) const {
        if(destination.size()<wire_bytes) throw std::length_error("CCC byte destination");
        auto& w=team.resume();
        map_tiles(w,{span_count},[this,destination](Worker& q,Size i) {
            const auto& s=spans[i];
            if(!s.data.empty())
                tiles::transfer(q,s.data,destination.subspan(s.wire_offset,s.data.size()),{},0,[](Worker&){});
        },[](Worker&){});
        team.finish();
    }
    void write(Team& team,std::span<U16> destination,std::span<U16> scopes={}) const {
        if(destination.size()<id_count || (!scopes.empty() && scopes.size()<id_count))
            throw std::length_error("CCC ID destination");
        auto& w=team.resume();
        if(placed_ids) {
            map_tiles(w,{span_count},[this,destination,scopes](Worker& q,Size i) {
                const auto& s=spans[i];
                if(!s.words.count) return;
                if(!scopes.empty()) {
                    s.scoped(*vocab,[&](auto z,U16 sc) {
                        tiles::actions(q,z.items,destination.subspan(z.rank,z.items.size()),
                                       scopes.subspan(z.rank,z.items.size()),sc,[](Worker&){});
                    });
                } else {
                    tiles::actions(q,s.words.encoded,
                                   destination.subspan(s.words.dst,s.words.count),{},0,[](Worker&){});
                }
            },[](Worker&){});
        } else {
            auto** items=w.output.array<clodtok::Interval*>(span_count);
            auto** dsts=w.output.array<U16*>(span_count);
            for(Size i=0;i<span_count;++i) {
                items[i]=&spans[i].words;
                dsts[i]=destination.data()+spans[i].words.dst;
            }
            clodtok::place_batch(w,*vocab,{items,span_count},{dsts,span_count},
                To<Size>::bind(w,[this,scopes](Worker& q,Size) {
                    placed_ids=true;
                    if(scopes.empty()) return;
                    map_tiles(q,{span_count},[this,scopes](Worker& r,Size i) {
                        spans[i].scoped(*vocab,[&](auto z,U16 sc) {
                            tiles::transfer(r,{},{},scopes.subspan(z.rank,z.items.size()),sc,[](Worker&){});
                        });
                    },[](Worker&){});
                }));
        }
        team.finish();
    }
};

inline Bytes flatten_support(Arena& a,const Pages& slab,MaskProjection::Span span,
                             U64 extent,bool occupied) {
    const U32 h=span.height;
    const Size shards=span.shards;
    const U32 root_w=root_support_bytes(extent,occupied?BIT_VALUES:0);
    if(!root_w) return {};
    bool any0=false;
    if(h) for(Size s=0;s<shards;++s) any0|=span.first[s].length!=0;
    if(!h || !any0) return {zeros<U8>(a,root_w),root_w};
    Size total=root_w;
    for(U32 i=0;i+1<h;++i) {
        const MaskColumn* row=span.first+Size(i)*shards;
        U64 prev_last=UINT64_MAX;
        bool have=false;
        for(Size s=0;s<shards;++s) {
            const Size len=row[s].length;
            if(!len) continue;
            const Size merge=(have && row[s].first==prev_last)?1:0;
            total+=8*(len-merge);
            prev_last=row[s].last;
            have=true;
        }
    }
    auto* out=a.array<U8>(total);
    U64 top=0;
    const MaskColumn* top_row=span.first+Size(h-1)*shards;
    for(Size s=0;s<shards;++s)
        if(top_row[s].length)
            top|=*reinterpret_cast<const U64*>(slab.data()+top_row[s].destination);
    for(U32 b=0;b<root_w;++b) out[b]=U8(top>>(8*b));
    Size pos=root_w;
    for(U32 i=h-1;i-->0;) {
        const MaskColumn* row=span.first+Size(i)*shards;
        U64 prev_last=UINT64_MAX;
        bool have=false;
        for(Size s=0;s<shards;++s) {
            const Size len=row[s].length;
            if(!len) continue;
            auto* src=reinterpret_cast<U64*>(slab.data()+row[s].destination);
            if constexpr(std::endian::native!=std::endian::little)
                for(Size j=0;j<len;++j) src[j]=__builtin_bswap64(src[j]);
            Size skip=0;
            if(have && row[s].first==prev_last) {
                U64 prev_word;
                std::memcpy(&prev_word,out+pos-8,8);
                prev_word|=src[0];
                std::memcpy(out+pos-8,&prev_word,8);
                skip=1;
            }
            if(len>skip) {
                copy_bytes(out+pos,reinterpret_cast<const U8*>(src+skip),8*(len-skip));
                pos+=8*(len-skip);
            }
            prev_last=row[s].last;
            have=true;
        }
    }
    return {out,total};
}

struct Release {
    Bytes source;
    const Vocab* dictionary=nullptr;
    bool observe=false;
};

struct Graph {
    struct ObservedRef { U32 tick,depth;U64 base;const RankWord* word; };
    struct TileBox {
        Owner owner;
        U32 parent_idx;
        U32 row_slot[root_slot+1];
    };
    struct BlockLevel {
        U32 depth,columns,rows,count,words_per_row;
        TileBox* tiles;
        U32* row_offsets;
        U64* row_bits;
        U32 tile_at(U32 y,U32 x) const {
            const U64* bits=row_bits+Size(y)*words_per_row;
            U32 idx=row_offsets[y];
            const U32 w=x>>6;
            for(U32 k=0;k<w;++k) idx+=U32(std::popcount(bits[k]));
            return idx+U32(std::popcount(bits[w]&((U64(1)<<(x&63))-1)));
        }
    };
    struct PatchFlat { PatchRow row[side]{}; };
    struct IntervalFlat { PatchFlat *shown=nullptr,*carry=nullptr;bool present=false; };
    struct StripFlat { StepBits* step;U64* runs;StripMask mask;TimeBits* temporal; };
    struct PlaneFlat {
        BandRow band[side]{};
        lower::Timeline* rows[side]{};
        U32* reserve(Arena& a,U32 y,U32 pieces,U32 changes) {
            const U32 n=std::popcount(pieces);
            auto* mem=a.get(n*sizeof(lower::Timeline)+(n+changes)*sizeof(U32),alignof(lower::Timeline));
            auto* line=::new(mem) lower::Timeline[n];
            rows[y]=line;
            return ::new(line+n) U32[n+changes];
        }
    };
    struct PanelFlat {
        U32 tile_idx,count;
        std::span<const FrameClaim> events;
        StripFlat* row[side]{};
        U32* background;
        U64 keep=0,restore=0,independent=0;
        PlaneFlat plane[2];
        LowBand low{};
        std::span<Sample> samples[root_slot+1]{};
    };
    struct LiftGroupFlat {
        LiftGroupFlat* next;
        U64 runs_off,labels_off;
        LiftCounts sizes;
    };
    struct SupMeta { U32 panel,y;LiftCounts* counts;SiteRun* desc; };
    struct RootLowMeta { U32 panel;Sample* tail;Size* count; };

    struct Exec {
        Graph* self;
        Release release;
        Sink sink;
        Devices* devices;
        U32 seed=0,num_levels=0;
        BlockLevel* levels=nullptr;
        RankRowFlat* rank_rows=nullptr;
        Size n_rank_rows=0;
        // Flat linked list of Sample spans per RankRowFlat (in panel time order).
        struct SampleNode { SampleNode* next;const Sample* ptr;Size n; };
        SampleNode **row_head=nullptr,**row_tail=nullptr;
        Size *row_parts=nullptr,*row_samples=nullptr;

        LiftGroupFlat *lift_head=nullptr,*lift_tail=nullptr;
        Size lift_groups=0,lift_runs=0,lift_sites=0,lift_digit_bytes=0;

        U8* clock_buf=nullptr;
        Arena pipe_arena,decode_scratch,decode_arena,claims_arena[2];
        Arena panel_arena,pyr_arena[2],promote_scratch;
        Arena sites_arena,quads_arena,stage3_scratch,coeff_arena,pack_scratch;

        // Per-FrameTask pointers for after_decode assembly.
        FrameClaim** frame_claims=nullptr;
        U64** frame_stats=nullptr;

        // Current block level state.
        U32 cur_lv=0,cur_k=0,cur_k_lim=0,max_P=0,cur_rel_p=0;
        std::span<const FrameClaim>* tile_claims=nullptr;
        PanelFlat* panels=nullptr;
        U32 *sq_p_lo=nullptr,*sq_p_hi=nullptr;
        Size n_panels=0;
        PatchFlat **end_shown=nullptr,**end_carry=nullptr;
        IntervalFlat* prefixes=nullptr;
        SupMeta* sup_meta=nullptr;
        Size n_sup=0;
    };

    SourceInfo source{};
    Geometry g{};
    Size clock_size=0;
    ClosureTable closure{};
    Metrics metrics{};
    std::span<const ObservedRef> observed_refs{};

    Metrics report() const {
        Metrics r=metrics;
        r.device.q32_outputs=(sizeof(U64)+sizeof(U32))*r.device.q32_rows+closure.air_payload;
        r.packets+=closure.occupied_packets;
        return r;
    }

    template<class F> void observations(Worker& w,F visit) const {
        if(observed_refs.empty()) return;
        Team::Scratch scratch(*w.team);
        auto result=w.output.array<std::span<const ObservedRef>>(g.depth+1);
        for(U32 d=0;d<=g.depth;++d) {
            Size cnt=0;
            for(const auto& r:observed_refs) if(r.depth==d) ++cnt;
            if(!cnt) {result[d]={};continue;}
            auto* items=w.output.array<ObservedRef>(cnt);
            Size u=0;
            for(const auto& r:observed_refs) if(r.depth==d) items[u++]=r;
            xla::sort(w,w.output,items,u,g.n>1?std::bit_width(g.n-1):0,
                [=](Worker&,ObservedRef* sorted){result[d]={sorted,u};});
        }
        w.team->finish();
        for(U32 d=0;d<=g.depth;++d)
            for(const auto& r:result[d]) visit(d,r.tick,r.base,*r.word);
    }

    void start(Worker& w,Release rel,Sink target,Devices& dev) {
        source.parse(w,rel.source);
        g.build(w.output,source.width,source.height,source.size);
        closure.n_layers=g.layers;
        closure.vocab=target.spelling()?rel.dictionary:nullptr;

        auto* b=w.output.array<U8>(32+3*Size(source.size));
        auto* p=b;
        for(U32 v:{source.width,source.height,source.size,source.loops,1u,100u}) p=number(p,v);
        for(U32 i=0;i<source.size;++i) p=number(p,source.frames[i].delay);
        clock_size=Size(p-b);

        auto* ex=w.output.make<Exec>();
        ex->pipe_arena.enter(w.output);
        ex->self=this;ex->release=rel;ex->sink=target;ex->devices=&dev;
        ex->seed=source.frames[0].outside_bg;
        ex->clock_buf=b;
        build_hierarchy(w,*ex);
        launch_decode(w,*ex);
    }

    void build_hierarchy(Worker& w,Exec& ex) {
        auto& a=ex.pipe_arena;
        a.enter(w.output);
        U32 nl=1;
        for(U32 d=g.depth;d>steps;d-=steps) ++nl;
        ex.num_levels=nl;
        ex.levels=a.array<BlockLevel>(nl);

        U32 d=g.depth;
        for(U32 lv=0;lv<nl;++lv) {
            auto& bl=ex.levels[lv];
            bl.depth=d;
            bl.columns=U32(ceil_div(g.axis[d].x,side));
            bl.rows=U32(ceil_div(g.axis[d].y,side));
            bl.words_per_row=U32(ceil_div(bl.columns,64));
            bl.row_offsets=a.array<U32>(bl.rows+1);
            bl.row_bits=zeros<U64>(a,Size(bl.rows)*bl.words_per_row);
            if(lv==0) {
                auto* diff=zeros<int>(a,Size(bl.rows)*(bl.columns+1));
                for(U32 fi=0;fi<source.size;++fi) {
                    const auto& f=source.frames[fi];
                    if(f.start>=f.stop) continue;
                    const U32 x0=f.x/side,x1=U32(ceil_div(f.right,side));
                    for(U32 y=f.start;y<f.stop;++y) {
                        ++diff[Size(y)*(bl.columns+1)+x0];
                        --diff[Size(y)*(bl.columns+1)+x1];
                    }
                }
                if(d<=steps) {++diff[0];--diff[1];}
                U32 total=0;
                for(U32 y=0;y<bl.rows;++y) {
                    bl.row_offsets[y]=total;
                    int cur=0;
                    const int* rdiff=diff+Size(y)*(bl.columns+1);
                    U64* rbits=bl.row_bits+Size(y)*bl.words_per_row;
                    for(U32 x=0;x<bl.columns;++x) {
                        cur+=rdiff[x];
                        if(cur>0) {rbits[x>>6]|=U64(1)<<(x&63);++total;}
                    }
                }
                bl.row_offsets[bl.rows]=total;
                bl.count=total;
                bl.tiles=zeros<TileBox>(a,total);
                U32 idx=0;
                for(U32 y=0;y<bl.rows;++y) {
                    const U64* rbits=bl.row_bits+Size(y)*bl.words_per_row;
                    for(U32 word=0;word<bl.words_per_row;++word)
                        for(U64 m=rbits[word];m;m&=m-1)
                            bl.tiles[idx++].owner={d,word*64+U32(std::countr_zero(m)),y};
                }
            } else {
                const auto& child=ex.levels[lv-1];
                for(U32 ci=0;ci<child.count;++ci) {
                    const U32 px=child.tiles[ci].owner.x/side,py=child.tiles[ci].owner.y/side;
                    bl.row_bits[Size(py)*bl.words_per_row+(px>>6)]|=U64(1)<<(px&63);
                }
                if(d<=steps) bl.row_bits[0]|=1ULL;
                U32 total=0;
                for(U32 y=0;y<bl.rows;++y) {
                    bl.row_offsets[y]=total;
                    const U64* rbits=bl.row_bits+Size(y)*bl.words_per_row;
                    for(U32 word=0;word<bl.words_per_row;++word)
                        total+=U32(std::popcount(rbits[word]));
                }
                bl.row_offsets[bl.rows]=total;
                bl.count=total;
                bl.tiles=zeros<TileBox>(a,total);
                U32 idx=0;
                for(U32 y=0;y<bl.rows;++y) {
                    const U64* rbits=bl.row_bits+Size(y)*bl.words_per_row;
                    for(U32 word=0;word<bl.words_per_row;++word)
                        for(U64 m=rbits[word];m;m&=m-1)
                            bl.tiles[idx++].owner={d,word*64+U32(std::countr_zero(m)),y};
                }
                for(U32 ci=0;ci<child.count;++ci) {
                    const auto o=child.tiles[ci].owner;
                    child.tiles[ci].parent_idx=bl.tile_at(o.y/side,o.x/side);
                }
            }
            if(d>steps) d-=steps;
        }

        // Canonical RankRowFlat table in strict spatial domain base order.
        Size total_rr=0;
        for(U32 lv=0;lv<nl;++lv) {
            const auto& bl=ex.levels[lv];
            for(U32 ti=0;ti<bl.count;++ti)
                ranks(g,bl.tiles[ti].owner,[&](U32,Rank){++total_rr;});
        }
        ex.rank_rows=a.array<RankRowFlat>(total_rr);
        ex.row_head=zeros<Exec::SampleNode*>(a,total_rr);
        ex.row_tail=zeros<Exec::SampleNode*>(a,total_rr);
        ex.row_parts=zeros<Size>(a,total_rr);
        ex.row_samples=zeros<Size>(a,total_rr);
        Size rr_idx=0;
        for(U32 lv=0;lv<nl;++lv) {
            auto& bl=ex.levels[lv];
            struct SlotInfo { bool active;Rank r; };
            auto* slots=zeros<SlotInfo>(a,Size(bl.count)*(root_slot+1));
            for(U32 ti=0;ti<bl.count;++ti)
                ranks(g,bl.tiles[ti].owner,[&](U32 j,Rank rk){
                    slots[Size(ti)*(root_slot+1)+j]={true,rk};
                });
            const U32 klim=std::min(bl.depth,steps);
            for(U32 k=0;k<klim;++k) {
                for(U32 phase=0;phase<2;++phase) {
                    const U32 split=first_row(k)+(side>>(k+1));
                    const U32 j0=phase?split:first_row(k),j1=phase?first_row(k+1):split;
                    for(U32 y=0;y<bl.rows;++y)
                        for(U32 j=j0;j<j1;++j)
                            for(U32 ti=bl.row_offsets[y];ti<bl.row_offsets[y+1];++ti) {
                                const auto& si=slots[Size(ti)*(root_slot+1)+j];
                                if(!si.active) continue;
                                ex.rank_rows[rr_idx]={si.r.base,0,si.r.depth,0};
                                bl.tiles[ti].row_slot[j]=U32(++rr_idx);
                            }
                }
            }
            if(lv+1==nl && slots[root_slot].active) {
                ex.rank_rows[rr_idx]={0,0,0,0};
                bl.tiles[0].row_slot[root_slot]=U32(++rr_idx);
            }
        }
        ex.n_rank_rows=rr_idx;
    }

    static void launch_decode(Worker& w,Exec& ex) {
        auto& self=*ex.self;
        const auto& slab=w.team->pages();
        const U32 F=self.source.size;
        ex.decode_scratch.enter(w.output);
        ex.decode_arena.enter(w.output);
        ex.pipe_arena.enter(w.output);

        auto* tasks=ex.decode_scratch.array<FrameTask>(F);
        ex.frame_claims=zeros<FrameClaim*>(ex.pipe_arena,F);
        auto* all_stats=ex.pipe_arena.array<U64>(Size(F)*3);
        ex.frame_stats=ex.pipe_arena.array<U64*>(F);
        Size total_ntiles=0,total_scr=0,total_pool_u64=0,total_pixels=0,total_encoded=0;
        for(U32 t=0;t<F;++t) {
            ex.frame_stats[t]=all_stats+Size(t)*3;
            const auto& f=self.source.frames[t];
            const Size extent=Size(f.width)*f.height;
            const Size cap=std::min(extent,8*f.encoded/(f.code_bits+1));
            if(!cap) throw std::invalid_argument("short index plane");
            const U32 lo=f.x/side,hi=U32(ceil_div(f.right,side));
            const U32 cols=f.start<f.stop?(hi-lo):0;
            const U32 ntiles=(f.stop-f.start)*cols;
            total_scr+=ntiles?Size(33792)+align(extent+32,Size(8)):Size(8);
            if(ntiles) total_pool_u64+=ceil_div(4+Size(ntiles)*130+Size(f.bottom-f.y)*Size(f.right-f.x),2);
            total_ntiles+=ntiles;
            total_pixels+=extent;
            total_encoded+=f.encoded;
        }
        auto* all_clm=total_ntiles?ex.decode_arena.array<FrameClaim>(total_ntiles):nullptr;
        auto* all_pool=total_ntiles?ex.decode_arena.array<U64>(total_pool_u64+1):nullptr;
        auto* all_scr=static_cast<Byte*>(ex.decode_scratch.get(total_scr,8));
        auto* paint_tasks=total_ntiles?ex.decode_scratch.array<PaintTileTask>(total_ntiles):nullptr;
        Size clm_pos=0,pool_pos=1,scr_pos=0,pt_pos=0;
        for(U32 t=0;t<F;++t) {
            const auto& f=self.source.frames[t];
            const Size extent=Size(f.width)*f.height;
            const U32 lo=f.x/side,hi=U32(ceil_div(f.right,side));
            const U32 cols=f.start<f.stop?(hi-lo):0;
            const U32 ntiles=(f.stop-f.start)*cols;
            FrameClaim* clm=nullptr;
            U64* pool=nullptr;
            if(ntiles) {
                clm=all_clm+clm_pos;clm_pos+=ntiles;
                ex.frame_claims[t]=clm;
                pool=all_pool+pool_pos;
                pool_pos+=ceil_div(4+Size(ntiles)*130+Size(f.bottom-f.y)*Size(f.right-f.x),2);
            }
            const Size sb=ntiles?Size(33792)+align(extent+32,Size(8)):Size(8);
            auto* scr=all_scr+scr_pos;
            scr_pos+=sb;
            const Size pal_off=f.colors.count?Size(f.colors.base-ex.release.source.data()):0;
            const U32 flags=f.code_bits|(f.dispose<<8)|(f.transparent<<16)|(U32(f.interlaced)<<28);
            tasks[t]={
                f.data_off,
                (f.num_blocks?byte_offset(slab,f.lengths):0)|(U64(f.num_blocks)<<40),
                pal_off|(U64(f.colors.count)<<48),
                byte_offset(slab,scr),
                ntiles?byte_offset(slab,clm):0,
                ntiles?byte_offset(slab,pool):0,
                byte_offset(slab,ex.frame_stats[t]),
                t,f.x,f.y,f.width,f.height,f.right,f.bottom,f.start,f.stop,flags
            };
            const U64 ft_off=byte_offset(slab,&tasks[t]);
            for(U32 ti=0;ti<ntiles;++ti) paint_tasks[pt_pos++]={ft_off,ti,0};
        }
        xla::map(w,Kernel::DecodeFrame,lower::decode_frame,tasks,F,
                 total_pixels,total_encoded+total_pixels,total_pixels*4,
                 [&ex,paint_tasks,total_ntiles,total_pixels](Worker& r){
                     if(!total_ntiles) {after_decode(r,ex);return;}
                     xla::map(r,Kernel::PaintTiles,lower::paint_tiles,paint_tasks,total_ntiles,
                              total_pixels,total_pixels*5,total_pixels*8,
                              [&ex](Worker& q){after_decode(q,ex);});
                 },self.source.raw_port);
    }

    static void after_decode(Worker& w,Exec& ex) {
        auto& self=*ex.self;
        const U32 F=self.source.size;
        U32 bad=0;
        for(U32 t=0;t<F;++t) {
            self.source.skipped+=ex.frame_stats[t][0];
            bad|=U32(ex.frame_stats[t][2]);
        }
        ex.decode_scratch.retire(w.output);
        if(bad&2) throw std::invalid_argument("absent indexed colour");
        if(bad&1) throw std::invalid_argument("short index plane");

        // Assemble sorted level-0 FrameClaims per active 32x32 tile.
        const auto& bl=ex.levels[0];
        auto& ca=ex.claims_arena[0];
        ca.enter(w.output);
        ex.pipe_arena.enter(w.output);
        auto* counts=zeros<U32>(ca,bl.count);
        auto* last_disp=zeros<U32>(ca,bl.count);
        auto* last_tick=zeros<U32>(ca,bl.count);
        auto* has_prev=zeros<U8>(ca,bl.count);

        for(U32 t=0;t<F;++t) {
            const auto& f=self.source.frames[t];
            if(f.start>=f.stop) continue;
            const U32 lo=f.x/side,hi=U32(ceil_div(f.right,side)),cols=hi-lo;
            const auto* clm=ex.frame_claims[t];
            for(U32 y=f.start;y<f.stop;++y) {
                for(U32 x=lo;x<hi;++x) {
                    const auto& fc=clm[Size(y-f.start)*cols+(x-lo)];
                    self.source.runs+=fc.runs;
                    if(!fc.rows && fc.dispose!=2) continue;
                    const U32 ti=bl.tile_at(y,x);
                    if(has_prev[ti] && insert_carry(last_disp[ti],last_tick[ti],t))
                        ++counts[ti];
                    ++counts[ti];
                    has_prev[ti]=1;last_disp[ti]=fc.dispose;last_tick[ti]=t;
                }
            }
        }
        for(U32 ti=0;ti<bl.count;++ti)
            if(has_prev[ti] && insert_carry(last_disp[ti],last_tick[ti],F)) ++counts[ti];

        ex.tile_claims=ex.pipe_arena.array<std::span<const FrameClaim>>(bl.count);
        auto** ptrs=ca.array<FrameClaim*>(bl.count);
        auto* fill=zeros<U32>(ca,bl.count);
        for(U32 ti=0;ti<bl.count;++ti) {
            ptrs[ti]=counts[ti]?ca.array<FrameClaim>(counts[ti]):nullptr;
            ex.tile_claims[ti]={ptrs[ti],counts[ti]};
        }
        for(U32 t=0;t<F;++t) {
            const auto& f=self.source.frames[t];
            if(f.start>=f.stop) continue;
            const U32 lo=f.x/side,hi=U32(ceil_div(f.right,side)),cols=hi-lo;
            const auto* clm=ex.frame_claims[t];
            for(U32 y=f.start;y<f.stop;++y) {
                for(U32 x=lo;x<hi;++x) {
                    const auto& fc=clm[Size(y-f.start)*cols+(x-lo)];
                    if(!fc.rows && fc.dispose!=2) continue;
                    const U32 ti=bl.tile_at(y,x);
                    U32& k=fill[ti];
                    if(k) {
                        const auto& prev=ptrs[ti][k-1];
                        if(insert_carry(prev.dispose,prev.tick,t))
                            ptrs[ti][k++]={0,prev.tick+1,0,0,0,0,0};
                    }
                    ptrs[ti][k++]=fc;
                }
            }
        }
        for(U32 ti=0;ti<bl.count;++ti) if(U32& k=fill[ti];k) {
            const auto& prev=ptrs[ti][k-1];
            if(insert_carry(prev.dispose,prev.tick,F))
                ptrs[ti][k++]={0,prev.tick+1,0,0,0,0,0};
        }
        ex.cur_lv=0;
        start_block_level(w,ex);
    }

    static Size claim_live_bytes(const FrameClaim& c,bool level0) {
        if(!level0) return 32+sizeof(LowPoint)*Size(c.sites);
        if(!c.rows && c.dispose!=2) return 32;
        return 32+sizeof(U32)*(c.dispose==2?side*side:Size(c.sites));
    }

    static void start_block_level(Worker& w,Exec& ex) {
        auto& self=*ex.self;
        const auto& slab=w.team->pages();
        const U32 lv=ex.cur_lv;
        const auto& bl=ex.levels[lv];
        auto& pa=ex.panel_arena;
        pa.enter(w.output);
        ex.pipe_arena.enter(w.output);

        const Size budget=hardware().l1/2;
        ex.sq_p_lo=ex.pipe_arena.array<U32>(bl.count);
        ex.sq_p_hi=ex.pipe_arena.array<U32>(bl.count);
        ex.end_shown=ex.end_carry=nullptr;
        ex.prefixes=nullptr;
        Size total_panels=0;
        U32 max_p=0;
        auto* dummy=ex.pipe_arena.make<FrameClaim>(FrameClaim{});
        for(U32 sq=0;sq<bl.count;++sq) {
            auto sp=ex.tile_claims[sq];
            if(sp.empty()) ex.tile_claims[sq]=sp={dummy,1};
            ex.sq_p_lo[sq]=U32(total_panels);
            for(Size i=0;i<sp.size();) {
                Size first=i,bytes=claim_live_bytes(sp[i++],lv==0);
                while(i<sp.size() && i-first<64 && bytes+claim_live_bytes(sp[i],lv==0)<=budget)
                    bytes+=claim_live_bytes(sp[i++],lv==0);
                ++total_panels;
            }
            ex.sq_p_hi[sq]=U32(total_panels);
            max_p=std::max(max_p,ex.sq_p_hi[sq]-ex.sq_p_lo[sq]);
        }
        ex.n_panels=total_panels;
        ex.max_P=max_p;
        ex.panels=zeros<PanelFlat>(ex.pipe_arena,total_panels);

        Size p_idx=0,total_strips=0,strip_lanes=0;
        for(U32 sq=0;sq<bl.count;++sq) {
            const auto sp=ex.tile_claims[sq];
            for(Size i=0;i<sp.size();) {
                Size first=i,bytes=claim_live_bytes(sp[i++],lv==0);
                while(i<sp.size() && i-first<64 && bytes+claim_live_bytes(sp[i],lv==0)<=budget)
                    bytes+=claim_live_bytes(sp[i++],lv==0);
                auto& pnl=ex.panels[p_idx++];
                pnl.tile_idx=sq;
                pnl.count=U32(i-first);
                pnl.events=sp.subspan(first,i-first);
            }
        }

        // Prepare Epochs + StripMaps across ALL panels at this block level.
        auto** panel_epochs=pa.array<Epoch*>(total_panels);
        auto* occ_masks=pa.array<U32>(total_panels);
        for(Size pi=0;pi<total_panels;++pi) {
            auto& pnl=ex.panels[pi];
            const auto owner=bl.tiles[pnl.tile_idx].owner;
            auto* epochs=pa.array<Epoch>(pnl.count);
            pnl.background=zeros<U32>(pa,64);
            U32 occ=0;
            for(U32 t=0;t<pnl.count;++t) {
                const auto& e=pnl.events[t];
                const U64 bit=U64(1)<<t;
                if(self.g.isolated(e.tick)) pnl.independent|=bit;
                Epoch ep{e.offsets,e.rows,0,0,0};
                if(lv==0 && (e.rows || e.dispose==2)) {
                    self.metrics.painted+=e.sites;
                    const auto& f=self.source.frames[e.tick];
                    if(e.dispose==2) {
                        const U32 lo=std::max(owner.top(),f.y)-owner.top();
                        const U32 hi=std::min(owner.top()+side,f.bottom)-owner.top();
                        const U32 l=std::max(owner.left(),f.x)-owner.left();
                        const U32 r=std::min(owner.left()+side,f.right)-owner.left();
                        pnl.background[t]=f.outside_bg;
                        ep.discard=U32((U64(1)<<hi)-(U64(1)<<lo));
                        ep.clear=U32((U64(1)<<r)-(U64(1)<<l));
                        self.metrics.restored+=U64(hi-lo)*(r-l);
                    } else if(e.dispose==3) {
                        pnl.restore|=bit;
                        self.metrics.restored+=e.sites;
                    } else pnl.keep|=bit;
                } else pnl.keep|=bit;
                epochs[t]=ep;
                occ|=ep.rows|ep.discard;
            }
            panel_epochs[pi]=epochs;
            occ_masks[pi]=occ;
            const Size n=std::popcount(occ);
            total_strips+=n;
            strip_lanes+=n*pnl.count;
        }

        if(!total_strips) {after_bind(w,ex);return;}
        auto* maps=pa.array<StripMap>(total_strips);
        Size mi=0;
        for(Size pi=0;pi<total_panels;++pi) {
            const U32 occ=occ_masks[pi];
            if(!occ) continue;
            auto& pnl=ex.panels[pi];
            const Size n=std::popcount(occ),lanes=n*pnl.count;
            auto* mem=pa.get(n*sizeof(StripFlat)+lanes*(sizeof(StepBits)+sizeof(U64)),alignof(StripFlat));
            auto* stripe=::new(mem) StripFlat[n];
            auto* stp=::new(stripe+n) StepBits[lanes];
            auto* rns=::new(stp+lanes) U64[lanes];
            U16 ord=0;
            for(U32 m=occ;m;m&=m-1) {
                const U32 y=std::countr_zero(m);
                pnl.row[y]=stripe;
                *stripe={stp,rns,{},nullptr};
                maps[mi++]={byte_offset(slab,panel_epochs[pi]),byte_offset(slab,stp),
                            byte_offset(slab,rns),byte_offset(slab,&stripe->mask),
                            pnl.restore,m&-m,U16(pnl.count),ord++};
                ++stripe;stp+=pnl.count;rns+=pnl.count;
            }
        }
        xla::map(w,Kernel::Bind,lower::bind_strip,maps,total_strips,
                 strip_lanes,total_strips*sizeof(StripMap)+strip_lanes*24,strip_lanes*8,
                 [&ex](Worker& q){after_bind(q,ex);});
    }

    static void after_bind(Worker& w,Exec& ex) {
        const auto& slab=w.team->pages();
        auto& pa=ex.panel_arena;
        pa.enter(w.output);
        Size n_inc=0,inc_lanes=0;
        for(Size pi=0;pi<ex.n_panels;++pi) {
            auto& pnl=ex.panels[pi];
            if(pnl.count<=1) continue;
            for(auto* s:pnl.row) if(s && s->mask.occupied) {
                ++n_inc;
                inc_lanes+=std::popcount(s->mask.boundary&s->mask.occupied);
            }
        }
        if(!n_inc) {after_incidence(w,ex);return;}
        auto* tasks=pa.array<Incidence>(n_inc);
        Size ti=0;
        for(Size pi=0;pi<ex.n_panels;++pi) {
            auto& pnl=ex.panels[pi];
            if(pnl.count<=1) continue;
            for(auto* s:pnl.row) if(s && s->mask.occupied) {
                const U32 starts=s->mask.boundary&s->mask.occupied;
                s->temporal=pa.array<TimeBits>(std::popcount(starts));
                tasks[ti++]={byte_offset(slab,s->step),byte_offset(slab,s->temporal),
                             starts,U16(pnl.count),0};
            }
        }
        xla::map(w,Kernel::Incidence,lower::incidence,tasks,n_inc,
                 inc_lanes,n_inc*sizeof(Incidence)+inc_lanes*32,inc_lanes*16,
                 [&ex](Worker& q){after_incidence(q,ex);});
    }

    static void after_incidence(Worker& w,Exec& ex) {
        if(ex.max_P<=1) {launch_timelines(w,ex);return;}
        const auto& slab=w.team->pages();
        auto& pa=ex.panel_arena;
        pa.enter(w.output);
        const auto& bl=ex.levels[ex.cur_lv];
        ex.end_shown=zeros<PatchFlat*>(pa,ex.n_panels);
        ex.end_carry=zeros<PatchFlat*>(pa,ex.n_panels);
        ex.prefixes=zeros<IntervalFlat>(pa,ex.n_panels);

        Size n_end=0,end_work=0;
        for(U32 sq=0;sq<bl.count;++sq) {
            const U32 hi=ex.sq_p_hi[sq];
            for(U32 pi=ex.sq_p_lo[sq];pi+1<hi;++pi) {
                for(U32 y=0;y<side;++y) if(auto* s=ex.panels[pi].row[y])
                    if(s->mask.occupied&s->mask.boundary) ++n_end;
            }
        }
        auto* maps=n_end?pa.array<EndpointMap>(n_end):nullptr;
        Size mi=0;
        auto off=[&](const void* p){return p?byte_offset(slab,p):U64(0);};
        for(U32 sq=0;sq<bl.count;++sq) {
            const U32 hi=ex.sq_p_hi[sq];
            for(U32 pi=ex.sq_p_lo[sq];pi+1<hi;++pi) {
                auto& pnl=ex.panels[pi];
                auto* end_c=pa.make<PatchFlat>();
                const bool keeps=(pnl.keep>>(pnl.count-1))&1;
                auto* end_s=keeps?end_c:pa.make<PatchFlat>();
                ex.end_carry[pi]=end_c;
                ex.end_shown[pi]=end_s;
                for(U32 y=0;y<side;++y) if(auto* s=pnl.row[y]) {
                    const U32 occ=s->mask.occupied,cuts=s->mask.boundary,pieces=occ&cuts;
                    if(!pieces) continue;
                    const U32 k=std::popcount(pieces);
                    end_c->row[y].colour=off(pa.array<U32>(k));
                    if(!keeps) end_s->row[y].colour=off(pa.array<U32>(k));
                    maps[mi++]={{occ,pieces,pieces,cuts,
                        s->temporal?off(s->temporal):off(s->step),
                        off(s->runs),off(pnl.background),pnl.keep,pnl.restore,0,pnl.count},
                        off(&end_c->row[y]),keeps?0:off(&end_s->row[y])};
                    end_work+=k;
                }
            }
        }
        auto ready=[&ex](Worker& q) {
            const auto& b=ex.levels[ex.cur_lv];
            for(U32 sq=0;sq<b.count;++sq) {
                const U32 lo=ex.sq_p_lo[sq],hi=ex.sq_p_hi[sq];
                if(hi-lo>=2) ex.prefixes[lo+1]={ex.end_shown[lo],ex.end_carry[lo],true};
            }
            ex.cur_rel_p=2;
            step_overlay(q,ex);
        };
        if(!mi) {ready(w);return;}
        xla::map(w,Kernel::Endpoint,lower::endpoint,maps,mi,
                 end_work,mi*sizeof(EndpointMap)+end_work*16,end_work*8,ready,nullptr,2*mi);
    }

    static void step_overlay(Worker& w,Exec& ex) {
        if(ex.cur_rel_p>=ex.max_P) {launch_timelines(w,ex);return;}
        const auto& slab=w.team->pages();
        auto& pa=ex.panel_arena;
        pa.enter(w.output);
        const auto& bl=ex.levels[ex.cur_lv];
        const U32 rp=ex.cur_rel_p;
        auto off=[&](const void* p){return byte_offset(slab,p);};

        Size max_maps=0;
        for(U32 sq=0;sq<bl.count;++sq)
            if(ex.sq_p_hi[sq]-ex.sq_p_lo[sq]>rp) max_maps+=2*side;
        auto* maps=pa.array<BlendMap>(max_maps);
        Size mi=0,work=0;

        for(U32 sq=0;sq<bl.count;++sq) {
            if(ex.sq_p_hi[sq]-ex.sq_p_lo[sq]<=rp) continue;
            const U32 pi=ex.sq_p_lo[sq]+rp;
            const auto left=ex.prefixes[pi-1];
            const IntervalFlat right{ex.end_shown[pi-1],ex.end_carry[pi-1],true};
            if(!left.present || !left.carry) {ex.prefixes[pi]=right;continue;}
            auto* prior=left.carry;
            auto merge=[&](PatchFlat* patch)->PatchFlat* {
                if(!patch || patch==prior) return prior;
                auto* out=pa.make<PatchFlat>();
                for(U32 y=0;y<side;++y) {
                    auto &l=prior->row[y],&r=patch->row[y],&d=out->row[y];
                    if(!r.mask) {d=l;continue;}
                    if(!(l.mask&~r.mask)) {d=r;continue;}
                    const U32 cap=std::popcount(l.starts|r.starts|((r.mask<<1)&l.mask));
                    d.colour=off(pa.array<U32>(cap));
                    maps[mi++]={off(&l),off(&r),off(&d)};
                    work+=cap;
                }
                return out;
            };
            auto* show=merge(right.shown);
            auto* pass=right.shown==right.carry?show:merge(right.carry);
            ex.prefixes[pi]={show,pass,true};
        }
        auto next=[&ex](Worker& q){++ex.cur_rel_p;step_overlay(q,ex);};
        if(!mi) {next(w);return;}
        xla::map(w,Kernel::Overlay,lower::overlay,maps,mi,
                 work,mi*sizeof(BlendMap)+work*16,work*8,next,nullptr,2*mi);
    }

    static void launch_timelines(Worker& w,Exec& ex) {
        const auto& slab=w.team->pages();
        auto& pa=ex.panel_arena;
        auto& pyr0=ex.pyr_arena[0];
        pa.enter(w.output);
        pyr0.enter(w.output);
        auto off=[&](const void* p){return p?byte_offset(slab,p):U64(0);};

        Size max_rows=0;
        for(Size pi=0;pi<ex.n_panels;++pi) {
            const auto& pnl=ex.panels[pi];
            const auto pref=ex.prefixes?ex.prefixes[pi]:IntervalFlat{};
            for(U32 y=0;y<side;++y)
                max_rows+=bool((pnl.row[y] && pnl.row[y]->mask.occupied) ||
                               (pref.shown && pref.shown->row[y].mask) ||
                               (pref.carry && pref.carry->row[y].mask));
        }
        if(!max_rows) {after_timelines(w,ex);return;}
        auto* maps=pa.array<TimelineMap>(max_rows);
        Size mi=0,work=0;
        for(Size pi=0;pi<ex.n_panels;++pi) {
            auto& pnl=ex.panels[pi];
            const auto pref=ex.prefixes?ex.prefixes[pi]:IntervalFlat{};
            for(U32 y=0;y<side;++y) {
                const PatchRow shown=pref.shown?pref.shown->row[y]:PatchRow{};
                const PatchRow pass=pref.carry?pref.carry->row[y]:PatchRow{};
                const auto* strip=pnl.row[y];
                const U32 active=strip?strip->mask.occupied:0;
                const U32 inherited=shown.mask|pass.mask;
                const U32 edges=strip?strip->mask.boundary:0;
                const U32 cuts=edges|shown.edges()|pass.edges();
                const U32 pieces=(active|inherited)&cuts;
                if(!pieces) continue;
                const U32 s_chg=strip?std::min<U32>(strip->mask.changes,
                                U32(std::popcount(pieces))*pnl.count):0;
                const U32 chg=U32(std::popcount(inherited&pieces))+s_chg;
                auto* values=pnl.plane[0].reserve(pyr0,y,pieces,chg);
                work+=std::popcount(pieces)+chg;
                maps[mi++]={{active,edges&active,pieces,cuts,
                    strip?(strip->temporal?off(strip->temporal):off(strip->step)):0,
                    strip?off(strip->runs):0,off(pnl.background),pnl.keep,pnl.restore,
                    ex.seed,pnl.count},
                    shown.mask,shown.starts,shown.colour,pass.mask,pass.starts,pass.colour,
                    off(pnl.plane[0].rows[y]),off(values),off(&pnl.plane[0].band[y])};
            }
        }
        if(!mi) {after_timelines(w,ex);return;}
        xla::map(w,Kernel::Timeline,lower::timeline,maps,mi,
                 work,mi*sizeof(TimelineMap)+work*12,work*12,
                 [&ex](Worker& q){after_timelines(q,ex);},nullptr,2*mi);
    }

    static void after_timelines(Worker& w,Exec& ex) {
        ex.end_shown=ex.end_carry=nullptr;
        ex.prefixes=nullptr;
        ex.panel_arena.retire(w.output);
        if(ex.cur_lv==0) ex.decode_arena.retire(w.output);
        ex.cur_k=0;
        ex.cur_k_lim=std::min(ex.levels[ex.cur_lv].depth,steps);
        step_support(w,ex);
    }

    static void step_support(Worker& w,Exec& ex) {
        const U32 k=ex.cur_k;
        if(k==ex.cur_k_lim) {launch_low_bands(w,ex);return;}
        auto& self=*ex.self;
        const auto& slab=w.team->pages();
        const auto& bl=ex.levels[ex.cur_lv];
        auto& dst_pyr=ex.pyr_arena[1-(k&1)];
        dst_pyr.enter(w.output);
        ex.sites_arena.enter(w.output);
        ex.pipe_arena.enter(w.output);

        const auto extent=self.g.axis[bl.depth-k];
        Size max_rows=ex.n_panels*(((side>>k)+1)/2);
        auto* rows= dst_pyr.array<tiles::Support>(max_rows);
        ex.sup_meta=dst_pyr.array<SupMeta>(max_rows);
        Size ng=0,work=0;

        for(Size pi=0;pi<ex.n_panels;++pi) {
            auto& pnl=ex.panels[pi];
            const auto owner=bl.tiles[pnl.tile_idx].owner;
            auto& src=pnl.plane[k&1];
            auto& dst=pnl.plane[1-(k&1)];
            std::fill_n(dst.band,side,BandRow{});
            const U32 width=std::min(side>>k,extent.x-(owner.left()>>k));
            const U32 height=std::min(side>>k,extent.y-(owner.top()>>k));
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
                const U32 cap=std::min(n*p,a.footprint+(j!=below?b.footprint:0));
                auto* low=dst.reserve(dst_pyr,y,pieces,cap);
                LiftCounts* counts_ptr=nullptr;
                SiteRun* desc=nullptr;
                U64 runs_off=0,sites_off=0;
                if(n) {
                    const Size bytes=sizeof(LiftCounts)+n*sizeof(SiteRun)+cap*sizeof(LiftSite);
                    auto* mem=static_cast<Byte*>(ex.sites_arena.get(bytes,alignof(LiftCounts)));
                    counts_ptr=::new(mem) LiftCounts{};
                    desc=reinterpret_cast<SiteRun*>(counts_ptr+1);
                    auto* data=reinterpret_cast<LiftSite*>(desc+n);
                    runs_off=byte_offset(slab,desc);
                    sites_off=byte_offset(slab,data);
                }
                rows[ng]={a.active,a.starts,b.active,b.starts,
                    a.active?byte_offset(slab,src.rows[j]):0,
                    b.active?byte_offset(slab,src.rows[below]):0,
                    pieces,cuts,width,sizeof(FrameClaim),byte_offset(slab,&ex.seed),instants,
                    byte_offset(slab,&pnl.events[0].tick),runs_off,sites_off,
                    byte_offset(slab,dst.rows[y]),byte_offset(slab,low),
                    byte_offset(slab,&dst.band[y]),pnl.independent};
                ex.sup_meta[ng++]={U32(pi),y,counts_ptr,desc};
                work+=p+cap;
            }
        }
        ex.n_sup=ng;
        auto done=[&ex](Worker& q){after_support(q,ex);};
        if(!ng) {done(w);return;}
        xla::map(w,Kernel::Support,lower::support_row,rows,ng,
                 work,ng*sizeof(tiles::Support)+work*32,work*24,done,nullptr,2*ng);
    }

    static void after_support(Worker& w,Exec& ex) {
        auto& self=*ex.self;
        const auto& slab=w.team->pages();
        const U32 k=ex.cur_k;
        ex.pyr_arena[k&1].retire(w.output);
        ex.quads_arena.enter(w.output);
        ex.pipe_arena.enter(w.output);

        for(Size i=0;i<ex.n_sup;++i) {
            const auto m=ex.sup_meta[i];
            auto& pnl=ex.panels[m.panel];
            self.metrics.lifted+=pnl.plane[1-(k&1)].band[m.y].lifted;
            if(!m.counts) continue;
            const LiftCounts c=*m.counts;
            self.metrics.representatives+=c.sites;
            ex.lift_digit_bytes+=digit_unit*Size(c.digit_units);
            if(!c.count) continue;
            const Size j=c.count,signals=c.temporal;
            auto* mem=ex.quads_arena.get(3*(j*sizeof(Sample)+signals*sizeof(Quad)),alignof(Sample));
            auto* labels=::new(mem) Sample[3*j];
            if(signals) ::new(labels+3*j) Quad[3*signals];

            auto* node=ex.pipe_arena.make<LiftGroupFlat>(
                nullptr,byte_offset(slab,m.desc),byte_offset(slab,labels),c);
            if(ex.lift_tail) ex.lift_tail->next=node;else ex.lift_head=node;
            ex.lift_tail=node;
            ++ex.lift_groups;
            ex.lift_runs+=j;
            ex.lift_sites+=c.sites;

            const auto& tb=ex.levels[ex.cur_lv].tiles[pnl.tile_idx];
            for(U32 b=0;b<3;++b) {
                const U32 slot=row_number(k,m.y,b);
                pnl.samples[slot]={labels+b*j,j};
                if(U32 rr=tb.row_slot[slot]) {
                    --rr;
                    auto* sn=ex.pipe_arena.make<Exec::SampleNode>(nullptr,labels+b*j,j);
                    if(ex.row_tail[rr]) ex.row_tail[rr]->next=sn;else ex.row_head[rr]=sn;
                    ex.row_tail[rr]=sn;
                    ++ex.row_parts[rr];
                    ex.row_samples[rr]+=j;
                }
            }
        }
        ++ex.cur_k;
        step_support(w,ex);
    }

    static void launch_low_bands(Worker& w,Exec& ex) {
        const auto& slab=w.team->pages();
        const U32 lv=ex.cur_lv,k=ex.cur_k_lim;
        const auto& bl=ex.levels[lv];
        const lower::Timeline empty{0,byte_offset(slab,&ex.seed)};

        if(bl.depth<=steps) {
            ex.quads_arena.enter(w.output);
            ex.pipe_arena.enter(w.output);
            auto* rows=ex.pipe_arena.array<LowBand>(ex.n_panels);
            auto* meta=ex.pipe_arena.array<RootLowMeta>(ex.n_panels);
            Size nr=0,lanes=0;
            for(Size pi=0;pi<ex.n_panels;++pi) {
                auto& pnl=ex.panels[pi];
                const auto& src=pnl.plane[k&1];
                const auto low=src.band[0].active?src.rows[0][0]:empty;
                const bool init=(pi==ex.sq_p_lo[pnl.tile_idx]);
                const Size n=std::popcount(low.mask)+init;
                if(!n) continue;
                auto* tail=ex.quads_arena.array<Sample>(n);
                auto* qds=ex.quads_arena.array<Quad>(n);
                auto* cnt=ex.pipe_arena.make<Size>(Size(0));
                const auto o=bl.tiles[pnl.tile_idx].owner;
                const U32 site=(o.y%side)*side+(o.x%side);
                rows[nr]={low.mask,low.offset,byte_offset(slab,&pnl.events[0].tick),
                          byte_offset(slab,tail),byte_offset(slab,qds),byte_offset(slab,cnt),
                          site,sizeof(FrameClaim),U32(init),1};
                meta[nr++]={U32(pi),tail,cnt};
                lanes+=n;
            }
            auto finish_root=[&ex,meta,nr,k,lv](Worker& q) {
                ex.pyr_arena[k&1].retire(q.output);
                ex.claims_arena[lv&1].retire(q.output);
                ex.pipe_arena.enter(q.output);
                const auto& tb=ex.levels[lv].tiles[0];
                const U32 rr_plus=tb.row_slot[root_slot];
                for(Size i=0;i<nr;++i) {
                    const Size cnt=*meta[i].count;
                    if(!cnt) continue;
                    ex.panels[meta[i].panel].samples[root_slot]={meta[i].tail,cnt};
                    if(rr_plus) {
                        const U32 rr=rr_plus-1;
                        auto* sn=ex.pipe_arena.make<Exec::SampleNode>(nullptr,meta[i].tail,cnt);
                        if(ex.row_tail[rr]) ex.row_tail[rr]->next=sn;else ex.row_head[rr]=sn;
                        ex.row_tail[rr]=sn;
                        ++ex.row_parts[rr];
                        ex.row_samples[rr]+=cnt;
                    }
                }
                launch_stage3_lift(q,ex);
            };
            if(!lanes) {finish_root(w);return;}
            xla::map(w,Kernel::LowBand,lower::low_band,rows,nr,
                     lanes,nr*sizeof(LowBand)+lanes*24,lanes*16,finish_root,nullptr,2*nr);
            return;
        }

        // Non-root block level: emit LowPoints and run 5-step XLA promotion DAG.
        ex.promote_scratch.enter(w.output);
        Size total_lows=0,parts=0;
        for(Size pi=0;pi<ex.n_panels;++pi) {
            const auto& src=ex.panels[pi].plane[k&1];
            const auto m=src.band[0].active?src.rows[0][0].mask:0ULL;
            total_lows+=std::popcount(m);
            parts+=m!=0;
        }
        if(!total_lows) {
            ex.pyr_arena[k&1].retire(w.output);
            ex.claims_arena[lv&1].retire(w.output);
            ex.promote_scratch.retire(w.output);
            ex.pipe_arena.enter(w.output);
            const U32 np=ex.levels[lv+1].count;
            ex.tile_claims=zeros<std::span<const FrameClaim>>(ex.pipe_arena,np);
            ++ex.cur_lv;
            start_block_level(w,ex);
            return;
        }
        auto* lows=ex.promote_scratch.array<LowPoint>(total_lows);
        auto* rows=ex.promote_scratch.array<LowBand>(parts);
        Size off_lp=0,ri=0;
        for(Size pi=0;pi<ex.n_panels;++pi) {
            const auto& pnl=ex.panels[pi];
            const auto& src=pnl.plane[k&1];
            const auto low=src.band[0].active?src.rows[0][0]:empty;
            if(!low.mask) continue;
            const auto& tb=bl.tiles[pnl.tile_idx];
            const U32 local_site=(tb.owner.y%side)*side+(tb.owner.x%side);
            const U32 packed_site=(tb.parent_idx<<10)|local_site;
            rows[ri++]={low.mask,low.offset,byte_offset(slab,&pnl.events[0].tick),
                        byte_offset(slab,lows+off_lp),0,0,packed_site,sizeof(FrameClaim),0,0};
            off_lp+=std::popcount(low.mask);
        }
        xla::map(w,Kernel::LowBand,lower::low_band,rows,parts,
                 total_lows,parts*sizeof(LowBand)+total_lows*16,total_lows*8,
                 [&ex,lows,total_lows,k,lv](Worker& q) {
                     ex.pyr_arena[k&1].retire(q.output);
                     ex.claims_arena[lv&1].retire(q.output);
                     promote_lows(q,ex,lows,total_lows);
                 },nullptr,2*parts);
    }

    static void promote_lows(Worker& w,Exec& ex,LowPoint* lows,Size n) {
        ex.promote_scratch.enter(w.output);
        auto* keys=ex.promote_scratch.array<PromotedKey>(n);
        Vectors v0{};
        v0.args.shape[0]=0;v0.args.shape[1]=n;
        v0.threads=align(n,32);v0.row_threads=1;
        v0.set(w,0,reinterpret_cast<U32*>(lows),n*3);
        v0.set(w,2,reinterpret_cast<U64*>(keys),n*2);
        v0.map(w,{Kernel::PromoteStep,n,n*28,n*4},{n,0,0,std::max<Size>(1,n/16),28},
            [lows,keys](Worker&,Size i) {
                const U64 ps=lows[i].site,tk=lows[i].tick;
                keys[i]={((ps>>10)<<42)|(tk<<10)|(ps&1023),lows[i].colour,0};
            },[&ex,keys,n](Worker& q) {
                ex.promote_scratch.enter(q.output);
                const U32 np=ex.levels[ex.cur_lv+1].count;
                const Slot32 kbits=np>1?(42+std::bit_width(np-1)):(10+std::bit_width(ex.self->g.n));
                xla::sort(q,ex.promote_scratch,keys,n,kbits,[&ex,n](Worker& r,PromotedKey* sorted) {
                    ex.promote_scratch.enter(r.output);
                    auto* cflags=ex.promote_scratch.array<Size>(n+1);
                    auto* lflags=ex.promote_scratch.array<Size>(n+1);
                    Vectors v1{};
                    v1.args.shape[0]=1;v1.args.shape[1]=n;
                    v1.threads=align(n,32);v1.row_threads=1;
                    v1.set(r,1,reinterpret_cast<U64*>(sorted),n*2);
                    v1.set(r,2,cflags,n+1);
                    v1.set(r,3,lflags,n+1);
                    v1.map(r,{Kernel::PromoteStep,n,n*32,n*4},{n,0,0,std::max<Size>(1,n/16),32},
                        [sorted,cflags,lflags](Worker&,Size i) {
                            const U64 k=sorted[i].key,prev=i?sorted[i-1].key:UINT64_MAX;
                            cflags[i]=(i==0 || (prev>>10)!=(k>>10));
                            lflags[i]=(i==0 || (prev>>5)!=(k>>5));
                        },[&ex,sorted,cflags,lflags,n](Worker& s) {
                            struct ScanJoin2 { Size left,nc,nl; };
                            auto* st=s.output.make<ScanJoin2>(Size(2),Size(0),Size(0));
                            auto finish=[&ex,sorted,cflags,lflags,n,st](Worker& u) {
                                u.arrived(st->left,[&ex,sorted,cflags,lflags,n,st](Worker& z) {
                                    emit_promoted_claims(z,ex,sorted,cflags,lflags,n,st->nc,st->nl);
                                });
                            };
                            s.submit(s.near(1),[cflags,n,st,finish](Worker& t) {
                                xla::associative_scan(t,n,cflags,[st,finish](Worker& u,Size nc){st->nc=nc;finish(u);});
                            });
                            xla::associative_scan(s,n,lflags,[st,finish](Worker& u,Size nl){st->nl=nl;finish(u);});
                        });
                });
            });
    }

    static void emit_promoted_claims(Worker& w,Exec& ex,PromotedKey* sorted,
                                     Size* cranks,Size* lranks,Size n,Size n_claims,Size n_lines) {
        const auto& slab=w.team->pages();
        const U32 next_lv=ex.cur_lv+1,np=ex.levels[next_lv].count;
        auto& nca=ex.claims_arena[next_lv&1];
        nca.enter(w.output);
        auto* mem=static_cast<U64*>(nca.get(n_claims*sizeof(FrameClaim)+n_lines*sizeof(U64),8));
        auto* claims=reinterpret_cast<FrameClaim*>(mem);
        auto* idx_tbl=mem+n_claims*4;
        auto* words=nca.array<U32>(2*n_lines+n);
        auto* bounds=zeros<U32>(nca,2*Size(np));
        const U64 idx_base=byte_offset(slab,idx_tbl),words_base=byte_offset(slab,words);

        Vectors v2{};
        v2.args.shape[0]=2;v2.args.shape[1]=n;
        v2.args.shape[2]=idx_base;v2.args.shape[3]=words_base;
        v2.threads=align(n,32);v2.row_threads=1;
        v2.set(w,0,reinterpret_cast<U32*>(mem),(n_claims*4+n_lines)*2);
        v2.set(w,1,reinterpret_cast<U64*>(sorted),n*2);
        v2.set(w,2,cranks,n+1);
        v2.set(w,3,lranks,n+1);
        v2.set(w,4,words,2*n_lines+n);
        v2.set(w,5,bounds,2*Size(np));
        v2.map(w,{Kernel::PromoteStep,n,n*48,n*8},{n,0,0,std::max<Size>(1,n/16),48},
            [sorted,cranks,lranks,n,claims,idx_tbl,words,bounds,idx_base,words_base](Worker&,Size i) {
                const U64 k=sorted[i].key,prev=i?sorted[i-1].key:UINT64_MAX;
                if(i==0 || (prev>>5)!=(k>>5)) {
                    const Size li=lranks[i],wi=2*li+i;
                    const U64 pt_line=k>>5;
                    U32 cmask=0;
                    for(Size j=i;j<n && (sorted[j].key>>5)==pt_line;++j) {
                        cmask|=1u<<(U32(sorted[j].key)&31);
                        words[wi+2+(j-i)]=sorted[j].colour;
                    }
                    words[wi]=cmask;words[wi+1]=cmask;
                    idx_tbl[li]=words_base+wi*4;
                }
                if(i==0 || (prev>>10)!=(k>>10)) {
                    const Size ci=cranks[i],l0=lranks[i];
                    const U64 pt_tick=k>>10;
                    const U32 pid=U32(k>>42),tick=U32(pt_tick&0xffffffffu);
                    U32 rmask=0;
                    Size j=i;
                    for(;j<n && (sorted[j].key>>10)==pt_tick;++j)
                        rmask|=1u<<U32((sorted[j].key>>5)&31);
                    claims[ci]={idx_base+l0*8,tick,rmask,U32(j-i),pid,0,0};
                    if(i==0 || U32(prev>>42)!=pid) bounds[pid*2]=U32(ci);
                    if(j>=n || U32(sorted[j].key>>42)!=pid) bounds[pid*2+1]=U32(ci+1);
                }
            },[&ex,claims,bounds,np,next_lv](Worker& q) {
                ex.promote_scratch.retire(q.output);
                ex.pipe_arena.enter(q.output);
                ex.tile_claims=ex.pipe_arena.array<std::span<const FrameClaim>>(np);
                for(U32 pid=0;pid<np;++pid) {
                    const U32 lo=bounds[pid*2],hi=bounds[pid*2+1];
                    ex.tile_claims[pid]={claims+lo,hi>lo?Size(hi-lo):0};
                }
                ex.cur_lv=next_lv;
                start_block_level(q,ex);
            });
    }

    static void launch_stage3_lift(Worker& w,Exec& ex) {
        if(!ex.lift_sites) {
            ex.sites_arena.retire(w.output);
            launch_stage3_project(w,ex);
            return;
        }
        auto& slab=w.team->pages();
        ex.stage3_scratch.enter(w.output);
        ex.coeff_arena.enter(w.output);

        auto* runs=ex.stage3_scratch.array<LiftRun>(ex.lift_runs);
        auto* map=ex.stage3_scratch.array<LiftLayout>(ex.lift_groups);
        auto& iso_arena=ex.release.observe?w.output:ex.coeff_arena;
        U64 digits=ex.lift_digit_bytes?
            byte_offset(slab,iso_arena.get(ex.lift_digit_bytes,alignof(RankWord))):0;

        U32 left=0,right=U32(ex.lift_sites);
        auto* front=runs;
        auto* back=runs+ex.lift_runs;
        Size gi=0;
        for(auto* p=ex.lift_head;p;p=p->next) {
            const auto a=p->sizes;
            map[gi++]={p->runs_off,p->labels_off,digits,byte_offset(slab,front),
                       byte_offset(slab,back),a.direct,left,right,a.count,0};
            const U32 cnt=std::popcount(a.direct);
            front+=cnt;back-=a.count-cnt;
            digits+=digit_unit*U64(a.digit_units);
            left+=a.sites-a.temporal;right-=a.temporal;
        }
        const Size solo=Size(front-runs);
        xla::map(w,Kernel::Layout,lower::layout,map,ex.lift_groups,
                 ex.lift_runs,ex.lift_groups*sizeof(LiftLayout)+ex.lift_runs*48,ex.lift_runs*8,
                 [&ex,runs,solo](Worker& q) {
                     auto& s=q.team->pages();
                     auto x=borrow(s,runs,ex.lift_runs,4,8);
                     Operation op{Kernel::Lift,nullptr,0,ex.lift_sites};
                     op.isolated_rows=solo;
                     ex.devices->lift_grid(q,x,op,lower::lift_row,
                         [&ex](Worker& r,const Operation& res) {
                             auto& d=ex.self->metrics.device;
                             d.cpu_color+=res.vector_sites;
                             d.air_color+=res.lanes-res.tensor_sites-res.vector_sites;
                             d.ane_color+=res.tensor_sites;
                             d.ane_lanes+=res.planes*ex.devices->spatial;
                             if(res.planes) {
                                 d.ane_calls+=res.planes;
                                 d.ane_ns+=res.ns;
                                 d.ane_submit_ns+=res.submit_ns;
                                 d.gather_ns+=res.gather_ns;
                                 d.ready_ns+=res.ready_ns;
                                 d.queue_ns+=res.queue_ns;
                                 d.reply_ns+=res.reply_ns;
                                 d.scatter_ns+=res.scatter_ns;
                             }
                             ex.sites_arena.retire(r.output);
                             ex.stage3_scratch.retire(r.output);
                             launch_stage3_project(r,ex);
                         });
                 });
    }

    static void launch_stage3_project(Worker& w,Exec& ex) {
        auto& self=*ex.self;
        const auto& slab=w.team->pages();
        ex.stage3_scratch.enter(w.output);

        Size nc=0,parts=0,samples=0;
        for(Size rr=0;rr<ex.n_rank_rows;++rr) if(ex.row_parts[rr]) {
            ++nc;parts+=ex.row_parts[rr];samples+=ex.row_samples[rr];
        }
        if(ex.release.observe && samples) {
            auto* obs=w.output.array<ObservedRef>(samples);
            Size oi=0;
            for(Size rr=0;rr<ex.n_rank_rows;++rr) {
                const U32 d=ex.rank_rows[rr].depth;
                const U64 base=ex.rank_rows[rr].base;
                for(auto* sn=ex.row_head[rr];sn;sn=sn->next)
                    for(const auto& p:std::span(sn->ptr,sn->n)) if(p.mask()) {
                        const auto* bytes=p.starts?Digits::direct(w.output,slab,p):slab.data()+(p.source>>16);
                        if(bytes) obs[oi++]={p.tick,d,base,reinterpret_cast<const RankWord*>(bytes)};
                    }
            }
            self.observed_refs={obs,oi};
        }
        if(!nc) {
            ex.quads_arena.retire(w.output);
            ex.stage3_scratch.retire(w.output);
            launch_stage4_pack(w,ex);
            return;
        }

        auto* clocks=zeros<ClockRow>(ex.stage3_scratch,nc);
        auto* cr_rr=ex.stage3_scratch.array<Size>(nc);
        auto* sruns=ex.stage3_scratch.array<SampleRun>(parts);
        auto* pts=ex.stage3_scratch.array<Point>(samples);
        const BufferView y_view=borrow(slab,pts,samples,2,8);
        const U64 filt_off=byte_offset(slab,self.g.supports);

        Size ci=0,ri=0,off=0;
        for(Size rr=0;rr<ex.n_rank_rows;++rr) if(ex.row_parts[rr]) {
            auto* first=sruns+ri;
            const Size lo=off;
            for(auto* sn=ex.row_head[rr];sn;sn=sn->next) {
                sruns[ri++]={byte_offset(slab,sn->ptr),sn->n};
                off+=sn->n;
            }
            auto& a=clocks[ci];
            a.runs=byte_offset(slab,first);a.parts=ex.row_parts[rr];a.bound=off-lo;
            a.filters=filt_off;a.points=y_view.offset;a.first=lo;
            cr_rr[ci++]=rr;
        }

        xla::map(w,Kernel::FoldClock,lower::fold_clock,clocks,nc,
                 samples,nc*sizeof(ClockRow)+samples*32,samples*16,
                 [&ex,clocks,cr_rr,nc,y_view](Worker& q) {
                     auto& s=q.team->pages();
                     ex.coeff_arena.enter(q.output);
                     ex.stage3_scratch.enter(q.output);
                     Size nr=0;
                     for(Size i=0;i<nc;++i) {
                         auto& a=clocks[i];
                         ex.self->metrics.changes+=a.changes;
                         ex.self->metrics.products+=a.products;
                         ex.self->metrics.device.identity_rows+=a.direct;
                         const Size n=a.targets+a.direct;
                         const Size rr=cr_rr[i];
                         ex.rank_rows[rr].count=U32(n);
                         if(n) {
                             auto* res=ex.coeff_arena.array<ResultCell>(n);
                             ex.rank_rows[rr].results=byte_offset(s,res);
                             a.results=ex.rank_rows[rr].results;
                         }
                         nr+=a.targets;
                     }
                     BufferView x_view{};
                     if(nr) {
                         auto* ms=ex.stage3_scratch.array<Measurement>(nr);
                         x_view=borrow(s,ms,nr,4,8);
                     }
                     Size mfirst=0;
                     for(Size i=0;i<nc;++i) {
                         clocks[i].measures=x_view.offset+mfirst*sizeof(Measurement);
                         mfirst+=clocks[i].targets;
                     }
                     xla::map(q,Kernel::Contrast,lower::contrast,clocks,nc,
                              nr+nc,nc*sizeof(ClockRow)+nr*48,(nr+nc)*24,
                              [&ex,clocks,nc,nr,x_view,y_view](Worker& r) {
                                  schedule_contraction(r,ex,clocks,nc,nr,x_view,y_view);
                              });
                 });
    }

    static void schedule_contraction(Worker& w,Exec& ex,ClockRow* clocks,Size nc,
                                     Size nr,BufferView x_view,BufferView y_view) {
        auto& slab=w.team->pages();
        ex.coeff_arena.enter(w.output);
        Size pfirst=0;
        for(Size i=0;i<nc;++i) {
            auto& a=clocks[i];
            a.column=pfirst-a.first;
            pfirst+=a.sources;
            if(a.storage)
                a.storage=byte_offset(slab,ex.coeff_arena.get(a.storage,alignof(RankWord)));
            if(i) {
                const auto& prev=clocks[i-1];
                a.targets+=prev.targets;a.operations+=prev.operations;
                a.products+=prev.products;a.quads+=prev.quads;a.capacity+=prev.capacity;
            }
        }
        if(!nr) {
            ex.quads_arena.retire(w.output);
            ex.stage3_scratch.retire(w.output);
            launch_stage4_pack(w,ex);
            return;
        }
        auto segments=borrow(slab,clocks,nc,sizeof(ClockRow)/8,8);
        const auto product=ex.self->g.wide?Kernel::Wide:Kernel::Project;
        const ClockRow zero{};
        auto ep=[&](Size i)->const ClockRow& {return i?clocks[i-1]:zero;};
        auto col=[&](Size i){const auto& a=ep(i);return a.column+a.first+a.sources;};
        auto grid=[&](Range rg,Size bytes) {
            return Devices::row_grid(ep(rg.hi).targets-ep(rg.lo).targets,bytes,
                                     x_view.strides[0]+y_view.strides[0]);
        };
        auto price=[&](Range rg) {
            const auto &a=ep(rg.lo),&z=ep(rg.hi);
            const Size n=z.targets-a.targets;
            if(!n) return Demand{};
            const Size ops=z.operations-a.operations,columns=col(rg.hi)-col(rg.lo);
            const Size input=(sizeof(Measurement)+2*sizeof(U64))*n+
                             sizeof(Point)*columns+sizeof(Quad)*(z.quads-a.quads);
            Demand d{product,ops,input,(ex.self->g.wide?8:2)*ops};
            d.parallelism=std::min(grid(rg,input).groups(),w.team->size());
            d.columns=columns;
            return d;
        };
        auto fit=[&](Range rg,Size pitch) {
            Size limit=col(rg.lo)+pitch,lo=rg.lo,hi=rg.hi;
            while(hi-lo>1) {
                auto mid=lo+(hi-lo)/2;
                if(col(mid)<=limit) lo=mid;else hi=mid;
            }
            return Range{rg.lo,lo};
        };
        Size* pending=nullptr;
        ex.devices->pool.schedule(Range{0,nc},price,fit,
            [](Range& rest,Range prefix){rest.lo=prefix.hi;},
            [&](Range rg,Demand d,Router::Route route,bool cut) {
                if(cut) {
                    if(!pending) {
                        ex.pipe_arena.enter(w.output);
                        pending=ex.pipe_arena.make<Size>(Size(1));
                    }
                    std::atomic_ref<Size>(*pending).fetch_add(1,std::memory_order_relaxed);
                }
                const auto &a=ep(rg.lo),&z=ep(rg.hi);
                const Size terms=z.products-a.products,slots=z.capacity-a.capacity;
                Operation op{product,nullptr,0,d.lanes};
                op.segments=slice(segments,rg.lo,0,rg.hi-rg.lo,segments.sizes[1]);
                op.columns=d.columns;
                auto measures=slice(x_view,a.targets,0,z.targets-a.targets,x_view.sizes[1]);
                ex.devices->rows(w,measures,y_view,route,op,grid(rg,d.bytes),lower::contract,
                    [&ex,pending,terms,slots,n=measures.sizes[0],bytes=d.bytes](Worker& q,const Operation& res) {
                        auto& cost=ex.self->metrics.device;
                        auto add=[&](uint64_t& x,uint64_t v) {
                            if(pending) std::atomic_ref<uint64_t>(x).fetch_add(v,std::memory_order_relaxed);
                            else x+=v;
                        };
                        if(res.engine==Engine::Vector) {
                            add(cost.cpu_products,terms);
                            add(cost.cpu_wide_lanes,res.lanes);
                        } else {
                            add(cost.gpu_products,terms);
                            add(cost.gpu_lanes,res.lanes);add(cost.q32_slots,slots);
                            add(cost.q32_rows,n);add(cost.q32_inputs,bytes);
                            add(cost.gpu_calls,1);add(cost.gpu_ns,res.ns);
                        }
                        if(!pending || std::atomic_ref<Size>(*pending).fetch_sub(1,std::memory_order_acq_rel)==1) {
                            ex.quads_arena.retire(q.output);
                            ex.stage3_scratch.retire(q.output);
                            launch_stage4_pack(q,ex);
                        }
                    });
            });
    }

    static void launch_stage4_pack(Worker& w,Exec& ex) {
        auto& self=*ex.self;
        auto& slab=w.team->pages();
        auto& ps=ex.pack_scratch;
        ps.enter(w.output);
        const Size n_rows=ex.n_rank_rows;
        if(!n_rows) {
            ex.coeff_arena.retire(w.output);
            compact_and_collapse(w,ex,nullptr,nullptr,nullptr,nullptr,0,0);
            return;
        }
        auto* row_offs=ps.array<Size>(n_rows+1);
        Vectors v0{};
        v0.args.shape[0]=n_rows;v0.args.shape[1]=self.g.n;v0.args.shape[2]=0;
        v0.threads=align(n_rows,32);v0.row_threads=1;
        v0.set(w,0,reinterpret_cast<U64*>(slab.data()),1);
        v0.set(w,1,reinterpret_cast<U64*>(ex.rank_rows),n_rows*3);
        v0.set(w,2,self.g.position,self.g.n);
        v0.set(w,3,self.g.group_id,self.g.num_groups);
        v0.set(w,4,row_offs,n_rows+1);
        v0.map(w,{Kernel::ResultIndex,n_rows,n_rows*40,n_rows*8},
            {n_rows,0,0,std::max<Size>(1,n_rows/16),40},
            [&slab,rows=ex.rank_rows,row_offs](Worker&,Size i) {
                const auto& r=rows[i];
                const auto* cells=reinterpret_cast<const ResultCell*>(slab.data()+r.results);
                Size live=0;
                for(U32 j=0;j<r.count;++j) live+=cells[j].address!=0;
                row_offs[i]=live;
            },[&ex,row_offs,n_rows](Worker& q) {
                xla::associative_scan(q,n_rows,row_offs,[&ex,row_offs,n_rows](Worker& r,Size n_live) {
                    ex.self->closure.occupied_packets=n_live;
                    if(!n_live) {
                        ex.coeff_arena.retire(r.output);
                        compact_and_collapse(r,ex,nullptr,nullptr,nullptr,nullptr,0,0);
                        return;
                    }
                    emit_and_sort_items(r,ex,row_offs,n_rows,n_live);
                });
            });
    }

    static void emit_and_sort_items(Worker& w,Exec& ex,Size* row_offs,Size n_rows,Size n_live) {
        auto& self=*ex.self;
        auto& slab=w.team->pages();
        auto& ps=ex.pack_scratch;
        ps.enter(w.output);
        auto* items=ps.array<RankItem>(n_live);
        Vectors v1{};
        v1.args.shape[0]=n_rows;v1.args.shape[1]=self.g.n;v1.args.shape[2]=1;
        v1.threads=align(n_rows,32);v1.row_threads=1;
        v1.set(w,0,reinterpret_cast<U64*>(slab.data()),1);
        v1.set(w,1,reinterpret_cast<U64*>(ex.rank_rows),n_rows*3);
        v1.set(w,2,self.g.position,self.g.n);
        v1.set(w,3,self.g.group_id,self.g.num_groups);
        v1.set(w,4,row_offs,n_rows+1);
        v1.set(w,5,reinterpret_cast<U64*>(items),n_live*3);
        v1.map(w,{Kernel::ResultIndex,n_live,n_rows*32+n_live*40,n_live*8},
            {n_rows,0,0,std::max<Size>(1,n_rows/16),48},
            [&slab,&g=self.g,rows=ex.rank_rows,row_offs,items](Worker&,Size i) {
                const auto& r=rows[i];
                const auto* cells=reinterpret_cast<const ResultCell*>(slab.data()+r.results);
                Size at=row_offs[i];
                for(U32 j=0;j<r.count;++j) if(cells[j].address) {
                    const U32 t=cells[j].tick,k=t?g.position[t]+1:0;
                    items[at++]={g.group_id[r.depth*g.n+k],cells[j].air_bytes,r.base,cells[j].address};
                }
            },[&ex,items,n_live](Worker& q) {
                ex.pack_scratch.enter(q.output);
                const Slot32 kbits=ex.self->g.num_groups>1?
                    std::bit_width(ex.self->g.num_groups-1):0;
                xla::sort(q,ex.pack_scratch,items,n_live,kbits,[&ex,n_live](Worker& r,RankItem* sorted) {
                    count_and_pack_channels(r,ex,sorted,n_live);
                });
            });
    }

    static void count_and_pack_channels(Worker& w,Exec& ex,RankItem* sorted,Size n_live) {
        auto& self=*ex.self;
        auto& slab=w.team->pages();
        auto& ps=ex.pack_scratch;
        ps.enter(w.output);
        const Size num_g=self.g.num_groups,total_ch=num_g*4;
        auto* glo=zeros<U32>(ps,num_g);
        auto* ghi=zeros<U32>(ps,num_g);

        Vectors vb{};
        vb.args.shape[0]=n_live;
        vb.threads=align(n_live,32);vb.row_threads=1;
        vb.set(w,0,reinterpret_cast<U64*>(sorted),n_live*3);
        vb.set(w,1,glo,num_g);
        vb.set(w,2,ghi,num_g);
        vb.map(w,{Kernel::GroupBounds,n_live,n_live*24+num_g*8,n_live*4},
            {n_live,0,0,std::max<Size>(1,n_live/16),24},
            [sorted,n_live,glo,ghi](Worker&,Size i) {
                const U32 g=sorted[i].tick;
                if(i==0 || sorted[i-1].tick!=g) glo[g]=U32(i);
                if(i+1==n_live || sorted[i+1].tick!=g) ghi[g]=U32(i+1);
            },[&ex,sorted,n_live,glo,ghi,num_g,total_ch](Worker& q) {
                auto& s=q.team->pages();
                auto& p=ex.pack_scratch;
                p.enter(q.output);
                auto* p_off=p.array<Size>(total_ch+1);
                auto* d_off=p.array<Size>(total_ch+1);
                auto* e_off=p.array<Size>(total_ch+1+num_g);

                Vectors vc{};
                vc.args.shape[0]=total_ch;
                vc.threads=total_ch*32;vc.row_threads=32;
                vc.set(q,0,s.data(),1);
                vc.set(q,1,reinterpret_cast<U64*>(sorted),n_live*3);
                vc.set(q,2,glo,num_g);
                vc.set(q,3,ghi,num_g);
                vc.set(q,4,p_off,total_ch+1);
                vc.set(q,5,d_off,total_ch+1);
                vc.set(q,6,e_off,total_ch+1+num_g);
                vc.map(q,{Kernel::ChannelCount,n_live*4,n_live*36+total_ch*32,n_live*16},
                    {total_ch,0,0,std::max<Size>(1,total_ch/16),32},
                    [&s,sorted,glo,ghi,p_off,d_off,e_off,total_ch](Worker&,Size idx) {
                        const Size g=idx>>2,c=idx&3;
                        const U32 lo=glo[g],hi=ghi[g];
                        Size pn=0,dn=0,en=0,ab=0;
                        for(U32 j=lo;j<hi;++j) {
                            const auto& it=sorted[j];
                            const auto& rw=*reinterpret_cast<const RankWord*>(s.data()+it.word);
                            const U16 m=rw.mask[c];
                            if(m) {++pn;dn+=std::popcount(m);en+=rw.more[c];}
                            if(c==0) ab+=it.air_bytes;
                        }
                        p_off[idx]=pn;d_off[idx]=dn;e_off[idx]=en;
                        if(c==0) e_off[total_ch+1+g]=ab;
                    },[&ex,sorted,n_live,glo,ghi,p_off,d_off,e_off,num_g,total_ch](Worker& r) {
                        U64 air_b=0;
                        for(Size g=0;g<num_g;++g) air_b+=e_off[total_ch+1+g];
                        ex.self->closure.air_payload=air_b;
                        struct ScanJoin3 { Size left,np,nd,nc; };
                        auto* st=r.output.make<ScanJoin3>(Size(3),Size(0),Size(0),Size(0));
                        auto finish=[&ex,sorted,n_live,glo,ghi,p_off,d_off,e_off,num_g,total_ch,st](Worker& u) {
                            u.arrived(st->left,[&ex,sorted,n_live,glo,ghi,p_off,d_off,e_off,num_g,total_ch,st](Worker& z) {
                                pack_channel_slices(z,ex,sorted,n_live,glo,ghi,p_off,d_off,e_off,num_g,total_ch,st->np,st->nd,st->nc);
                            });
                        };
                        r.submit(r.near(1),[p_off,total_ch,st,finish](Worker& s1) {
                            xla::associative_scan(s1,total_ch,p_off,[st,finish](Worker& u,Size np){st->np=np;finish(u);});
                        });
                        r.submit(r.near(2),[d_off,total_ch,st,finish](Worker& s2) {
                            xla::associative_scan(s2,total_ch,d_off,[st,finish](Worker& u,Size nd){st->nd=nd;finish(u);});
                        });
                        xla::associative_scan(r,total_ch,e_off,[st,finish](Worker& u,Size nc){st->nc=nc;finish(u);});
                    });
            });
    }

    static void pack_channel_slices(Worker& w,Exec& ex,RankItem* sorted,Size n_live,
                                    U32* glo,U32* ghi,Size* p_off,Size* d_off,Size* e_off,
                                    Size num_g,Size total_ch,Size n_pairs,Size n_digits,Size n_carry) {
        auto& self=*ex.self;
        auto& slab=w.team->pages();
        auto& ps=ex.pack_scratch;
        ps.enter(w.output);

        auto* high=zeros<U64>(ps,(self.g.depth+1)*4);
        U64 act_ch=0,thru=0;
        for(Size gid=0;gid<num_g;++gid) {
            const U32 d=self.g.group_depth[gid],t=self.g.group_tick[gid];
            for(U32 c=0;c<4;++c) if(d_off[gid*4+c+1]>d_off[gid*4+c]) {
                ++act_ch;
                auto& h=high[d*4+c];
                h=std::max(h,U64(t)+1);
            }
        }
        for(Size i=0;i<(self.g.depth+1)*4;++i) thru+=high[i];
        self.closure.active_channels=act_ch;
        self.closure.through=thru;

        auto* bounds=ps.array<U32>(num_g*2);
        for(Size g=0;g<num_g;++g) {bounds[g*2]=glo[g];bounds[g*2+1]=ghi[g];}
        const Size meta_words=num_g*2+3*(total_ch+1);
        auto* meta=ps.array<U64>(meta_words);
        std::copy_n(self.g.group_meta,num_g*2,meta);
        std::copy_n(p_off,total_ch+1,meta+num_g*2);
        std::copy_n(d_off,total_ch+1,meta+num_g*2+(total_ch+1));
        std::copy_n(e_off,total_ch+1,meta+num_g*2+2*(total_ch+1));

        auto* pairs=n_pairs?ps.array<ClaimPair>(n_pairs):nullptr;
        auto* digits=n_digits?w.output.array<U8>(n_digits):nullptr;
        auto* carry=n_carry?w.output.array<U8>(n_carry):nullptr;

        Vectors vp{};
        vp.args.shape[0]=total_ch;
        vp.threads=total_ch*32;vp.row_threads=32;
        vp.set(w,0,slab.data(),1);
        vp.set(w,1,reinterpret_cast<U64*>(sorted),n_live*3);
        vp.set(w,2,bounds,num_g*2);
        vp.set(w,3,meta,meta_words);
        if(n_pairs) vp.set(w,4,reinterpret_cast<U64*>(pairs),n_pairs*2);
        else vp.set(w,4,reinterpret_cast<U64*>(slab.data()),1);
        if(n_digits) vp.output(w,5,digits,n_digits);
        else vp.set(w,5,slab.data(),1);
        if(n_carry) vp.output(w,6,carry,n_carry);
        else vp.set(w,6,slab.data(),1);

        vp.map(w,{Kernel::ChannelPack,n_pairs+n_digits+n_carry,
                  n_live*36+n_pairs*16+n_digits+n_carry,n_live*16+n_digits+n_carry},
            {total_ch,0,0,std::max<Size>(1,total_ch/16),64},
            [&slab,&g=self.g,sorted,bounds,p_off,d_off,e_off,pairs,digits,carry](Worker&,Size idx) {
                const Size gid=idx>>2,c=idx&3;
                const U32 lo=bounds[gid*2],hi=bounds[gid*2+1];
                if(lo==hi) return;
                const U64 site_base=g.group_meta[gid*2]+c*g.group_meta[gid*2+1];
                Size pat=p_off[idx],dat=d_off[idx],eat=e_off[idx];
                for(U32 j=lo;j<hi;++j) {
                    const auto& it=sorted[j];
                    const auto& rw=*reinterpret_cast<const RankWord*>(slab.data()+it.word);
                    const U16 m=rw.mask[c];
                    if(!m) continue;
                    pairs[pat++]={site_base+it.base,m};
                    const U8* pay=rw.payload();
                    for(Size q=0;q<c;++q) pay+=std::popcount(rw.mask[q])+rw.more[q];
                    const Size dn=std::popcount(m);
                    copy_bytes(digits+dat,pay,dn);
                    dat+=dn;
                    if(const Size ex_n=rw.more[c]) {
                        copy_bytes(carry+eat,pay+dn,ex_n);
                        eat+=ex_n;
                    }
                }
            },[&ex,pairs,digits,carry,p_off,d_off,e_off,n_digits,n_carry](Worker& q) {
                ex.coeff_arena.retire(q.output);
                compact_and_collapse(q,ex,pairs,digits,carry,d_off,n_digits,n_carry,p_off,e_off);
            });
    }

    static void compact_and_collapse(Worker& w,Exec& ex,ClaimPair* pairs,U8* digits,U8* carry,
                                     Size* d_off,Size,Size,Size* p_off=nullptr,Size* e_off=nullptr) {
        auto& self=*ex.self;
        auto& ps=ex.pack_scratch;
        ps.enter(w.output);
        const Size L=self.g.layers;

        Size n_oct=1;
        if(e_off) for(Size id=0;id<L;++id) {
            const Size ch0=4*Size(self.g.layer_g_lo[id]),ch1=4*Size(self.g.layer_g_hi[id]);
            if(d_off[ch1]>d_off[ch0] && e_off[ch1]>e_off[ch0]) ++n_oct;
        }
        OctetsMap oct{ps.array<OctetRow>(n_oct)};
        oct.append(ps,ex.clock_buf,self.clock_size);
        auto* carry_row_idx=zeros<Size>(ps,L);
        if(e_off) for(Size id=0;id<L;++id) {
            const Size ch0=4*Size(self.g.layer_g_lo[id]),ch1=4*Size(self.g.layer_g_hi[id]);
            if(d_off[ch1]>d_off[ch0] && e_off[ch1]>e_off[ch0]) {
                carry_row_idx[id]=oct.count;
                oct.append(ps,carry+e_off[ch0],e_off[ch1]-e_off[ch0]);
            }
        }
        oct.run(w,[&ex,oct,carry_row_idx,pairs,digits,carry,p_off,d_off,e_off](Worker& q) {
            auto& s=q.team->pages();
            auto& p=ex.pack_scratch;
            p.enter(q.output);
            const auto& g=ex.self->g;
            const Size L=g.layers;

            const U32 clock_h=pyramid_height(ex.self->clock_size);
            const Size clock_words=ceil_div(ex.self->clock_size,64);
            Size total_cols=clock_h*MaskProjection::shard_count(clock_words);
            if(d_off) for(Size id=0;id<L;++id) {
                const Size ch0=4*Size(g.layer_g_lo[id]),ch1=4*Size(g.layer_g_hi[id]);
                if(d_off[ch1]==d_off[ch0]) continue;
                const Size plen=p_off[ch1]-p_off[ch0];
                total_cols+=pyramid_height(g.domain[id].extent)*MaskProjection::shard_count(plen);
                if(Size cri=carry_row_idx[id]) if(oct.rows[cri].used) {
                    const Size cw=ceil_div(oct.rows[cri].count,64);
                    total_cols+=pyramid_height(oct.rows[cri].count)*MaskProjection::shard_count(cw);
                }
            }
            MaskProjection mp{p.array<MaskColumn>(total_cols)};
            auto clock_cols=mp.append_sharded(p,ex.self->clock_size,clock_h,clock_words,
                                              ClaimSource::Words,oct.rows[0].masks,clock_words);

            auto* layer_cols=zeros<MaskProjection::Span>(p,L);
            auto* carry_cols=zeros<MaskProjection::Span>(p,L);
            if(d_off) for(Size id=0;id<L;++id) {
                const Size ch0=4*Size(g.layer_g_lo[id]),ch1=4*Size(g.layer_g_hi[id]);
                const Size vlen=d_off[ch1]-d_off[ch0];
                if(!vlen) continue;
                const Size p0=p_off[ch0],plen=p_off[ch1]-p0;
                const U64 ext=g.domain[id].extent;
                const U32 lh=pyramid_height(ext);
                const U64 sp=pairs[p0+plen-1].site-pairs[p0].site+16;
                layer_cols[id]=mp.append_sharded(p,ext,lh,std::min<Size>(plen*2,vlen),
                    ClaimSource::Pairs,byte_offset(s,pairs+p0),plen,0,0,sp);
                if(Size cri=carry_row_idx[id]) if(oct.rows[cri].used) {
                    const Size clen=oct.rows[cri].count,cw=ceil_div(clen,64);
                    carry_cols[id]=mp.append_sharded(p,clen,pyramid_height(clen),cw,
                        ClaimSource::Words,oct.rows[cri].masks,cw);
                }
            }
            mp.run(q,{s.data(),s.reserved()},
                [&ex,oct,clock_cols,layer_cols,carry_cols,carry_row_idx,digits,carry,d_off,e_off](Worker& r) {
                    assemble_closures(r,ex,oct,clock_cols,layer_cols,carry_cols,carry_row_idx,digits,carry,d_off,e_off);
                });
        });
    }

    static void assemble_closures(Worker& w,Exec& ex,OctetsMap oct,MaskProjection::Span clock_cols,
                                  MaskProjection::Span* layer_cols,MaskProjection::Span* carry_cols,Size* carry_row_idx,
                                  U8* digits,U8* carry,Size* d_off,Size* e_off) {
        auto& self=*ex.self;
        const auto& slab=w.team->pages();
        auto& out=w.output;
        const Size L=self.g.layers;
        const U8 spec=make_val_spec(8,false);

        auto slab_lit=[&](const U8* src,Size n)->Bytes {
            if(!n) return {};
            auto* dst=out.array<U8>(n);
            copy_bytes(dst,src,n);
            return {dst,n};
        };

        const Size max_spans=6+L*8;
        auto* spans=zeros<SpanSlice>(out,max_spans);
        auto* layer_end_span=zeros<Size>(out,L);
        Size ns=0;
        auto push=[&](SpanKind kind,Bytes data,Size lid,U16 sc,const U16* hsc=nullptr) {
            if(data.empty()) return;
            auto& s=spans[ns++];
            s.kind=kind;s.data=data;s.layer_id=lid;s.scope=sc;s.header_scopes=hsc;
        };
        auto push_header=[&](ScopeBindings inherited,U64 extent,Bytes meta,bool leaf,
                             bool valued,ScopeKey& key,Size lid) {
            auto* before=out.array<U16>(sizeof(Header::data));
            auto* h=out.make<Header>(inherited,extent,spec,U8(BIT_EXTENT|BIT_SPEC),meta.size(),
                                     disclosure_bits(true,valued,leaf),&key,before);
            push(SPAN_HEADER,h->bytes(),lid,0,before);
            if(!meta.empty()) {
                push(SPAN_META,meta,lid,key.before(FR_META));
                key.metadata(meta);
            }
        };

        // 1. "CCA3" magic + "HC01" root timing enclosure.
        static constexpr U8 hc01[]={'H','C','0','1'};
        const Bytes close_b=slab_lit(&kClose,1);
        push(SPAN_HEADER,slab_lit(kMagic,4),SIZE_MAX,ScopeKey{}.before(FR_MAGIC));

        ScopeKey base_key{};
        push_header({0,0xff,false},self.clock_size,slab_lit(hc01,4),false,true,base_key,SIZE_MAX);
        const Size clock_used=oct.rows[0].used;
        push(SPAN_SUPPORT,flatten_support(out,slab,clock_cols,self.clock_size,clock_used!=0),
             SIZE_MAX,base_key.before(FR_SUPPORT));
        push(SPAN_VALUES,{ex.clock_buf,clock_used},SIZE_MAX,base_key.before(FR_VALUES));

        // 2. Active spatial/temporal coefficient closures (0 .. L-1).
        if(d_off) for(Size id=0;id<L;++id) {
            const Size ch0=4*Size(self.g.layer_g_lo[id]),ch1=4*Size(self.g.layer_g_hi[id]);
            const Size v0=d_off[ch0],vlen=d_off[ch1]-v0;
            if(!vlen) continue;
            ++self.closure.active_layers;
            (id&1?self.closure.motion_values:self.closure.image_values)+=vlen;
            const U64 ext=self.g.domain[id].extent;
            ScopeKey lkey=base_key;
            auto* kbuf=out.array<U8>(10);
            const Size kn=Size(number(kbuf,id)-kbuf);
            push_header({self.clock_size,spec,self.clock_size!=0},ext,{kbuf,kn},false,true,lkey,id);
            push(SPAN_SUPPORT,flatten_support(out,slab,layer_cols[id],ext,true),
                 id,lkey.before(FR_SUPPORT));
            push(SPAN_VALUES,{digits+v0,vlen},id,lkey.before(FR_VALUES));

            if(Size cri=carry_row_idx[id]) {
                const Size c0=e_off[ch0],clen=oct.rows[cri].count,cused=oct.rows[cri].used;
                self.closure.carry_bytes+=clen;
                const ScopeKey saved=lkey;
                const bool live=cused!=0;
                push_header({ext,spec,ext!=0},clen,{},true,live,lkey,id);
                push(SPAN_SUPPORT,flatten_support(out,slab,carry_cols[id],clen,live),
                     id,lkey.before(FR_SUPPORT));
                if(live) push(SPAN_VALUES,{carry+c0,cused},id,lkey.before(FR_VALUES));
                lkey=saved;
            }
            push(SPAN_CLOSE,close_b,id,lkey.before(FR_BODY));
            layer_end_span[id]=ns;
        }

        // 3. Close root HC01 enclosure.
        push(SPAN_CLOSE,close_b,SIZE_MAX,base_key.before(FR_BODY));
        ex.pack_scratch.retire(out);

        self.closure.spans=spans;
        self.closure.span_count=ns;
        Size woff=0;
        for(Size i=0;i<ns;++i) {
            spans[i].wire_offset=woff;
            woff+=spans[i].data.size();
        }
        self.closure.wire_bytes=woff;

        auto build_stages=[&]() {
            auto* st=out.array<StageEntry>(L/2);
            Size sc=0;
            for(Size i=0;i<L;i+=2) {
                const Size end_s=layer_end_span[i+1]?layer_end_span[i+1]:layer_end_span[i];
                if(!end_s) continue;
                const auto& last=spans[end_s-1];
                st[sc++]={i/2,last.wire_offset+last.data.size(),last.words.dst+last.words.count};
            }
            self.closure.stages=st;
            self.closure.stage_count=sc;
        };

        if(!self.closure.vocab) {
            build_stages();
            const Sink sink=ex.sink;
            ex.pipe_arena.retire(out);
            if(sink.kind==Sink::ByteDestination && !sink.bytes.empty()) {
                if(sink.bytes.size()<self.closure.wire_bytes)
                    throw std::length_error("CCC byte destination");
                map_tiles(w,{ns},[spans,sink](Worker& q,Size i) {
                    if(!spans[i].data.empty())
                        tiles::transfer(q,spans[i].data,
                            sink.bytes.subspan(spans[i].wire_offset,spans[i].data.size()),{},0,[](Worker&){});
                },[](Worker&){});
            }
            return;
        }

        // 4. Single batched clodtok dictionary build + place across all spans.
        auto** items=out.array<clodtok::Interval*>(ns);
        for(Size i=0;i<ns;++i) {
            spans[i].words.input=spans[i].data;
            items[i]=&spans[i].words;
        }
        const Sink sink=ex.sink;
        Exec* ex_ptr=&ex;
        clodtok::build_batch(w,*self.closure.vocab,{items,ns},
            To<Size>::bind(w,[&self,spans,ns,items,layer_end_span,L,sink,ex_ptr](Worker& q,Size) {
                Size id_off=0;
                for(Size i=0;i<ns;++i) {
                    spans[i].words.dst=id_off;
                    id_off+=spans[i].words.count;
                }
                self.closure.id_count=id_off;

                auto* st=q.output.array<StageEntry>(L/2);
                Size sc=0;
                for(Size i=0;i<L;i+=2) {
                    const Size end_s=layer_end_span[i+1]?layer_end_span[i+1]:layer_end_span[i];
                    if(!end_s) continue;
                    const auto& last=spans[end_s-1];
                    st[sc++]={i/2,last.wire_offset+last.data.size(),last.words.dst+last.words.count};
                }
                self.closure.stages=st;
                self.closure.stage_count=sc;
                ex_ptr->pipe_arena.retire(q.output);

                if(sink.kind==Sink::IDDestination && sink.ids.empty()) return;
                std::span<U16*> dsts{};
                if(sink.kind==Sink::IDDestination) {
                    if(sink.ids.size()<id_off || (!sink.scopes.empty() && sink.scopes.size()<id_off))
                        throw std::length_error("CCC ID destination");
                    auto** dp=q.output.array<U16*>(ns);
                    for(Size i=0;i<ns;++i) dp[i]=sink.ids.data()+spans[i].words.dst;
                    dsts={dp,ns};
                }
                if(sink.kind==Sink::TrainingWindow) sink.window->open(ns);
                clodtok::place_batch(q,*self.closure.vocab,{items,ns},dsts,
                    To<Size>::bind(q,[&self,spans,ns,sink](Worker& r,Size) {
                        self.closure.placed_ids=true;
                        if(sink.kind==Sink::TrainingWindow) {
                            for(Size i=0;i<ns;++i) {
                                const auto& s=spans[i];
                                const Size depth=s.layer_id==SIZE_MAX?SIZE_MAX:s.layer_id/2;
                                s.scoped(*self.closure.vocab,[&](auto z,U16 sc) {
                                    sink.window->add(r,i,depth,s.kind,z,sc);
                                });
                            }
                        } else if(sink.kind==Sink::Replay || !sink.scopes.empty()) {
                            map_tiles(r,{ns},[&self,spans,sink](Worker& u,Size i) {
                                const auto& s=spans[i];
                                if(sink.kind==Sink::Replay)
                                    clodtok::Expansion{s.words.encoded,self.closure.vocab}.into(u,s.decoded);
                                if(!sink.scopes.empty()) {
                                    s.scoped(*self.closure.vocab,[&](auto z,U16 sc) {
                                        tiles::transfer(u,{},{},sink.scopes.subspan(z.rank,z.items.size()),
                                                        sc,[](Worker&){});
                                    });
                                }
                            },[](Worker&){});
                        }
                    }));
            }));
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
