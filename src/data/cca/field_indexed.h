// GIF89a front end. Descriptors share indexed palettes and borrow compressed
// sub-block views. An opaque run writes a local paint claim, a transparent run
// advances only the source ordinal. No index plane is allocated.
#pragma once
#include "field_geometry.h"
#include "../tile_cohort.h"

namespace cca::field::program {
constexpr U32 transparent_white=0x00ffffffu;
inline U32 le(const U8* p) {return U32(p[0])+(U32(p[1])<<8);}
struct Palette {
    const U32* base;
    U32 count;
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
    Palette table(Arena& a,U32 flags) {
        if(!(flags&128)) return {};
        auto n=2u<<(flags&7);
        auto* p=take(3*n);
        auto* table=a.array<U32>(n);
        for(U32 i=0;i<n;++i,p+=3)
            table[i]=0xff000000u|(U32(p[0])<<16)|(U32(p[1])<<8)|p[2];
        return {table,n};
    }
    void skip() {while(auto n=byte()) take(n);}
};

struct Frame;
struct Slice;
// One row is final on crossing a spatial tile or a source scanline.
// The header is followed by a start mask and exactly popcount(starts)
// colours. Frame order, including interlace, never revisits this row.
template<bool Low> inline void project_row(const Pages& slab,mesh_tile view,mesh_tile) {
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
    auto v=borrow(w.team->pages(),rows,n,sizeof(RowProjection)/8,8,TILE_I64);
    RowPool::offer(w,Low?Kernel::Promote:Kernel::PaintIndex,project_row<Low>,v,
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
    const U8* data;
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
    template<class Submit> void expand_present(Worker& w,Submit submit);
};

struct Source {
    Frame* head;
    Frame** frame;
    U32 width,height,background,loops,size;
    U64 indices;
    void parse_view(Arena& a,Bytes input) {
        Reader r{input};
        auto* file=r.take(13);
        if(std::memcmp(file,"GIF",3)) throw std::invalid_argument("expected indexed GIF stream");
        width=le(file+6);height=le(file+8);
        if(!width || !height) throw std::invalid_argument("empty canvas");
        const auto global=r.table(a,file[10]);
        background=file[11]<global.count?global.base[file[11]]:transparent_white;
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
            f->colors=d[8]&128?r.table(a,d[8]):global;
            f->interlaced=(d[8]&64)!=0;
            f->tick=size++;f->delay=delay;f->dispose=dispose;f->transparent=transparent;
            transparent=256;dispose=delay=0;
            f->code_bits=r.byte();
            if(!f->code_bits || f->code_bits>8) throw std::invalid_argument("indexed code width");
            f->data=r.bytes.data();r.skip();f->encoded=r.bytes.data()-f->data;
            indices+=U64(f->width)*f->height;
        }
        if(!size) throw std::invalid_argument("missing graphic");
        frame=a.array<Frame*>(size);
        for(auto* f=head;f;f=f->next) frame[f->tick]=f;
    }
};

// The dictionary stores the last run as a unit. Extending a phrase
// either grows that run or links exactly one new colour to its prefix.
struct Codes {
    const U8* p;
    U32 available,filled;
    U64 word;
    U32 next(U32 width) {
        while(filled<width) {
            if(!available) {
                available=*p++;
                if(!available) throw std::invalid_argument("short index plane");
            }
            if(available>=4) {
                U32 packed;
                std::memcpy(&packed,p,4);
                word|=U64(packed)<<filled;filled+=32;
                p+=4;available-=4;
            } else {
                word|=U64(*p++)<<filled;--available;filled+=8;
            }
        }
        auto value=word&((1u<<width)-1);
        word>>=width;filled-=width;
        return value;
    }
};
struct Run {
    U32 parent,jump;
    U16 size,tail,holds,starts;
    U8 first,last;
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
// One square per row of the mesh view. The monotone endpoint index
// bounds each search by 128 phrases even on a literal source. Phrases
// straddling two cuts contribute capacity to both. The emitted palette
// starts can only be fewer after clipping and coalescing equal runs.
inline void index_shape(const Pages& slab,mesh_tile view,mesh_tile,Range rows) {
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
inline void index_rows(const Pages& slab,mesh_tile view,mesh_tile,Range rows) {
    const auto& r=*tiles::row<IndexedRows>(slab,view,0);
    auto* words=reinterpret_cast<const IndexedWord*>(slab.data()+r.words);
    auto* palette=reinterpret_cast<const U32*>(slab.data()+r.palette);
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
        for(auto m=heads;m;m&=m-1) *out++=palette[index[std::countr_zero(m)]];
    }
}

template<class Submit> inline void Frame::expand_present(Worker& w,Submit submit) {
    auto scratch=w.temporary.mark();
    grammar.enter(w.output);
    auto* dict=w.temporary.array<Run>(4096);
    constexpr U32 no_phrase=4096;
    const U32 clear=1u<<code_bits,finish=clear+1;
    for(U32 i=0;i<clear;++i)
        dict[i]={0,0,1,1,U16(i==transparent),U16(i!=transparent),U8(i),U8(i)};
    const Size extent=Size(width)*height;
    // Even an all-literal stream cannot have more codes than the packed
    // extent divided by its minimum code width. This is a reservation.
    const auto capacity=std::min(extent,8*encoded/(code_bits+1));
    constexpr Size quantum=Size(1)<<IndexedShape::shift;
    auto* words=grammar.array<IndexedWord>(capacity);
    auto* starts=grammar.array<U32>(capacity+1);
    auto* hints=grammar.array<U32>(ceil_div(extent,quantum)+1);
    Codes codes{data,0,0,0};
    U32 bits=code_bits+1,used=finish+1,prev=no_phrase;
    U32 ordinal=0,decoded=0;
    Size hint=0;
    starts[0]=0;
    while(decoded<extent) {
        const auto symbol=codes.next(bits);
        if(symbol==clear) {bits=code_bits+1;used=finish+1;prev=no_phrase;continue;}
        if(symbol==finish || symbol>used || (symbol==used && prev==no_phrase))
            throw std::invalid_argument("incomplete indexed phrase");
        if(prev!=no_phrase && used<4096) {
            auto v=dict[prev];
            const U8 end=symbol==used?v.first:dict[symbol].first;
            if(v.last==end) ++v.tail;
            else {v.parent=ordinal-1;v.tail=1;v.starts+=end!=transparent;}
            v.last=end;++v.size;v.holds+=end==transparent;
            v.jump=ordinal-1;
            if(v.size>side && !(v.size&1)) {
                const auto goal=std::has_single_bit(v.size)?U32(v.size/2):U32(v.size&(v.size-1));
                while(words[v.jump].size()>goal) v.jump=words[v.jump].jump;
            }
            dict[used++]=v;
            if(used>=(1u<<bits) && bits<12) ++bits;
        }
        prev=symbol;
        const auto& v=dict[prev];
        decoded+=v.size;
        words[ordinal]={decoded,v.parent,U32(v.tail)|(U32(v.size)<<12)|(U32(v.last)<<24),v.jump};
        starts[ordinal+1]=starts[ordinal]+v.starts;
        while(hint*quantum<std::min<Size>(decoded,extent)) hints[hint++]=ordinal;
        skipped+=v.holds;
        if(decoded>extent) {
            for(auto j=decoded;j>extent;--j)
                skipped-=select_run(words,words[ordinal],j-1-decoded+v.size).index()==transparent;
        }
        ++ordinal;
    }
    hints[hint]=ordinal;
    w.temporary.restore(scratch);
    if(start==stop) {grammar.retire(w.output);return;}
    const U32 lo=x/side,hi=U32(ceil_div(right,side)),columns=hi-lo;
    const Size squares=Size(columns)*(stop-start),bound=Size(columns)*(bottom-y);
    auto& slab=w.team->pages();
    const auto tape=byte_offset(slab,words);
    const U64 palette=colors.base?byte_offset(slab,colors.base):0;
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
    if(!starts[ordinal]) {
        if(dispose==2) for(U32 j=start;j<stop;++j)
            for(U32 i=lo;i<hi;++i) activate(w,i,j);
        publish(w);
        return;
    }
    auto* hits=grammar.array<IndexedHit>(bound);
    auto* counts=grammar.array<U32>(squares);
    auto* shape=grammar.make<IndexedShape>(tape,byte_offset(slab,hints),byte_offset(slab,starts),
        byte_offset(slab,hits),byte_offset(slab,counts),width,height,x,y,right,bottom,columns,U32(interlaced));
    auto plan=borrow(slab,shape,1,sizeof(*shape)/8,8,TILE_I64);
    plan.stride_r=0;plan.rows=Slot32(squares);
    RowPool::offer(w,Kernel::IndexShape,index_shape,plan,bound,36*bound+4*squares,44*bound,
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
        auto v=borrow(pages,batch,1,sizeof(*batch)/8,8,TILE_I64);
        v.rows=Slot32(addresses);v.stride_r=0;
        RowPool::offer(q,Kernel::IndexRuns,index_rows,v,work,
            addresses*(sizeof(IndexedHit)+8)+occupied*sizeof(IndexedGroup)+work*sizeof(U32),work*12,
            [=](Worker& r){project_rows<false>(r,rows,occupied,addresses,publish);});
      });
}
} // namespace cca::field::program
