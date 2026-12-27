// GIF89a front end. Descriptors share indexed palettes and borrow compressed
// sub-block views. An opaque run writes a local paint claim, a transparent run
// advances only the source ordinal. No index plane is allocated.
#pragma once
#include "field_geometry.h"

namespace cca::field::program {
constexpr U32 transparent_white=0x00ffffffu;
inline U32 le(const U8* p) {return U32(p[0])+(U32(p[1])<<8);}
struct Palette {
    const U32* base;
    U32 count;
    U32 operator[](U32 i) const {
        if(i>=count) throw std::invalid_argument("absent indexed colour");
        return base[i];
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
struct Paint {
    Paint* neighbour;
    Slice* owner;
    U32 octets;
    const Frame* source;
    U32 occupied;
    struct Row {
        Row* next;
        U32 y,draw;
        const U32* words() const {return reinterpret_cast<const U32*>(this+1);}
    };
    Row* first;

    struct Builder {
        U32 column=~U32(0),line=~U32(0),width=0,count=0,last=256;
        U32 words[1+side];
        void add(U32 x,U32 n,U32 index,Palette palette) {
            U32 end=(1u<<((x+n)&31))*U32(x+n!=side);
            const auto bit=U32(1)<<x;
            const auto before=width;
            width|=end-bit;
            // Adjacent equal indices are a single run, including across
            // dictionary phrases. A transparent gap opens a new run.
            if(index==last && ((before<<1)&bit)) return;
            words[0]=(count?words[0]:0)|bit;
            words[++count]=palette[index];
            last=index;
        }
        void publish(Paint& p,Arena& a) const {
            auto* mem=a.get(sizeof(Row)+sizeof(U32)*(count+1),alignof(Row));
            p.first=::new(mem) Row{p.first,line%side,width};
            auto* out=::new(p.first+1) U32[count+1];
            std::copy_n(words,count+1,out);
            p.occupied|=U32(1)<<(line%side);
            p.octets+=std::popcount(width);
        }
    };
};

struct Slice {
    Size readers;
    U32 remaining;
    Arena pages;
    // Lookup is private to a single descriptor and expires with its
    // expansion. Only the linked occupied claims cross that boundary.
    Paint** lookup;
};
struct Frame {
    Frame* next;
    Palette colors;
    const U8* data;
    Slice* slices;
    U32 tick,x,y,width,height,right,bottom,start,stop;
    U32 code_bits,dispose,delay,transparent;
    bool interlaced;
    U64 skipped,runs;

    Paint* activate(Worker& w,U32 col,U32 row) {
        auto& s=slices[row-start];
        if(!s.lookup) s.lookup=zeros<Paint*>(w.temporary,ceil_div(right,side)-x/side);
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
        background=file[11]<global.count?global[file[11]]:transparent_white;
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
                for(U32 j=f->start;j<f->stop;++j)
                    f->slices[j-f->start].remaining=
                        std::min(f->bottom,(j+1)*side)-std::max(f->y,j*side);
            }
            f->colors=d[8]&128?r.table(a,d[8]):global;
            f->interlaced=(d[8]&64)!=0;
            f->tick=size++;f->delay=delay;f->dispose=dispose;f->transparent=transparent;
            transparent=256;dispose=delay=0;
            f->code_bits=r.byte();
            if(!f->code_bits || f->code_bits>8) throw std::invalid_argument("indexed code width");
            f->data=r.bytes.data();r.skip();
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
    U16 parent,count;
    U8 first,last;
};
template<class Submit> inline void Frame::expand_present(Worker& w,Submit submit) {
    auto scratch=w.temporary.mark();
    auto* dict=w.temporary.array<Run>(4096);
    auto* stack=w.temporary.array<U32>(4096);
    constexpr U16 no_phrase=4096;
    const U32 clear=1u<<code_bits,finish=clear+1;
    for(U32 i=0;i<clear;++i) dict[i]={no_phrase,1,U8(i),U8(i)};
    Codes codes{data,0,0,0};
    U32 bits=code_bits+1,used=finish+1,prev=no_phrase;
    U32 row=0,col=0,pass=0,remaining=height;
    constexpr U32 first_row[]={0,4,2,1},stride[]={8,8,4,2};
    if(dispose==2) for(U32 j=start;j<stop;++j)
        for(U32 i=x/side;i<ceil_div(right,side);++i) activate(w,i,j);
    Paint::Builder builder;
    auto flush=[&] {
        if(!builder.count) return;
        auto j=builder.line/side;
        auto* p=activate(w,builder.column,j);
        builder.publish(*p,slices[j-start].pages);
        builder.width=builder.count=0;
    };
    // The slice's last intersecting scanline closes its only producer.
    // Interlace changes the visit order but every row occurs once.
    auto close_row=[&](U32 line) {
        const auto j=line/side;
        if(j<start || j>=stop || line>=bottom) return;
        auto& band=slices[j-start];
        if(--band.remaining) return;
        if(builder.count && builder.line/side==j) flush();
        const auto first=x/side;
        const auto end=ceil_div(right,side);
        for(U32 i=first;i<end;++i)
            submit(w,i,j,band.lookup?band.lookup[i-first]:nullptr);
    };
    while(remaining) {
        auto symbol=codes.next(bits);
        if(symbol==clear) {
            bits=code_bits+1;used=finish+1;prev=no_phrase;
            continue;
        }
        if(symbol==finish || symbol>used || (symbol==used && prev==no_phrase))
            throw std::invalid_argument("incomplete indexed phrase");
        if(prev!=no_phrase && used<4096) {
            const Run a=dict[prev];
            U8 end=symbol==used?a.first:dict[symbol].first;
            dict[used++]=a.last==end ? Run{a.parent,U16(a.count+1),a.first,end}
                                     : Run{U16(prev),1,a.first,end};
            if(used>=(1u<<bits) && bits<12) ++bits;
        }
        prev=symbol;
        U32 n=0,q;
        for(auto j=symbol;;) {
            auto edge=dict[j];
            q=U32(edge.count)|(U32(edge.last)<<16);
            if(edge.parent==no_phrase) break;
            stack[n++]=q;
            j=edge.parent;
        }
        for(;;) {
            const U32 colour=q>>16;
            U32 left=U16(q);
            while(left && remaining) {
                const U32 span=std::min(width-col,left);
                if(colour==transparent) skipped+=span;
                else if(y+row<bottom && x+col<right) {
                    ++runs;
                    U32 a=x+col,j=y+row,end=std::min(a+span,right);
                    while(a<end) {
                        auto count=std::min(end-a,side-a%side);
                        if(builder.line!=j || builder.column!=a/side) {
                            flush();
                            builder.line=j;builder.column=a/side;
                        }
                        builder.add(a%side,count,colour,colors);
                        a+=count;
                    }
                }
                left-=span;col+=span;
                if(col==width) {
                    close_row(y+row);
                    col=0;--remaining;
                    if(!interlaced) ++row;
                    else {
                        row+=stride[pass];
                        while(remaining && row>=height && pass<3) row=first_row[++pass];
                    }
                }
            }
            if(!n || !remaining) break;
            q=stack[--n];
        }
    }
    w.temporary.restore(scratch);
}
} // namespace cca::field::program
