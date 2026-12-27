// GIF89a front end. Descriptors borrow palette and compressed sub-block
// views. An opaque run writes a local paint claim, a transparent run
// advances only the source ordinal. No index plane is allocated.
#pragma once
#include "field_resident.h"

namespace cca::field::program {
constexpr U32 transparent_white=0x00ffffffu;
inline U32 le(const U8* p) {return U32(p[0])+(U32(p[1])<<8);}
struct Palette {
    const U8* base;
    U32 count;
    U32 operator[](U32 i) const {
        if(i>=count) throw std::invalid_argument("absent indexed colour");
        auto* p=base+3*i;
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
struct Paint {
    Paint* next;
    Paint* later;
    const Frame* source;
    U32 column;
    // (palette index, local row, width minus one, local column).
    struct Stripe {
        Stripe* next;
        U32 used;
        U32 data[60];
    };
    Stripe* first;
    Stripe* last;
    void add(Arena& a,U32 x,U32 y,U32 n,U32 value) {
        const U32 command=x+((n-1)<<5)+(y<<10)+(value<<15);
        if(last) {
            auto& prev=last->data[last->used-1];
            if((prev>>10)==(command>>10) && (prev&31)+((prev>>5)&31)+1==x) {
                prev+=n<<5;
                return;
            }
        }
        if(!last || last->used==std::size(last->data)) {
            auto* p=a.array<Stripe>(1);
            p->next=nullptr;p->used=0;
            if(!last) first=p;else last->next=p;
            last=p;
        }
        last->data[last->used++]=command;
    }
};

struct Slice {
    Slice* previous;
    Paint* head;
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
            cell->source=this;cell->column=col;
            cell->next=s.head;s.head=cell;
        }
        return cell;
    }
    U32 outside(U32 background) const {return transparent<256?transparent_white:background;}
    void draw(Resident& target,const Paint& p,Patch& undo) const {
        if(dispose==3) undo.reset();
        for(auto* page=p.first;page;page=page->next) {
            if(page->next) prefetch(page->next);
            for(U32 i=0;i<page->used;++i) {
                auto v=page->data[i];
                U32 col=v&31,n=1+((v>>5)&31),row=(v>>10)&31;
                if(dispose==3) target.remember(undo,col,row,n);
                target.change.set(col,row,n,colors[v>>15]);
                target.result.tally.painted+=n;
            }
        }
    }
    void dispose_at(Resident& target,const Patch& undo,U32 background) const {
        if(dispose==3) target.restore(undo);
        if(dispose==2) {
            U32 l=std::max(x,target.left)-target.left;
            U32 r=std::min(right,target.left+side)-target.left;
            const U32 color=outside(background);
            for(U32 j=std::max(target.top,y);j<std::min(bottom,target.top+side);++j) {
                target.change.set(l,j-target.top,r-l,color);
                target.result.tally.restored+=r-l;
            }
        }
    }
    void expand_present(Worker& w);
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
        const auto global=r.table(file[10]);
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
            }
            f->colors=d[8]&128?r.table(d[8]):global;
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
    Size disclose(Worker& w,Publication& pub) const {
        auto* b=w.output.array<U8>(32+3*Size(size));
        auto* p=b;
        for(U32 v:{width,height,size,loops,1u,100u}) p=number(p,v);
        for(auto* f=head;f;f=f->next) p=number(p,f->delay);
        static constexpr U8 tag[]={'H','C','0','1'};
        pub.root.put(w,SPAN_HEADER,{kMagic,4});
        pub.root.raw(w,{b,Size(p-b)},0,tag);
        pub.end.close(w);
        return Size(p-b);
    }
};

// The dictionary stores the last run as a unit. Extending a phrase
// either grows that run or links exactly one new colour to its prefix.
struct Codes {
    const U8* p;
    U32 available,word,filled;
    U32 next(U32 width) {
        while(filled<width) {
            if(!available) {
                available=*p++;
                if(!available) throw std::invalid_argument("short index plane");
            }
            word|=U32(*p++)<<filled;--available;filled+=8;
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
inline void Frame::expand_present(Worker& w) {
    auto scratch=w.temporary.mark();
    auto* dict=w.temporary.array<Run>(4096);
    auto* stack=w.temporary.array<U16>(4096);
    constexpr U16 nil=4096;
    const U32 clear=1u<<code_bits,finish=clear+1;
    for(U32 i=0;i<clear;++i) dict[i]={nil,1,U8(i),U8(i)};
    Codes codes{data,0,0,0};
    U32 bits=code_bits+1,used=finish+1,prev=nil;
    U32 row=0,col=0,pass=0,remaining=height;
    constexpr U32 first_row[]={0,4,2,1},stride[]={8,8,4,2};
    if(dispose==2) for(U32 j=start;j<stop;++j)
        for(U32 i=x/side;i<ceil_div(right,side);++i) activate(w,i,j);
    while(remaining) {
        auto symbol=codes.next(bits);
        if(symbol==clear) {
            bits=code_bits+1;used=finish+1;prev=nil;
            continue;
        }
        if(symbol==finish || symbol>used || (symbol==used && prev==nil))
            throw std::invalid_argument("incomplete indexed phrase");
        if(prev!=nil && used<4096) {
            const Run a=dict[prev];
            U8 end=symbol==used?a.first:dict[symbol].first;
            dict[used++]=a.last==end ? Run{a.parent,U16(a.count+1),a.first,end}
                                     : Run{U16(prev),1,a.first,end};
            if(used>=(1u<<bits) && bits<12) ++bits;
        }
        prev=symbol;
        U32 n=0;
        for(auto j=symbol;j!=nil;j=dict[j].parent) stack[n++]=U16(j);
        while(n && remaining) {
            const auto q=dict[stack[--n]];
            U32 left=q.count;
            while(left && remaining) {
                const U32 span=std::min(width-col,left);
                if(q.last==transparent) skipped+=span;
                else if(y+row<bottom && x+col<right) {
                    ++runs;
                    U32 a=x+col,j=y+row,end=std::min(a+span,right);
                    while(a<end) {
                        auto count=std::min(end-a,side-a%side);
                        activate(w,a/side,j/side)->add(slices[j/side-start].pages,a%side,j%side,count,q.last);
                        a+=count;
                    }
                }
                left-=span;col+=span;
                if(col==width) {
                    col=0;--remaining;
                    if(!interlaced) ++row;
                    else {
                        row+=stride[pass];
                        while(remaining && row>=height && pass<3) row=first_row[++pass];
                    }
                }
            }
        }
    }
    w.temporary.restore(scratch);
}

inline void scan_paint(Resident& target,Paint* p,U32 background) {
    const Frame* pending=nullptr;
    Patch undo;
    while(p) {
        const Frame& frame=*p->source;
        if(pending) {
            pending->dispose_at(target,undo,background);
            if(pending->tick+1<frame.tick) target.arrive(pending->tick+1);
        }
        frame.draw(target,*p,undo);
        target.arrive(frame.tick);
        pending=frame.dispose==2 || frame.dispose==3?&frame:nullptr;
        p=p->later;
    }
    if(pending && pending->tick+1<target.g.n) {
        pending->dispose_at(target,undo,background);
        target.arrive(pending->tick+1);
    }
}
} // namespace cca::field::program
