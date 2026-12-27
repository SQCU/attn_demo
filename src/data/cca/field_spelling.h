// Dictionary input consists of immutable views of ranked pages. The
// only copied intervals are bounded register/L1 windows over a seam.
#pragma once
#include "field_project.h"

namespace cca::field::program {
struct Ranked {
    U64 base;
    const RankWord* word;
};
struct Block {
    enum Kind:U8 {Literal,Digit,Carry};
    Block* next;
    Size length;
    Bytes literal;
    std::span<const Ranked> words;
    U32 channel;
    Kind kind;
    Readers* users=nullptr;

    template<class Sink> void visit(Sink send) const {
        if(kind==Literal) {send(literal);return;}
        for(auto item:words) {
            const auto& p=*item.word;
            if(kind==Digit) {
                if(p.mask[channel]) send(p.digits(channel));
            } else if(p.more[channel]) {
                auto data=p.excess(channel);
                Size from=0;
                for(Size i=0;i<data.size();++i) if(!data[i]) {
                    if(i!=from) send(data.subspan(from,i-from));
                    from=i+1;
                }
                if(from!=data.size()) send(data.subspan(from));
            }
        }
    }
    void copy(U8* dst,Size skip,Size n) const {
        if(kind==Literal) {copy_bytes(dst,literal.data()+skip,n);return;}
        visit([&](Bytes b) {
            if(!n) return;
            if(skip>=b.size()) {skip-=b.size();return;}
            Size k=std::min(b.size()-skip,n);
            copy_bytes(dst,b.data()+skip,k);
            n-=k;dst+=k;skip=0;
        });
    }
};

struct Cursor {
    const Block* block;
    Size offset;
    void advance(Size n) {
        while(n>block->length-offset) {
            n-=block->length-offset;
            block=block->next;offset=0;
        }
        offset+=n;
    }
    Bytes read(Arena& a,Size n) const {
        auto* p=block;
        Size from=offset;
        if(p->kind==Block::Literal && n<=p->length-from) return p->literal.subspan(from,n);
        auto* bytes=a.array<U8>(n);
        for(Size i=0;i<n;) {
            auto m=std::min(p->length-from,n-i);
            if(m) p->copy(bytes+i,from,m);
            i+=m;
            if(i<n) {p=p->next;from=0;}
        }
        return {bytes,n};
    }
};
struct Edge {
    Cursor from;
    Size length;
    void append(Edge e) {
        if(!length) from=e.from;
        length+=e.length;
    }
};
struct IntervalInput:Vocab::Piece::Source {
    Size stride;
    Cursor* origin;
    static Bytes view(const Source* base,Arena& a,Size left,Size right) {
        const auto* self=static_cast<const IntervalInput*>(base);
        auto i=left/self->stride;
        auto p=self->origin[i];
        p.advance(left%self->stride);
        return p.read(a,right-left);
    }
    void set(Arena& a,Edge raw,Size grain) {
        size=raw.length;window=view;stride=grain;
        const auto n=ceil_div(size,stride);
        origin=a.array<Cursor>(n);
        auto p=raw.from;
        for(Size i=0;i<n;++i) {
            if(i) p.advance(stride);
            origin[i]=p;
        }
    }
};
struct Completion {
    Size left;
    void* data;
    void (*finish)(void*,Worker&);
    void arrive(Worker& w) {
        w.arrived(left,[this](Worker& r){finish(data,r);});
    }
};
struct Leg {
    Vocab::Piece piece;
    Leg* next;
    Completion* listener;
    Size pending=2;
    void event(Worker& w) {
        w.arrived(pending,[this](Worker& q){listener->arrive(q);});
    }
    // A single tile is consumed synchronously. Longer entries retain a
    // sparse cursor index until their last cost or exit reader retires.
    void launch(Worker& w,const Vocab& book,Edge raw,Bytes local={}) {
        auto m=w.temporary.mark();
        if(raw.length<=book.grain) {
            piece.input=local.empty()?raw.from.read(w.temporary,raw.length):local;
            book.schedule(w,piece,[](Worker&){});
            piece.input={};
            pending=1;
        } else {
            auto* pages=w.output.make<Arena>();
            pages->enter(w.output);
            auto* view=pages->make<IntervalInput>();
            view->set(*pages,raw,book.grain);
            piece.source=view;
            book.schedule(w,piece,[this,pages](Worker& r) {
                piece.source=nullptr;
                pages->retire(r.output);
                event(r);
            });
        }
        w.temporary.restore(m);
    }
};
struct Strand {
    Block* begin;
    Block* end;
    Size size;
    Leg *first,*last;
    Edge head,tail;

    void attach(Leg* a,Leg* b) {
        if(!a) return;
        if(!first) first=a;else last->next=a;
        last=b;
    }
    static Strand make(Block* b) {
        Strand s{};
        s.begin=s.end=b;s.size=b->length;
        s.head={{b,0},s.size};
        return s;
    }
    void anchor(Worker& w,const Vocab* book) {
        if(!book || first || size>book->grain || size<2*book->max_len) return;
        const auto m=w.temporary.mark();
        auto bytes=head.from.read(w.temporary,size);
        const auto core=book->interior(bytes,w.group);
        if(core.lo!=core.hi) {
            auto* leg=w.output.make<Leg>();
            Cursor start=head.from;start.advance(core.lo);
            leg->launch(w,*book,{start,core.hi-core.lo},bytes.subspan(core.lo,core.hi-core.lo));
            first=last=leg;
            tail={head.from,size-core.hi};tail.from.advance(core.hi);
            head.length=core.lo;
        }
        w.temporary.restore(m);
    }
    void append(Worker& w,const Vocab* dict,Strand right) {
        if(!right.size) return;
        if(!size) {*this=right;return;}
        end->next=right.begin;end=right.end;size+=right.size;
        if(!dict) return;
        if(!first) {
            head.append(right.head);
            if(right.first) {
                attach(right.first,right.last);
                tail=right.tail;
            } else if(size>=hardware().line*4 && std::bit_width(size)!=
                        std::max(std::bit_width(size-right.size),std::bit_width(right.size)))
                anchor(w,dict);
            return;
        }
        if(!right.first) {tail.append(right.head);return;}
        tail.append(right.head);
        if(tail.length) {
            auto* seam=w.output.make<Leg>();
            seam->launch(w,*dict,tail);
            attach(seam,seam);
        }
        attach(right.first,right.last);tail=right.tail;
    }
    void close(Worker& w,const Vocab* dict) {
        if(!dict) return;
        if(head.length) {
            auto* p=w.output.make<Leg>();
            p->launch(w,*dict,head);
            p->next=first;first=p;
            if(!last) last=p;
        }
        if(tail.length) {
            auto* p=w.output.make<Leg>();
            p->launch(w,*dict,tail);attach(p,p);
        }
        head={};tail={};
    }
    static Strand literal(Worker& w,const Vocab* book,Bytes b) {
        if(b.empty()) return {};
        auto* p=w.output.make<Block>();
        p->kind=Block::Literal;p->length=b.size();p->literal=b;
        auto s=make(p);s.anchor(w,book);
        return s;
    }
};

struct Role {
    SpanKind kind;
    Strand source;
    Size wire_offset,dst,count,length;
    U16 scope;
    const U16* header_scopes;
    void consumed(Worker& w) {
        for(auto* p=source.begin;p;p=p->next) if(p->users) p->users->drop(w);
        source.begin=source.end=nullptr;
    }
    template<class Sink> void bytes(Sink sink) const {
        Size i=wire_offset;
        for(auto* p=source.begin;p;p=p->next) p->visit([&](Bytes b) {
            tiles::emit(i,b,sink);i+=b.size();
        });
    }
    template<class Sink> void ids(Sink sink) const {
        for(auto* p=source.first;p;p=p->next) p->piece.emit(sink);
    }
    // A header can change state in the middle of a word. The input
    // state at the first byte is the one available before that ID.
    template<class Sink> void scoped(const Vocab& v,Sink sink) const {
        U64 off=0;
        ids([&](auto z) {
            Size at=0;
            scope_slice(kind,off,z.items,v,[&](U64 i){return header_scopes?header_scopes[i]:scope;},
                false,0,[&](Size n,U16 key){
                    sink(View<U16>{z.rank+at,z.items.subspan(at,n)},key);
                    at+=n;
                });
        });
    }
};
} // namespace cca::field::program
