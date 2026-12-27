// Dictionary input consists of immutable views of ranked pages. The
// only copied intervals are bounded register/L1 windows over a seam.
#pragma once
#include "field_project.h"

namespace cca::field::program {
struct Edge {
    ByteRun::Cursor from;
    Size length;
    void append(Edge e) {
        if(!length) from=e.from;
        length+=e.length;
    }
};
struct IntervalInput:Vocab::Piece::Source {
    Size stride;
    ByteRun::Cursor* origin;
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
        origin=a.array<ByteRun::Cursor>(n);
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
struct Strand:ByteRun {
    Leg *first,*last;
    Edge head,tail;

    void attach(Leg* a,Leg* b) {
        if(!a) return;
        if(!first) first=a;else last->next=a;
        last=b;
    }
    void anchor(Worker& w,const Vocab* book) {
        if(!book || first || size>book->grain || size<2*book->max_len) return;
        const auto m=w.temporary.mark();
        auto bytes=head.from.read(w.temporary,size);
        const auto core=book->interior(bytes,w.group);
        if(core.lo!=core.hi) {
            auto* leg=w.output.make<Leg>();
            ByteRun::Cursor start=head.from;start.advance(core.lo);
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
        join(right);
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
    static Strand literal(Worker& w,const Vocab* book,Bytes b,Readers* owner=nullptr) {
        if(b.empty()) return {};
        Strand s{ByteRun::published(w.output,b,owner)};
        s.head={{s.front,0},s.size};
        s.anchor(w,book);
        return s;
    }
};

struct Role {
    SpanKind kind;
    Strand source;
    Size wire_offset,dst,count,length;
    U16 scope;
    const U16* header_scopes;
    template<class Sink> void bytes(Sink sink) const {source.visit(wire_offset,sink);}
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
