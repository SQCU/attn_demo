// Projection pages are already compact. Ordered products below own
// just views, counts and at most two open edge words per height.
#pragma once
#include "field_spelling.h"

namespace cca::field::program {
struct Spelled:MaskSink {
    using Part=Strand;
    Worker& worker;
    const Vocab* book;
    Spelled(Worker& w,const Vocab* dict):MaskSink{w.output},worker(w),book(dict) {}
    void append(Part& l,Part r) const {l.append(worker,book,r);}
    Part literal(Bytes bytes) const {return Strand::literal(worker,book,bytes);}
    Part word(U64 bits,Size width=8) const {return literal(little(bits,width));}
};
using Support=RankedMasks<Strand>;

struct CarryPage {
    CarryPage* next;
    std::span<const Ranked> words;
    Size length;
    U32 channel;
    Readers* users;
};
struct Carry {
    CarryPage *first,*last;
    Size size,pages;
    Strand data;
    void merge(Worker& w,const Vocab* book,Carry b) {
        if(!b.first) return;
        if(!first) first=b.first;else last->next=b.first;
        last=b.last;size+=b.size;pages+=b.pages;
        data.append(w,book,b.data);
    }
};
struct Fragment {
    Support support;
    Strand digits;
    Carry extra;
    void merge(Worker& w,const Vocab* book,Fragment r) {
        if(!r.digits.size) return;
        if(!digits.size) {*this=r;return;}
        support.merge(Spelled(w,book),r.support);
        digits.append(w,book,r.digits);
        extra.merge(w,book,r.extra);
    }
    static Fragment write(Worker& w,const Vocab* book,U64 extent,U64 origin,U32 channel,
                          std::span<const Ranked> words,Readers& users) {
        // Ranks here identify sites in the spatial shell. The absolute
        // origin includes the channel and the released temporal pivot.
        const auto mark=w.temporary.mark();
        Placement mask(w.temporary,extent,2*words.size());
        Size count=0,extra=0,used=0;
        for(auto r:words) {
            const auto& p=*r.word;
            auto bits=p.mask[channel];
            if(!bits) continue;
            count+=std::popcount(bits);
            mask.add(origin+r.base,bits);
            if(auto n=p.more[channel]) {
                extra+=n;
                for(auto b:p.excess(channel)) used+=b!=0;
            }
        }
        auto strand=[&](Size n,Block::Kind kind) {
            if(!n) return Strand{};
            users.retain();
            auto* b=w.output.make<Block>(nullptr,n,Bytes{},words,channel,kind,&users);
            auto s=Strand::make(b);
            s.anchor(w,book);
            return s;
        };
        Fragment out{};
        if(count) {
            out.support=mask.release(Spelled(w,book));
            out.digits=strand(count,Block::Digit);
            if(extra) {
                users.retain();
                auto* p=w.output.make<CarryPage>(nullptr,words,extra,channel,&users);
                out.extra={p,p,extra,1,strand(used,Block::Carry)};
            }
        }
        w.temporary.restore(mark);
        return out;
    }
};
} // namespace cca::field::program
