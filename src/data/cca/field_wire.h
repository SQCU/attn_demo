// The shared source profile for appearance and motion. The caller supplies
// an event clock and sparse changes, independently of their transport.
#pragma once
#include "field_chirplet.h"

namespace cca::field {
using Buffer=std::vector<U8>;
using Bytes=std::span<const U8>;
struct Clock {
    U width=0,height=0;
    std::vector<U> delay;
    I64 loops=-1;
    U unit_num=1,unit_den=100;
    bool operator==(const Clock&) const=default;
    Shape shape() const {return Shape(height,width,delay.size());}
    Buffer bytes() const {
        Buffer x;
        for (auto v:{width,height,U(delay.size()),U(loops+1),unit_num,unit_den}) append_varint(v,x);
        for (U t:delay) append_varint(t,x);
        return x;
    }
};
struct StageCut { U stage,bytes; };
struct Count {
    U image=0,motion=0,layers=0,carry_bytes=0;
    std::pair<U,U> tracks{};
    std::vector<StageCut> cuts;
};

template<class Emit>
inline void octets(const Forest& f,const Span& span,Emit emit) {
    const auto& e=f.enclosures.at(span.owner);
    if (e.val_spec!=make_val_spec(8,false) || !(e.mark&BIT_VALUES) && span.data_hi!=span.data_lo)
        throw invalid_argument("incompatible field value");
    U pos=span.wire_hi;
    if (!f.support_words(span,[&](U base,U mask) {
        const auto count=U(std::popcount(mask));
        if(count>f.wire.size()-pos) return false;
        if(mask) emit(base,mask,Bytes(f.wire).subspan(pos,count));
        pos+=count;
        return true;
    }) || pos-span.wire_hi!=span.data_hi-span.data_lo)
        throw invalid_argument("inconsistent field support");
}
inline Buffer byte_field(const Forest& f,const Span& s) {
    Buffer b(f.enclosures.at(s.owner).extent,0);
    octets(f,s,[&](U i,U mask,Bytes digits){
        tiles::scatter_octets(std::span(b).subspan(i,std::min<U>(64,b.size()-i)),digits,mask);
    });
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
    std::vector<const Span*> spans(f.enclosures.size());
    for(const auto& s:f.spans) if(s.kind==SPAN_SUPPORT) spans.at(s.owner)=&s;
    auto& geom=field.layout.geometry;
    Planes coded(field.layout.g);
    for (size_t i=1;i<spans.size();++i) {
        const auto& e=f.enclosures[i];
        if (!e.complete || !e.intact || e.parent!=0) continue;
        Bytes role=Bytes(f.wire).subspan(e.meta_lo,e.meta_hi-e.meta_lo);
        const U id=read_int(role);
        if (id/2>through || (key_only && id%2)) continue;
        if (!role.empty() || !spans[i] || id>=geom.layers || e.extent!=geom.domain[id].extent)
            throw invalid_argument("field domain mismatch");
        Buffer extra;
        if (i+1<spans.size() && f.enclosures[i+1].parent==i && spans[i+1])
            extra=byte_field(f,*spans[i+1]);
        Bytes rest=extra;
        const auto& support=*spans[i];
        (id&1?field.motion:field.image)+=support.data_hi-support.data_lo;
        auto* run=geom.domain[id].head;
        octets(f,support,[&](U base,U mask,Bytes digits) {
            while(mask) {
                const auto lo=std::countr_zero(mask);
                const U site=base+lo;
                while(run && run->limit<=site) run=run->next;
                if(!run) throw invalid_argument("support outside field");
                const U delta=site-run->base,width=geom.axis[run->d].width;
                const U lane=delta/width,rank=delta%width;
                const auto t=geom.tick(*run,U32(lane/4),U32(id));
                const U active=(mask>>lo)&tiles::Register::below(unsigned(std::min<U>(64,width-rank)));
                const auto n=std::popcount(active);
                coded.put(4*run->d+lane%4,t,rank,active,digits.first(n),rest);
                digits=digits.subspan(n);
                mask&=~(active<<lo);
            }
        });
        if (!rest.empty()) throw invalid_argument("unclaimed excess");
    }
    coded.finish();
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
} // namespace cca::field
