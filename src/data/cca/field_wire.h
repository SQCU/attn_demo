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
inline U read_int(Bytes& b) {
    U v=0;
    for (U shift=0;shift<64&&!b.empty();shift+=7) {
        U8 x=b.front();
        b=b.subspan(1);
        v|=U(x&127)<<shift;
        if (x<128) return v;
    }
    throw invalid_argument("incomplete source coordinate");
}


struct StageCut { U stage,bytes; };
struct Count {
    U image=0,motion=0,layers=0,carry_bytes=0;
    std::vector<StageCut> cuts;
};

// A zero byte at a declared site spells -1. Positions with coefficient
// zero have no site. A marked final digit (255) asks for an unsigned
// excess in that layer's child. The current magnitude never changes
// placement, signedness, width or the identity of a layer.
inline Buffer serialize(const Clock& clock,const Layout& layout,Layout::Buckets&& layers,Count& count) {
    Buffer wire(kMagic,kMagic+4);
    const auto timing=clock.bytes();
    constexpr std::array<U8,4> tag{'H','C','0','1'};
    EnclosureSpec root;
    root.has_extent=true;root.extent=timing.size();root.bit_width=8;
    root.meta=tag;root.raw_bytes=timing;
    const auto env=append_enclosure(root,{},wire,true);
    Index sites;
    std::vector<I64> digits;
    Buffer role,extra;
    for (U id=0;id<layers.size();++id) {
        auto& b=layers[id];
        if (b.empty()) continue;
        (id&1?count.motion:count.image)+=b.size();
        ++count.layers;
        role.clear();
        append_varint(id,role);
        sites.clear(); digits.clear(); extra.clear();
        sites.reserve(b.size()); digits.reserve(b.size());
        for (auto [site,value]:b) {
            const U code=zigzag_nz_encode(value);
            sites.push_back(site);
            digits.push_back(std::min<U>(255,code));
            if (code>=255) append_varint(code-255,extra);
        }
        std::vector<Layout::Point>().swap(b);
        EnclosureSpec e;
        e.has_extent=true;e.extent=layout.layers[id].size;e.meta=role;e.bit_width=8;
        e.sparse_sites=sites;e.sparse_values=digits;
        const auto local=append_enclosure(e,env,wire,true);
        if (!extra.empty()) {
            count.carry_bytes+=extra.size();
            EnclosureSpec excess;
            excess.has_extent=true;excess.extent=extra.size();excess.bit_width=8;
            excess.raw_bytes=extra;
            append_enclosure(excess,local,wire);
        }
        wire.push_back(kClose);
        if (count.cuts.empty() || count.cuts.back().stage!=id/2)
            count.cuts.push_back({id/2,wire.size()});
        else count.cuts.back().bytes=wire.size();
    }
    wire.push_back(kClose);
    return wire;
}

inline Buffer tokenize(const Clock& clock,Updates& events,Count& count) {
    Layout layout(clock.shape());
    return serialize(clock,layout,layout.analyze(events),count);
}

template<class Emit>
inline void octets(const Forest& f,const Span& span,Emit emit) {
    const auto& e=f.enclosures.at(span.owner);
    if (e.val_spec!=make_val_spec(8,false) || !(e.mark&BIT_VALUES) && span.data_hi!=span.data_lo)
        throw invalid_argument("incompatible field value");
    U pos=span.wire_hi;
    if (!f.support_words(span,[&](U base,U mask) {
        for (auto v=mask;v;v&=v-1) emit(base+std::countr_zero(v),f.wire.at(pos++));
        return true;
    }) || pos-span.wire_hi!=span.data_hi-span.data_lo)
        throw invalid_argument("inconsistent field support");
}
inline Buffer byte_field(const Forest& f,const Span& s) {
    Buffer b(f.enclosures.at(s.owner).extent,0);
    octets(f,s,[&](U i,U8 byte){b.at(i)=byte;});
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
    Updates changes;
    U image=0,motion=0;
};
// Sparse readback is distinct from rendering. A finite prefix commits
// complete layers only. Nothing after the admitted cut is needed.
inline Field detokenize(const Forest& f,U through=UINT64_MAX,bool key_only=false) {
    Field field;
    std::vector<const Span*> spans(f.enclosures.size());
    for (const auto& s:f.spans) if (s.kind==SPAN_SUPPORT) spans.at(s.owner)=&s;
    if (spans.empty() || !spans[0]) throw invalid_argument("clock unavailable");
    field.clock=timing(f,*spans[0]);
    Layout plan(field.clock.shape());
    Updates coded;
    for (size_t i=1;i<spans.size();++i) {
        const auto& e=f.enclosures[i];
        if (!e.complete || !e.intact || e.parent!=0) continue;
        Bytes role=Bytes(f.wire).subspan(e.meta_lo,e.meta_hi-e.meta_lo);
        const U id=read_int(role);
        if (id/2>through || (key_only && id%2)) continue;
        if (!role.empty() || !spans[i] || e.extent!=plan.layers.at(id).size)
            throw invalid_argument("field domain mismatch");
        Buffer extra;
        if (i+1<spans.size() && f.enclosures[i+1].parent==i && spans[i+1])
            extra=byte_field(f,*spans[i+1]);
        Bytes rest=extra;
        const auto& support=*spans[i];
        (id&1?field.motion:field.image)+=support.data_hi-support.data_lo;
        octets(f,support,[&](U site,U8 digit) {
            const U v=digit==255 ? 255+read_int(rest) : digit;
            coded.push_back(plan.locate(id,site,int32_t(zigzag_nz_decode(v))));
        });
        if (!rest.empty()) throw invalid_argument("unclaimed excess");
    }
    field.changes=plan.synthesize(coded);
    return field;
}
template<class Emit> void render(const Field& field,Emit emit) {
    const auto g=field.clock.shape();
    Renderer synth(g);
    Buffer out(g.row_size());
    auto it=field.changes.begin();
    for (U t=0;t<g.n;++t) {
        while (it!=field.changes.end() && it->tick==t) synth.sample(*it++);
        synth.frame(out);
        emit(t,out);
    }
}
} // namespace cca::field
