// The shared source profile for appearance and motion. The caller supplies
// an event clock and sparse changes, independently of their transport.
#pragma once
#include "field_read.h"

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

inline Buffer byte_field(const Forest& f,const Span& s) {
    Buffer b(f.enclosures.at(s.owner).extent,0);
    if(!f.read_byte_sections({&s,1},b)) throw invalid_argument("inconsistent field support");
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
    auto& team=tiles::Team::local();
    tiles::Team::Scratch scope(team);
    auto& w=team.resume();
    auto** spans=program::zeros<const Span*>(w.output,f.enclosures.size());
    for(const auto& s:f.spans) if(s.kind==SPAN_SUPPORT) spans[s.owner]=&s;
    auto& geom=field.layout.geometry;
    Planes coded(field.layout.g);
    auto** layers=w.output.array<program::ReadLayer*>(f.enclosures.size());
    auto* extra=w.output.array<Span>(f.enclosures.size());
    size_t n=0,count=0,bytes=0;
    for(size_t i=1;i<f.enclosures.size();++i) {
        const auto& e=f.enclosures[i];
        if(!e.complete || !e.intact || e.parent!=0) continue;
        Bytes role=Bytes(f.wire).subspan(e.meta_lo,e.meta_hi-e.meta_lo);
        const U id=read_int(role);
        if(id/2>through || (key_only && id%2)) continue;
        if(!role.empty() || !spans[i] || id>=geom.layers || e.extent!=geom.domain[id].extent)
            throw invalid_argument("field domain mismatch");
        const auto& s=*spans[i];
        const auto events=s.data_hi-s.data_lo;
        if(e.val_spec!=make_val_spec(8,false) || (events && !(e.mark&BIT_VALUES)) ||
           events>f.wire.size()-s.wire_hi)
            throw invalid_argument("incompatible field value");
        const bool aux=i+1<f.enclosures.size() && f.enclosures[i+1].parent==i && spans[i+1];
        size_t extent=aux?f.enclosures[i+1].extent:0;
        if(!events) {
            if(extent) throw invalid_argument("unclaimed excess");
            continue;
        }
        auto* graph=layers[n++]=w.output.make<program::ReadLayer>();
        graph->geom=&geom;graph->support=&s;graph->id=U32(id);
        graph->height=pyramid_height(e.extent);graph->wire=f.wire;
        graph->target.bind(coded.storage.pages());
        if(extent) {extra[count++]=*spans[i+1];bytes+=extent;}
        (id&1?field.motion:field.image)+=events;
    }
    auto* data=w.output.array<U8>(bytes);
    if(count && !f.read_byte_sections({extra,count},{data,bytes}))
        throw invalid_argument("inconsistent carry support");
    size_t at=0;
    for(size_t i=0;i<n;++i) {
        auto* g=layers[i];
        if(at<count && extra[at].owner==g->support->owner+1) {
            auto length=f.enclosures[extra[at++].owner].extent;
            g->carry={data,length};data+=length;
        }
        w.submit(w.near(i),[g](tiles::Worker& lane){g->begin(lane);});
    }
    team.finish();
    for(size_t i=0;i<n;++i) layers[i]->append(coded);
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
