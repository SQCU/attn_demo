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

// A scan of immutable track extents assigns disjoint mask, digit and
// excess slices before workers start. A track occupies at most two
// physical words per logical mask, also bounded by its address range.
class LayerMap {
    using Support=SupportRun<WordSlice>;
    struct Position {U track=0,value=0,carry=0,bound=0;};
    struct Item {Position pos;U base;const Track* row;};
    tile::Buffer<Position> offsets;
    tile::Buffer<Item> items;
    tile::Buffer<Support> masks;
    tile::Buffer<U> scratch;
    tile::Buffer<U8> digits,excess;
    static U blocks(U lo,U hi,U n,U i) {
        const auto shift=6*(i+1);
        return std::min(2*n,1+(hi>>shift)-(lo>>shift));
    }
    static U first(const Item& p) {return p.base+p.row->head->base;}
    static U last(const Item& p) {
        const auto* w=p.row->tail;
        return p.base+w->base+63-std::countl_zero(w->mask);
    }
public:
    LayerMap(const Layout& layout,Planes& src):offsets(*src.table),items(*src.table),
        masks(*src.table),scratch(*src.table),digits(*src.table),excess(*src.table) {
        Position end;
        const U n=src.tracks().first;
        items.reserve(n);masks.reserve(n);
        for (U id=0;id<layout.layers.size();++id) {
            offsets.push_back(end);
            layout.ordered(src,id,[&](U base,const Track& row) {
                Item item{end,base,&row};
                items.push_back(item);
                masks.push_back(Support(layout.layers[id].size));
                ++end.track;end.value+=row.digits;end.carry+=row.extra;
                for(U i=0;i<masks.back().height;++i)
                    end.bound+=blocks(first(item),last(item),row.words,i);
            });
        }
        offsets.push_back(end);
        scratch.resize(end.bound);
        digits.resize(end.value);
        excess.resize(end.carry);
        const auto byte_offset=[&](U j){
            const auto& pos=j<n ? items[j].pos : end;
            return pos.bound*sizeof(U)+pos.value+pos.carry;
        };
        tile::map_tiles({n,tile::partitions(1+(end.value>>15))},[&](U,U j) {
            const auto& p=items[j];
            auto& support=masks[j];
            auto* buf=scratch.data()+p.pos.bound;
            for(U i=0;i<support.height;++i) {
                support.level[i].begin=buf;
                buf+=blocks(first(p),last(p),p.row->words,i);
            }
            auto* values=digits.data()+p.pos.value;
            U extra=p.pos.carry;
            for (auto* w=p.row->head;w;w=w->next) {
                support.bits_at(p.base+w->base,w->mask);
                const U n=w->size();
                std::memcpy(values,w->digits(),n);
                values+=n;
                if (w->extra) {
                    std::memcpy(excess.data()+extra,w->digits()+n,w->extra);
                    extra+=w->extra;
                }
            }
        },byte_offset,[&](U j){tile::retain(items[j].row->head);});
        src.retire();
        items.reset();
    }
    U reserve() const {
        U n=digits.size()+excess.size()*2;
        for(auto& run:masks) for(U i=0;i<run.height;++i) n+=8*run.level[i].size();
        return n;
    }
    SparseOctets body(U id) const {
        const auto a=offsets[id],b=offsets[id+1];
        return {std::span(masks).subspan(a.track,b.track-a.track),
                std::span(digits).subspan(a.value,b.value-a.value)};
    }
    Bytes carry(U id) const {
        const auto a=offsets[id],b=offsets[id+1];
        return std::span(excess).subspan(a.carry,b.carry-a.carry);
    }
};

// A zero byte at a declared site spells -1. Positions with coefficient
// zero have no site. A marked final digit (255) asks for an unsigned
// excess in that layer's child. The current magnitude never changes
// placement, signedness, width or the identity of a layer.
inline Buffer serialize(const Clock& clock,const Layout& layout,Planes&& layers,Count& count) {
    count.tracks=layers.tracks();
    Buffer wire(kMagic,kMagic+4);
    const auto timing=clock.bytes();
    LayerMap map(layout,layers);
    wire.reserve(map.reserve()+wire.size()+timing.size());
    constexpr std::array<U8,4> tag{'H','C','0','1'};
    EnclosureSpec root;
    root.has_extent=true;root.extent=timing.size();root.bit_width=8;
    root.meta=tag;root.raw_bytes=timing;
    const auto env=append_enclosure(root,{},wire,true);
    Buffer role;
    for (U id=0;id<layout.layers.size();++id) {
        role.clear();
        append_varint(id,role);
        const auto body=map.body(id);
        const auto extra=map.carry(id);
        if (body.values.empty()) continue;
        (id&1?count.motion:count.image)+=body.values.size();
        ++count.layers;
        EnclosureSpec e;
        e.has_extent=true;e.extent=layout.layers[id].size;e.meta=role;e.bit_width=8;
        e.sparse_octets=&body;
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

template<class Input>
inline Buffer tokenize(const Clock& clock,const Layout& layout,Input&& events,Count& count,
                       U* moving_rows=nullptr) {
    return serialize(clock,layout,layout.transform<false>(std::forward<Input>(events),moving_rows),count);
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
    Layout layout;
    Planes changes;
    U image=0,motion=0;
    explicit Field(Clock c):clock(std::move(c)),layout(clock.shape()),changes(layout.g) {}
};
// Sparse readback is distinct from rendering. A finite prefix commits
// complete layers only. Nothing after the admitted cut is needed.
inline Field detokenize(const Forest& f,U through=UINT64_MAX,bool key_only=false) {
    std::vector<const Span*> spans(f.enclosures.size());
    for (const auto& s:f.spans) if (s.kind==SPAN_SUPPORT) spans.at(s.owner)=&s;
    if (spans.empty() || !spans[0]) throw invalid_argument("clock unavailable");
    Field field(timing(f,*spans[0]));
    auto& plan=field.layout;
    Planes coded(plan.g);
    coded.begin();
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
            plan.place(coded,id,site,int32_t(zigzag_nz_decode(v)));
        });
        if (!rest.empty()) throw invalid_argument("unclaimed excess");
    }
    coded.finish();
    field.changes=plan.transform<true>(std::move(coded));
    return field;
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
