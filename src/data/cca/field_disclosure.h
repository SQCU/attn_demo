// HC01 disclosures. A Packet is the sparse image of one rank interval
// in one support. A role is the logical byte view committed to an output.
// Fragment boundaries, executor slots and codebook IDs carry no rank.
#pragma once
#include "../clodtok.h"

namespace cca::field::program {
using namespace tiles;
using Size=std::size_t;
using Bytes=tiles::Bytes;

struct Packet {
    Packet* next;
    U64 base;
    U32 tick;
    U16 mask[4];
    U8 more[4];
    const U8* payload() const {return reinterpret_cast<const U8*>(this+1);}
};

// A column owns only occupied 64-bit words. A single boundary word at
// each height can coincide with the next segment. Merge these by OR.
struct Column {
    struct Slice {Slice* next;Size used,capacity;U64* data;};
    Slice *head,*tail;
    U64 first,last;
    Size count;
    void append(Arena& dst,U64 rank,U64 bits) {
        if(!count) first=rank;
        if(!tail || tail->used==tail->capacity) {
            const Size n=std::min<Size>(512,4+count);
            auto* p=dst.make<Slice>();
            p->capacity=n;p->data=dst.array<U64>(n);
            if(!tail) head=p;else tail->next=p;
            tail=p;
        }
        tail->data[tail->used++]=bits;
        last=rank;++count;
    }
    void merge(Column& other) {
        if(!other.count) return;
        if(!count) {*this=other;return;}
        if(last==other.first) {
            tail->data[tail->used-1]|=*other.head->data++;
            --other.head->used;
            if(!--other.count) return;
        }
        tail->next=other.head;tail=other.tail;
        last=other.last;count+=other.count;
    }
};
struct Support {
    Column* levels;
    U32 height;
    static Support start(Arena& dst,Size extent) {
        const U32 depth=std::max<U32>(1,U32(ceil_div(std::bit_width(extent-1),6)));
        auto cols=dst.array<Column>(depth);
        std::fill_n(cols,depth,Column{});
        return {cols,depth};
    }
    void word(Arena& dst,U64 i,U64 value) {
        for(U32 h=0;h<height && value;++h) {
            auto& col=levels[h];
            if(col.count && col.last==i) {
                col.tail->data[col.tail->used-1]|=value;
                return;
            }
            col.append(dst,i,value);
            value=U64(1)<<(i&63);
            i>>=6;
        }
    }
    void add(Arena& dst,U64 rank,U16 mask) {
        const auto j=rank>>6,q=rank&63;
        word(dst,j,U64(mask)<<q);
        if(q>48) word(dst,j+1,mask>>(64-q));
    }
    void merge(Support right) {
        if(!right.height) return;
        if(!height) {*this=right;return;}
        for(U32 h=0;h<height;++h) levels[h].merge(right.levels[h]);
    }
    Bytes disclose(Arena& dst,U64 extent,bool values) const {
        const Size width=extent==1 && values?0:std::min<U64>(8,ceil_div(extent,8));
        if(!width) return {};
        if(!height || !levels[0].count) {
            auto* p=dst.array<U8>(width);std::memset(p,0,width);
            return {p,width};
        }
        Size size=width;
        for(U32 h=0;h+1<height;++h) size+=8*levels[h].count;
        auto* p=dst.array<U8>(size);
        auto* out=p;
        for(U32 h=height;h-->0;) for(auto* s=levels[h].head;s;s=s->next) {
            auto n=h+1==height?width:8*s->used;
            if(!s->used) continue;
            if constexpr(std::endian::native==std::endian::little) std::memcpy(out,s->data,n);
            else for(Size j=0;j<n;++j) out[j]=U8(s->data[j>>3]>>(8*(j&7)));
            out+=n;
        }
        return {p,size};
    }
};

inline U8* number(U8* out,U64 x) {
    do {*out++=U8(x&127)|U8((x>=128)<<7);x>>=7;}while(x);
    return out;
}

struct Role {
    SpanKind kind;
    Vocab::Piece piece;
    Size wire_offset;
};
struct Disclosure {
    Role spans[10];
    Size length;
    const Vocab* dictionary;
    void put(Worker& w,SpanKind kind,Bytes bytes) {
        if(bytes.empty()) return;
        auto& s=spans[length++];
        s.kind=kind;s.piece.input=bytes;
        if(dictionary) dictionary->schedule(w,s.piece,[](Worker&){});
    }
    void header(Worker& w,U64 extent,U64 parent,Bytes meta,bool leaf,bool valued) {
        U8 mark=BIT_SUPPORT;
        if(valued) mark|=BIT_VALUES;
        if(leaf) mark|=BIT_LEAF;
        if(extent!=parent) mark|=BIT_EXTENT;
        if(!parent) mark|=BIT_SPEC;
        if(!meta.empty()) mark|=BIT_META;
        auto* h=w.output.array<U8>(22);
        auto* p=h;
        *p++=mark;
        if(mark&BIT_EXTENT) p=number(p,extent);
        if(mark&BIT_SPEC) *p++=make_val_spec(8,false);
        if(mark&BIT_META) p=number(p,meta.size());
        put(w,SPAN_HEADER,{h,Size(p-h)});
        put(w,SPAN_META,meta);
    }
    // Raw child octets are sparse too. Unlike a coefficient digit, an
    // absent raw octet inherits zero. In particular a carry may be zero.
    void raw(Worker& w,std::span<U8> b,U64 parent,Bytes meta) {
        Support s=Support::start(w.output,b.size());
        Size used=0;
        for(Size i=0;i<b.size();i+=64) {
            const Size n=std::min<Size>(64,b.size()-i);
            const U64 active=tiles::ballot(b.subspan(i,n));
            s.word(w.output,i>>6,active);
            for(auto m=active;m;m&=m-1) b[used++]=b[i+std::countr_zero(m)];
        }
        header(w,b.size(),parent,meta,parent!=0,used!=0);
        put(w,SPAN_SUPPORT,s.disclose(w.output,b.size(),used!=0));
        put(w,SPAN_VALUES,b.first(used));
    }
    void close(Worker& w){put(w,SPAN_CLOSE,{&kClose,1});}
};

// All views in one run share clock and spatial shell. Canonical rank is
// already known when a packet arrives. No address array or pixel raster.
struct Series {
    Packet *first,*last;
    Size values[4],carry[4];
    void append(Packet* p) {
        if(last) last->next=p;else first=p;
        last=p;
        for(int c=0;c<4;++c) {
            values[c]+=std::popcount(p->mask[c]);
            carry[c]+=p->more[c];
        }
    }
    void absorb(Series& s) {
        if(!s.first) return;
        if(last) last->next=s.first;else first=s.first;
        last=s.last;
        for(int c=0;c<4;++c) {values[c]+=s.values[c];carry[c]+=s.carry[c];}
    }
};

struct Part {
    U64 base,width;
    Series samples;
    Support supports[4];
    U8 *values[4],*carry[4];
    // Both digit and carry buffers are already the final role's memory.
    void scatter(Worker& w,U64 extent) {
        auto& arena=w.output;
        for(int c=0;c<4;++c) if(samples.values[c]) supports[c]=Support::start(arena,extent);
        for(auto* p=samples.first;p;p=p->next) {
            const U8* src=p->payload();
            for(int c=0;c<4;++c) if(p->mask[c]) {
                supports[c].add(arena,base+c*width+p->base,p->mask[c]);
                Size n=std::popcount(p->mask[c]);
                std::memcpy(values[c],src,n);
                values[c]+=n;src+=n;
                if(auto m=p->more[c]) {
                    std::memcpy(carry[c],src,m);
                    carry[c]+=m;src+=m;
                }
            }
        }
    }
};

// Only last-reader events link a layer to its tiles. A vacant layer
// contributes nothing. Increasing depth belongs to the logical order,
// and imposes no corresponding execution-order edge on the next layer.
struct Layer {
    Disclosure out;
    U64 extent;
    Size values,carry;
    void process(Worker& w,U64 id,U64 parent,std::span<Part*> occupied) {
        if(occupied.empty()) return;
        for(auto* s:occupied) for(int c=0;c<4;++c) {
            values+=s->samples.values[c];
            carry+=s->samples.carry[c];
        }
        if(!values) return;
        auto* body=w.output.array<U8>(values);
        auto* excess=w.output.array<U8>(carry);
        auto* key=w.output.array<U8>(10);
        const auto length=number(key,id)-key;
        out.header(w,extent,parent,{key,Size(length)},false,true);
        Size v=0,e=0;
        for(auto* s:occupied) for(int c=0;c<4;++c) {
            s->values[c]=body+v;v+=s->samples.values[c];
            s->carry[c]=carry?excess+e:nullptr;e+=s->samples.carry[c];
        }
        auto sealed=[=,this](Worker& r) {
            Support mask{};
            for(auto* s:occupied) for(auto& x:s->supports) mask.merge(x);
            out.put(r,SPAN_SUPPORT,mask.disclose(r.output,extent,true));
            out.put(r,SPAN_VALUES,{body,values});
            if(carry) out.raw(r,{excess,carry},extent,{});
            out.close(r);
        };
        auto cost=[=,this](Size i){return i<occupied.size()?Size(occupied[i]->values[0]-body):values;};
        // The work prefix is needed only while launching. Keep it
        // immutable while the consumers advance their own cursors.
        auto* boundaries=w.output.array<Size>(occupied.size()+1);
        for(Size i=0;i<=occupied.size();++i) boundaries[i]=cost(i);
        map_tiles(w,{occupied.size()},[=,this](Worker& r,Size i) {
            occupied[i]->scatter(r,extent);
        },sealed,[=](Size i){return boundaries[i];});
    }
};

struct Publication {
    Disclosure root,end;
    Layer* layer;
    Size n,wire_bytes,id_count;
    template<class Sink> void visit(Sink sink) const {
        auto send=[&](const Disclosure& d,Size id) {
            for(Size i=0;i<d.length;++i) sink(id,d.spans[i]);
        };
        send(root,SIZE_MAX);
        for(Size i=0;i<n;++i) send(layer[i].out,i);
        send(end,SIZE_MAX);
    }
    void assign() {
        wire_bytes=0;id_count=0;
        auto add=[&](Disclosure& d) {
            for(Size i=0;i<d.length;++i) {
                auto& s=d.spans[i];
                s.wire_offset=wire_bytes;s.piece.dst=id_count;
                wire_bytes+=s.piece.input.size();id_count+=s.piece.count;
            }
        };
        add(root);
        for(Size i=0;i<n;++i) add(layer[i].out);
        add(end);
    }
    template<class Sink> void bytes(Sink sink) const {
        visit([&](Size,const Role& r){tiles::emit(r.wire_offset,r.piece.input,sink);});
    }
    template<class Sink> void ids(Sink sink) const {
        visit([&](Size,const Role& r){tiles::emit(r.piece.dst,r.piece.encoded,sink);});
    }
    void copy(std::vector<U8>& result) const {
        result.clear();result.reserve(wire_bytes);
        bytes([&](auto v){result.insert(result.end(),v.items.begin(),v.items.end());});
    }
    void copy(std::vector<U16>& result) const {
        result.clear();result.reserve(id_count);
        ids([&](auto v){result.insert(result.end(),v.items.begin(),v.items.end());});
    }
};
} // namespace cca::field::program
