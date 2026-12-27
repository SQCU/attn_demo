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
    // A word that straddles two local strips is merged before either
    // slice is published. The mask hierarchy is never flattened.
    template<class Sink> void visit(Arena& dst,U64 extent,Sink send) const {
        const Size width=std::min<U64>(8,ceil_div(extent,8));
        if(!height || !levels[0].count) {
            static constexpr U8 vacant[8]{};
            send(Bytes(vacant,width));
            return;
        }
        for(U32 h=height;h-->0;) for(auto* s=levels[h].head;s;s=s->next) {
            if(!s->used) continue;
            auto n=h+1==height?width:8*s->used;
            if constexpr(std::endian::native==std::endian::little)
                send(Bytes(reinterpret_cast<const U8*>(s->data),n));
            else {
                auto* p=dst.array<U8>(n);
                for(Size j=0;j<n;++j) p[j]=U8(s->data[j>>3]>>(8*(j&7)));
                send(Bytes(p,n));
            }
        }
    }
};

// A physical split can affect a dictionary word. The only cuts that
// create independent legs are certified by Vocab::interior. Unresolved
// tails and heads form one ordinary dictionary input, across any number
// of adjacent storage pages.
struct Leg {
    Vocab::Piece piece;
    Leg* next;
};
struct Strand {
    Bytes raw;
    Leg* middle;
    void prepare(Worker& w,const Vocab* book) {
        if(!book) return;
        auto cut=book->interior(raw);
        if(cut.lo==cut.hi) return;
        middle=w.output.make<Leg>();
        middle->piece.input=raw.subspan(cut.lo,cut.hi-cut.lo);
        book->schedule(w,middle->piece,[](Worker&){});
    }
};

struct Role {
    SpanKind kind;
    Leg *first,*last;
    Size wire_offset,dst,count,length;
    void add(Leg* part) {
        if(last) last->next=part;else first=part;
        last=part;length+=part->piece.bytes();
    }
    template<class Sink> void bytes(Sink sink) const {
        Size i=wire_offset;
        for(auto* p=first;p;p=p->next) {
            const auto& x=p->piece;
            if(x.slices.empty()) tiles::emit(i,x.input,sink);
            else for(auto v:x.slices) tiles::emit(i+v.rank,v.items,sink);
            i+=x.bytes();
        }
    }
    template<class Sink> void ids(Sink sink) const {
        for(auto* p=first;p;p=p->next) p->piece.emit(sink);
    }
};

struct Writer {
    struct Raw {Raw* previous;View<U8> view;};
    Worker& w;
    Role& role;
    const Vocab* book;
    Raw* last=nullptr;
    Size count=0,total=0;
    void append(Bytes b) {
        if(b.empty()) return;
        if(last && last->view.items.data()+last->view.items.size()==b.data()) {
            last->view.items={last->view.items.data(),last->view.items.size()+b.size()};
        } else {
            last=w.temporary.make<Raw>(last,View<U8>{total,b});
            ++count;
        }
        total+=b.size();
    }
    void flush() {
        if(!count) return;
        auto* p=w.output.make<Leg>();
        if(count==1) p->piece.input=last->view.items;
        else {
            auto* views=w.output.array<View<U8>>(count);
            p->piece.slices={views,count};
            while(last) {views[--count]=last->view;last=last->previous;}
        }
        last=nullptr;count=total=0;
        role.add(p);
        if(book) book->schedule(w,p->piece,[](Worker&){});
    }
    void append(Strand part) {
        if(!part.middle) {append(part.raw);return;}
        const auto inner=part.middle->piece.input;
        const auto start=Size(inner.data()-part.raw.data());
        append(part.raw.first(start));
        flush();
        role.add(part.middle);
        append(part.raw.subspan(start+inner.size()));
    }
};

struct Disclosure {
    Role spans[10];
    Size length;
    const Vocab* dictionary;
    Writer open(Worker& w,SpanKind kind) {
        auto& s=spans[length++];
        s.kind=kind;
        return {w,s,dictionary};
    }
    void put(Worker& w,SpanKind kind,Bytes bytes) {
        if(bytes.empty()) return;
        auto output=open(w,kind);
        output.append(bytes);output.flush();
    }
    void placement(Worker& w,Support support,U64 extent,bool values) {
        if(extent==1 && values) return;
        auto output=open(w,SPAN_SUPPORT);
        support.visit(w.output,extent,[&](Bytes b){output.append(b);});
        output.flush();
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
        placement(w,s,b.size(),used!=0);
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

// The output for one occupied strip. Absolute rank is fixed by
// geometry before the strip is computed. Neither a neighbouring strip
// nor an outer depth is needed to construct it.
struct Strip {
    Strip* next;
    Support cover[4];
    Strand body[4];
    std::span<U8> excess[4];
    void encode(Worker& w,const Series& samples,U64 base,U64 width,U64 extent,const Vocab* dict) {
        auto& arena=w.output;
        U8 *value[4],*carry[4];
        for(int c=0;c<4;++c) if(samples.values[c]) {
            cover[c]=Support::start(arena,extent);
            auto n=samples.values[c],e=samples.carry[c];
            auto* b=arena.array<U8>(n+e);
            body[c].raw={b,n};excess[c]={b+n,e};
            value[c]=b;carry[c]=b+n;
        }
        for(auto* p=samples.first;p;p=p->next) {
            const auto* src=p->payload();
            for(int c=0;c<4;++c) if(p->mask[c]) {
                cover[c].add(arena,base+c*width+p->base,p->mask[c]);
                const auto n=std::popcount(p->mask[c]);
                tiles::copy_bytes(value[c],src,n);
                value[c]+=n;src+=n;
                if(auto m=p->more[c]) {
                    tiles::copy_bytes(carry[c],src,m);
                    carry[c]+=m;src+=m;
                }
            }
        }
        // Independent interiors can already be spelled. Only their
        // ordinal offsets will be supplied by the ordered fold.
        for(auto& b:body) if(!b.raw.empty()) b.prepare(w,dict);
    }
};
struct Part {
    Strip *first,*last;
    Size values[4],carry[4];
    void add(Strip* s) {
        if(last) last->next=s;else first=s;
        last=s;
        for(int c=0;c<4;++c) {
            values[c]+=s->body[c].raw.size();
            carry[c]+=s->excess[c].size();
        }
    }
};

struct Layer {
    Disclosure out;
    U64 extent;
    Size values,carry;
    // The fold only handles ordered edges and carries. Each fragment's
    // rank support, digits and independent spelling are already owned.
    void close(Worker& w,U64 id,U64 parent,std::span<Part*> occupied) {
        if(occupied.empty()) return;
        for(auto* s:occupied) for(int c=0;c<4;++c) {
            values+=s->values[c];
            carry+=s->carry[c];
        }
        if(!values) return;
        auto* key=w.output.array<U8>(10);
        auto length=number(key,id)-key;
        out.header(w,extent,parent,{key,Size(length)},false,true);
        auto* place=&out.spans[out.length++];
        place->kind=SPAN_SUPPORT;
        auto value=out.open(w,SPAN_VALUES);
        Support support{};
        for(auto* s:occupied) for(int c=0;c<4;++c) if(s->values[c]) {
            for(auto* z=s->first;z;z=z->next) if(!z->body[c].raw.empty()) {
                support.merge(z->cover[c]);
                value.append(z->body[c]);
            }
        }
        value.flush();
        if(extent==1) {
            *place=out.spans[--out.length];
            out.spans[out.length]={};
        } else {
            Writer mask{w,*place,out.dictionary};
            support.visit(w.output,extent,[&](Bytes b){mask.append(b);});
            mask.flush();
        }
        if(carry) {
            auto support=Support::start(w.output,carry);
            Size rank=0,used=0;
            Role content{};
            content.kind=SPAN_VALUES;
            Writer suffix{w,content,out.dictionary};
            for(auto* s:occupied) for(int c=0;c<4;++c) if(s->carry[c])
                for(auto* z=s->first;z;z=z->next) {
                    auto b=z->excess[c];
                    if(b.empty()) continue;
                    Size active=0;
                    for(Size i=0;i<b.size();) {
                        const Size j=rank&63;
                        const Size n=std::min<Size>(64-j,b.size()-i);
                        const auto m=tiles::ballot(b.subspan(i,n));
                        support.word(w.output,rank>>6,m<<j);
                        for(auto bits=m;bits;bits&=bits-1) b[active++]=b[i+std::countr_zero(bits)];
                        rank+=n;i+=n;
                    }
                    used+=active;suffix.append(Bytes(b.first(active)));
                }
            out.header(w,carry,extent,{},true,used!=0);
            out.placement(w,support,carry,used!=0);
            if(used) {suffix.flush();out.spans[out.length++]=content;}
        }
        out.close(w);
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
                s.wire_offset=wire_bytes;s.dst=id_count;
                wire_bytes+=s.length;
                for(auto* p=s.first;p;p=p->next) {
                    p->piece.dst=id_count;
                    id_count+=p->piece.count;
                }
                s.count=id_count-s.dst;
            }
        };
        add(root);
        for(Size i=0;i<n;++i) add(layer[i].out);
        add(end);
    }
    template<class Sink> void bytes(Sink sink) const {
        visit([&](Size,const Role& r){r.bytes(sink);});
    }
    template<class Sink> void ids(Sink sink) const {
        visit([&](Size,const Role& r){r.ids(sink);});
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
