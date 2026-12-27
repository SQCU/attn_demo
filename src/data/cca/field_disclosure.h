// One order of header, support and value roles. Physical completion
// and dictionary boundaries have no authority to change this order.
#pragma once
#include "field_order.h"

namespace cca::field::program {
struct Extents {
    Size bytes=0,ids=0;
};
struct Role {
    mutable clodtok::Interval words;
    SpanKind kind;
    ByteRun source;
    Size wire_offset;
    U16 scope;
    const U16* header_scopes;
    mutable Bytes decoded{};
    template<class F> void bytes(F f) const {source.visit(wire_offset,f);}
    template<class F> void scoped(const Vocab& v,F f) const {
        U64 off=0;
        Size pos=0;
        scope_slice(kind,off,words.encoded,v,[&](U64 i){return header_scopes?header_scopes[i]:scope;},
            false,0,[&](Size n,U16 key){
                f(View<U16>{words.dst+pos,words.encoded.subspan(pos,n)},key);
                pos+=n;
            });
    }
    void transfer(Worker& w,U8* dst=nullptr) const {
        source.distribute(w,[dst](Worker& q,Size,Size rank,Octets x) {
            auto release=[owner=x.owner](Worker& r){if(owner) owner->drop(r);};
            if(dst) tiles::transfer(q,x.bytes,{dst+rank,x.size()},{},0,release);
            else release(q);
        },{nullptr,[](void*,Worker&,Size){}});
    }
};
struct Disclosure {
    static constexpr Size capacity=10; // header, meta, support, data, child, close
    Role spans[capacity];
    ScopeKey key;
    Size length,index,pending=1;
    const Vocab* dictionary;
    void* owner;
    void (*counted)(void*,Worker&,Size,Extents);

    void commit(Worker& w) {
        w.arrived(pending,[this](Worker& q) {
            Extents sum{};
            for(Size i=0;i<length;++i) {
                sum.bytes+=spans[i].source.size;
                sum.ids+=spans[i].words.count;
            }
            counted(owner,q,index,sum);
        });
    }
    void append(Worker& w,SpanKind kind,ByteRun source) {
        if(!source.size) return;
        auto& r=spans[length++];
        r.kind=kind;r.source=source;
        r.scope=key.before(kind==SPAN_SUPPORT?FR_SUPPORT:kind==SPAN_VALUES?FR_VALUES:
                           kind==SPAN_META?FR_META:kind==SPAN_CLOSE?FR_BODY:FR_MAGIC);
        if(!dictionary) return;
        std::atomic_ref<Size>(pending).fetch_add(1,std::memory_order_relaxed);
        auto begin=[this,&r](Worker& q,Size) {
            clodtok::build(q,*dictionary,r.words,{this,[](void* p,Worker& lane,Size) {
                static_cast<Disclosure*>(p)->commit(lane);
            }});
        };
        if(source.leaves()==1) {
            r.words.input=source.root->item.bytes;
            begin(w,source.size);
        } else {
            auto* input=r.words.indexed=w.output.make<clodtok::Input>();
            input->index(w,source,To<Size>::bind(w,begin));
        }
    }
    void put(Worker& w,SpanKind kind,Bytes data) {
        append(w,kind,ByteRun::published(w.output,{data}));
    }
    void header(Worker& w,U64 extent,U64 parent,Bytes meta,bool leaf,bool valued) {
        auto* before=w.output.array<U16>(sizeof(Header::data));
        auto spec=make_val_spec(8,false);
        ScopeBindings inherited{parent,parent?spec:U8(0xff),parent!=0};
        auto* h=w.output.make<Header>(inherited,extent,spec,U8(BIT_EXTENT|BIT_SPEC),meta.size(),
                                       disclosure_bits(true,valued,leaf),&key,before);
        put(w,SPAN_HEADER,h->bytes());
        spans[length-1].header_scopes=before;
        put(w,SPAN_META,meta);
        key.metadata(meta);
    }
    void payload(Worker& w,std::span<U8> b) {
        OctetsMap bytes{w.output.make<OctetRow>()};
        bytes.append(w.output,b.data(),b.size());
        std::atomic_ref<Size>(pending).fetch_add(1,std::memory_order_relaxed);
        bytes.run(w,[=,this](Worker& q) {
            const auto& entry=*bytes.rows;
            const Size n=ceil_div(b.size(),64),used=entry.used;
            auto* bits=q.team->pages().data()+entry.masks;
            auto h=pyramid_height(b.size());
            MaskProjection op{q.output.array<MaskColumn>(h)};
            op.append(q.output,b.size(),h,n,ClaimSource::Words,0,n);
            op.run(q,{bits,n*8},[=,this](Worker& r) {
                auto mask=Placement{op.first,h}.release(Plain{r.output});
                append(r,SPAN_SUPPORT,mask.expose(Plain{r.output},b.size(),used!=0));
                put(r,SPAN_VALUES,b.first(used));
                commit(r);
            });
        });
    }
    void close(Worker& w) {put(w,SPAN_CLOSE,{&kClose,1});}
};

struct Layer {
    Disclosure out;
    U64 extent,clock;
    Size id,values,carry;
    Neighbours<Fragment> order;
    static Fragment adjacent(void*,Worker& w,Fragment left,Fragment right) {
        left.merge(w,right);
        return left;
    }
    void open(Arena& a,Size i,const Domain& d,U64 parent) {
        id=i;extent=d.extent;clock=parent;
        if(d.slots) order.open(a,d.slots,this,adjacent,[](void* ctx,Worker& w,Fragment f) {
            static_cast<Layer*>(ctx)->publish(w,f);
        });
    }

    // Raw excess is a child. Its own *relative* masks need the prefix
    // lengths of earlier excess fragments, independently of the digits.
    void additional(Worker& w,Carry run) {
        using Parts=tiles::Run<CarryMask>;
        auto local=[n=run.size](Worker& q,const Parts::Node* p,Size index,Size start,To<Support> done) {
            const auto h=pyramid_height(n);
            const auto max=ceil_div(p->size+(start&63),64);
            auto* claims=q.output.array<ClaimPair>(ceil_div(p->size,64)+p->leaves);
            Size count=0;
            Parts::each(p,index,start,[&](Size,Size base,const CarryMask& part) {
                for(auto bits:part.occupancy) {
                    if(bits) claims[count++]={base,bits};
                    base+=64;
                }
                part.owner->drop(q);
            });
            if(!count) {done(q,{});return;}
            MaskProjection op{q.output.array<MaskColumn>(h)};
            op.append(q.output,n,h,max,ClaimSource::Pairs,0,count,0,0,p->size);
            op.run(q,{reinterpret_cast<Byte*>(claims),count*sizeof(ClaimPair)},[=](Worker& r) {
                done(r,Placement{op.first,h}.release(Plain{r.output}));
            });
        };
        auto combine=[](Worker& q,Support l,Support r){l.merge(Plain{q.output},r);return l;};
        Parts::transform(w,run.root,0,0,32,local,combine,To<Support>::bind(w,[this,run](Worker& q,Support mask) {
            const auto parent=out.key;
            const bool live=run.data.size!=0;
            out.header(q,run.size,extent,{},true,live);
            out.append(q,SPAN_SUPPORT,mask.expose(Plain{q.output},run.size,live));
            out.append(q,SPAN_VALUES,run.data);
            out.key=parent;
            out.close(q);
            out.commit(q);
        }));
    }
    void publish(Worker& w,Fragment f) {
        values=f.digits.size;carry=f.extra.size;
        if(!values) {out.commit(w);return;}
        auto* key=w.output.array<U8>(10);
        const auto n=Size(number(key,id)-key);
        out.header(w,extent,clock,{key,n},false,true);
        out.append(w,SPAN_SUPPORT,f.support.expose(Plain{w.output},extent,true));
        out.append(w,SPAN_VALUES,f.digits);
        if(!carry) {out.close(w);out.commit(w);return;}
        additional(w,f.extra);
    }
};

struct Sink {
    enum Kind {BytesOnly,DictionaryIDs,Paired,Replay,TrainingWindow,ByteDestination,IDDestination};
    Kind kind=Paired;
    ActionViews* window=nullptr;
    std::span<U8> bytes{};
    std::span<U16> ids{},scopes{};
    bool spelling() const {return kind!=BytesOnly && kind!=ByteDestination;}
    bool keep_wire() const {return kind==Paired || kind==Replay || kind==BytesOnly;}
    void send(Worker& w,const Role& role,Size i,Size slots,const Vocab* v) const {
        if(kind==ByteDestination) {
            if(bytes.empty()) return; // owner supplies storage after sizing
            if(role.wire_offset>bytes.size() || role.source.size>bytes.size()-role.wire_offset)
                throw std::length_error("CCC byte destination");
            role.transfer(w,bytes.data()+role.wire_offset);
            return;
        }
        if(!spelling()) return;
        auto& x=role.words;
        U16* dst=nullptr;
        if(kind==IDDestination) {
            if(ids.empty()) return;
            if(x.dst>ids.size() || x.count>ids.size()-x.dst ||
                (!scopes.empty() && x.dst+x.count>scopes.size()))
                throw std::length_error("CCC ID destination");
            dst=ids.data()+x.dst;
        }
        auto done=[sink=*this,&role,i,slots,v](Worker& q,Size) {
            if(sink.kind==Replay) clodtok::Expansion{role.words.encoded,v}.into(q,role.decoded);
            if(!sink.keep_wire()) role.transfer(q);
            if(sink.kind!=TrainingWindow && sink.scopes.empty()) return;
            role.scoped(*v,[&](auto z,U16 scope) {
                if(sink.kind==TrainingWindow) {
                    const Size d=i/Disclosure::capacity;
                    sink.window->add(q,i,!d || d>slots?SIZE_MAX:(d-1)/2,role.kind,z,scope);
                } else {
                    tiles::transfer(q,{},{},sink.scopes.subspan(z.rank,z.items.size()),scope,
                                    [](Worker&){});
                }
            });
        };
        clodtok::place(w,*v,x,dst,To<Size>::bind(w,done));
    }
};

struct Publication {
    Disclosure root,end;
    Layer* layer;
    Size n,wire_bytes,id_count;
    Sink sink;
    Arena table;
    Disclosure& at(Size i) {return i==0?root:i==n+1?end:layer[i-1].out;}
    const Disclosure& at(Size i) const {return i==0?root:i==n+1?end:layer[i-1].out;}
    void publish(Worker& w,Size index,Extents start) {
        auto& d=at(index);
        for(Size i=0;i<d.length;++i) {
            auto& r=d.spans[i];
            r.wire_offset=start.bytes;r.words.dst=start.ids;
            start.bytes+=r.source.size;
            start.ids+=r.words.count;
            sink.send(w,r,index*Disclosure::capacity+i,n,d.dictionary);
        }
        if(index==n+1) {wire_bytes=start.bytes;id_count=start.ids;}
    }
    void open(Worker& w,Size layers,const Vocab* v,Sink target) {
        n=layers;sink=target;
        if(sink.kind==Sink::TrainingWindow) sink.window->open(Disclosure::capacity*(n+2));
        layer=zeros<Layer>(w.output,n);
        table.enter(w.output);
        auto* offsets=ordered_scan(table,w,n+2,Extents{},
            [](Worker& r,Arena&,Extents x,Extents y,auto publish) {
                publish(r,Extents{x.bytes+y.bytes,x.ids+y.ids});
            },
            [this](Worker& q,Size i,Extents offset,auto done){publish(q,i,offset);done(q);},
            [this](Worker& q){table.retire(q.output);});
        for(Size i=0;i<n+2;++i) {
            auto& d=at(i);
            d.index=i;d.owner=offsets;
            d.dictionary=sink.spelling()?v:nullptr;
            d.counted=[](void* p,Worker& q,Size index,Extents e) {
                static_cast<decltype(offsets)>(p)->supply(q,index,e);
            };
        }
    }
    template<class F> void visit(F send) const {
        for(Size index=0;index<n+2;++index) {
            const auto& d=at(index);
            for(Size j=0;j<d.length;++j) send(!index || index>n?SIZE_MAX:index-1,d.spans[j]);
        }
    }
    template<class F> void bytes(F send) const {
        visit([&](Size,const Role& r){r.bytes(send);});
    }
    template<class F> void ids(F send) const {
        visit([&](Size,const Role& r){r.words.emit(send);});
    }
    template<class F> void cuts(F send) const {
        for(Size i=0;i<n;i+=2) {
            const auto& d=at(i+(layer[i+1].values?2:1));
            if(!d.length) continue;
            const auto& last=d.spans[d.length-1];
            send(i/2,last.wire_offset+last.source.size,last.words.dst+last.words.count);
        }
    }
    template<class T> void write(Team& team,std::span<T> destination,std::span<U16> scopes={}) const {
        Sink target;
        if constexpr(std::is_same_v<T,U16>) {target.kind=Sink::IDDestination;target.ids=destination;target.scopes=scopes;}
        else {target.kind=Sink::ByteDestination;target.bytes=destination;}
        auto& w=team.resume();
        map_tiles(w,{n+2},[this,target](Worker& q,Size i) {
            const auto& d=at(i);
            for(Size j=0;j<d.length;++j) target.send(q,d.spans[j],i*Disclosure::capacity+j,n,d.dictionary);
        },[](Worker&){});
        team.finish();
    }
};
} // namespace cca::field::program
