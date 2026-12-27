// One order of header, support and value roles. Physical completion
// and dictionary boundaries have no authority to change this order.
#pragma once
#include "field_order.h"

namespace cca::field::program {
struct Extents {
    Size bytes=0,ids=0;
};
struct Disclosure {
    Role spans[10];
    ScopeKey key;
    Size length,index;
    const Vocab* dictionary;
    Completion completion;
    bool consume;
    void* owner;
    void (*counted)(void*,Worker&,Size,Extents);

    void append(Worker& w,SpanKind kind,Strand source) {
        if(!source.size) return;
        source.close(w,dictionary);
        auto& r=spans[length++];
        r.kind=kind;r.length=source.size;r.source=source;
        r.scope=key.before(kind==SPAN_SUPPORT?FR_SUPPORT:kind==SPAN_VALUES?FR_VALUES:
                           kind==SPAN_META?FR_META:kind==SPAN_CLOSE?FR_BODY:FR_MAGIC);
    }
    void put(Worker& w,SpanKind kind,Bytes data) {
        append(w,kind,Strand::literal(w,dictionary,data));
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
    void raw(Worker& w,std::span<U8> b,U64 parent,Bytes meta) {
        auto m=w.temporary.mark();
        Placement mask(w.temporary,b.size(),ceil_div(b.size(),64));
        Size used=0;
        for(Size i=0;i<b.size();i+=64) {
            auto bits=tiles::ballot(b.subspan(i,std::min<Size>(64,b.size()-i)));
            mask.word(i>>6,bits);
            used+=tiles::gather(b.data()+used,b.subspan(i,std::min<Size>(64,b.size()-i)),bits);
        }
        header(w,b.size(),parent,meta,parent!=0,used!=0);
        append(w,SPAN_SUPPORT,mask.release(Spelled(w,dictionary)).expose(Spelled(w,dictionary),b.size(),used!=0));
        put(w,SPAN_VALUES,b.first(used));
        w.temporary.restore(m);
    }
    void close(Worker& w) {put(w,SPAN_CLOSE,{&kClose,1});}
    void count(Worker& w) {
        Extents amount;
        for(Size i=0;i<length;++i) {
            auto& r=spans[i];
            amount.bytes+=r.length;
            for(auto* p=r.source.first;p;p=p->next) r.count+=p->piece.count;
            amount.ids+=r.count;
            if(consume) r.consumed(w);
        }
        counted(owner,w,index,amount);
    }
    void commit(Worker& w) {
        Size n=1;
        for(Size i=0;i<length;++i) for(auto* p=spans[i].source.first;p;p=p->next) ++n;
        completion={n,this,[](void* ctx,Worker& q){static_cast<Disclosure*>(ctx)->count(q);}};
        for(Size i=0;i<length;++i) for(auto* p=spans[i].source.first;p;p=p->next) {
            p->listener=&completion;
            p->event(w);
        }
        completion.arrive(w);
    }
};

struct Layer {
    Disclosure out;
    U64 extent,clock;
    Size id,values,carry;
    Neighbours<Fragment> order;
    static Fragment adjacent(void* ctx,Worker& w,Fragment left,Fragment right) {
        left.merge(w,static_cast<Layer*>(ctx)->out.dictionary,right);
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
    struct Extra {
        Layer* owner;
        Carry run;
        CarryPage** pages;
        Neighbours<Support> order;
        Arena table;
        Size remaining=2;
        void retire(Worker& w) {
            w.arrived(remaining,[this](Worker& q){table.retire(q.output);});
        }
        void start(Worker& w) {
            table.enter(w.output);
            pages=table.array<CarryPage*>(run.pages);
            Size j=0;
            for(auto* p=run.first;p;p=p->next) pages[j++]=p;
            order.open(table,run.pages,this,
                [](void* ctx,Worker& q,Support a,Support b) {
                    a.merge(Spelled(q,static_cast<Extra*>(ctx)->owner->out.dictionary),b);return a;
                },[](void* ctx,Worker& q,Support support) {
                    auto* self=static_cast<Extra*>(ctx);
                    auto& out=self->owner->out;
                    bool live=self->run.data.size!=0;
                    const auto parent=out.key;
                    out.header(q,self->run.size,self->owner->extent,{},true,live);
                    out.append(q,SPAN_SUPPORT,support.expose(Spelled(q,out.dictionary),self->run.size,live));
                    out.append(q,SPAN_VALUES,self->run.data);
                    out.key=parent;
                    out.close(q);out.commit(q);
                    self->retire(q);
                });
            auto local=[this](Worker& q,Size i,Size prefix) {
                const auto& p=*pages[i];
                auto mark=q.temporary.mark();
                Placement mask(q.temporary,run.size,ceil_div(p.length+(prefix&63),64));
                for(auto r:p.words) {
                    auto data=r.word->excess(p.channel);
                    while(!data.empty()) {
                        auto n=std::min<Size>(64,data.size());
                        mask.add(prefix,ballot(data.first(n)));
                        prefix+=n;data=data.subspan(n);
                    }
                }
                auto s=mask.release(Spelled(q,owner->out.dictionary));
                q.temporary.restore(mark);
                p.users->drop(q);
                order.offer(q,i,s);
            };
            auto* offsets=ordered_scan(table,w,run.pages,Size(0),
                [](Worker&,Arena&,Size a,Size b){return a+b;},local,
                [this](Worker& q){retire(q);});
            map_tiles(w,{run.pages,0,0,1,sizeof(CarryPage)},
              [this,offsets](Worker& q,Size i){offsets->supply(q,i,pages[i]->length);},
              [](Worker&){});
        }
    };
    void publish(Worker& w,Fragment f) {
        values=f.digits.size;carry=f.extra.size;
        if(!values) {out.commit(w);return;}
        auto* key=w.output.array<U8>(10);
        const auto n=Size(number(key,id)-key);
        out.header(w,extent,clock,{key,n},false,true);
        out.append(w,SPAN_SUPPORT,f.support.expose(Spelled(w,out.dictionary),extent,true));
        out.append(w,SPAN_VALUES,f.digits);
        if(!carry) {out.close(w);out.commit(w);return;}
        auto* path=w.output.make<Extra>();
        path->owner=this;path->run=f.extra;
        path->start(w);
    }
};

struct Sink {
    enum Kind {BytesOnly,DictionaryIDs,Paired,TrainingWindow,ByteDestination,IDDestination};
    Kind kind=Paired;
    ActionViews* window=nullptr;
    std::span<U8> bytes{};
    std::span<U16> ids{},scopes{};
    bool spelling() const {return kind!=BytesOnly && kind!=ByteDestination;}
    bool keep_wire() const {return kind==Paired || kind==BytesOnly;}
    void send(Worker& w,const Role& r,Size index,Size layers,const Vocab* v) const {
        if(kind==ByteDestination) {
            if(r.wire_offset>bytes.size() || r.length>bytes.size()-r.wire_offset)
                throw std::length_error("CCC byte destination");
            r.bytes([&](auto z){tiles::copy_bytes(bytes.data()+z.rank,z.items.data(),z.items.size());});
        }
        if(kind==IDDestination) {
            if(r.dst>ids.size() || r.count>ids.size()-r.dst ||
                (!scopes.empty() && r.dst+r.count>scopes.size())) throw std::length_error("CCC ID destination");
            for(auto* p=r.source.first;p;p=p->next) p->piece.scatter(w,ids.data());
            if(!scopes.empty()) r.scoped(*v,[&](auto z,U16 key) {
                std::fill_n(scopes.data()+z.rank,z.items.size(),key);
            });
        }
        if(kind==TrainingWindow) {
            const Size depth=!index || index>layers?SIZE_MAX:(index-1)/2;
            r.scoped(*v,[&](auto z,U16 scope){window->add(w,index,depth,r.kind,z,scope);});
        }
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
            r.wire_offset=start.bytes;r.dst=start.ids;
            for(auto* p=r.source.first;p;p=p->next) {
                p->piece.dst=start.ids;
                start.ids+=p->piece.count;
            }
            start.bytes+=r.length;
            sink.send(w,r,index,n,d.dictionary);
            if(sink.kind==Sink::ByteDestination) r.consumed(w);
        }
        if(index==n+1) {wire_bytes=start.bytes;id_count=start.ids;}
    }
    void open(Worker& w,Size layers,const Vocab* v,Sink target) {
        n=layers;sink=target;
        if(sink.kind==Sink::TrainingWindow) sink.window->open(n+2);
        layer=zeros<Layer>(w.output,n);
        table.enter(w.output);
        auto* offsets=ordered_scan(table,w,n+2,Extents{},
            [](Worker&,Arena&,Extents x,Extents y){return Extents{x.bytes+y.bytes,x.ids+y.ids};},
            [this](Worker& q,Size i,Extents offset){publish(q,i,offset);},
            [this](Worker& q){table.retire(q.output);});
        for(Size i=0;i<n+2;++i) {
            auto& d=at(i);
            d.index=i;d.owner=offsets;
            d.consume=!sink.keep_wire() && sink.kind!=Sink::ByteDestination;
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
        visit([&](Size,const Role& r){r.ids(send);});
    }
    template<class F> void cuts(F send) const {
        for(Size i=0;i<n;i+=2) {
            const auto& d=at(i+(layer[i+1].values?2:1));
            if(!d.length) continue;
            const auto& last=d.spans[d.length-1];
            send(i/2,last.wire_offset+last.length,last.dst+last.count);
        }
    }
    template<class T> void write(Team& team,std::span<T> destination,std::span<U16> scopes={}) const {
        Sink target;
        if constexpr(std::is_same_v<T,U16>) {target.kind=Sink::IDDestination;target.ids=destination;target.scopes=scopes;}
        else {target.kind=Sink::ByteDestination;target.bytes=destination;}
        auto& w=team.resume();
        map_tiles(w,{n+2},[this,target](Worker& q,Size i) {
            const auto& d=at(i);
            for(Size j=0;j<d.length;++j) target.send(q,d.spans[j],i,n,d.dictionary);
        },[](Worker&){});
        team.finish();
    }
};
} // namespace cca::field::program
