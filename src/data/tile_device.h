// Mesh strided page views and physical issuance for CCC closures.
#pragma once
#include "tile.h"
#include "tile_views.h"
#include <array>

namespace cca::tiles {
using I16x4=std::array<int16_t,4>;

struct RunStats {
    uint64_t cpu_color=0,ane_color=0,ane_calls=0,ane_lanes=0,ane_ns=0;
    uint64_t q32_slots=0,q32_inputs=0,q32_rows=0,q32_outputs=0,identity_rows=0;
    uint64_t air_color=0,ane_submit_ns=0;
    uint64_t cpu_products=0,cpu_wide_lanes=0,gpu_products=0,gpu_lanes=0,gpu_calls=0,gpu_ns=0;
    RunStats& operator+=(const RunStats& s) {
        cpu_color+=s.cpu_color;ane_color+=s.ane_color;ane_calls+=s.ane_calls;
        ane_lanes+=s.ane_lanes;ane_ns+=s.ane_ns;
        q32_slots+=s.q32_slots;q32_inputs+=s.q32_inputs;
        q32_rows+=s.q32_rows;q32_outputs+=s.q32_outputs;identity_rows+=s.identity_rows;
        air_color+=s.air_color;ane_submit_ns+=s.ane_submit_ns;
        cpu_products+=s.cpu_products;cpu_wide_lanes+=s.cpu_wide_lanes;
        gpu_products+=s.gpu_products;gpu_lanes+=s.gpu_lanes;
        gpu_calls+=s.gpu_calls;gpu_ns+=s.gpu_ns;
        return *this;
    }
};

struct Arguments {
    mesh_tile x,y,rank_view;
    Size phase;
    const void* ranks=nullptr;
    const void* source=nullptr;
    const void* destination=nullptr;
};
struct BitGrid {
    const void* table;
    const void* source;
    Size size;
    const SpanView* parts=nullptr;
    const Size* index=nullptr;
    Selection* selection=nullptr;
    Size *offsets=nullptr,*counts=nullptr;
    Size grain=0,words=0;
    Slot32 planes=0;
    void* dst=nullptr;
    bool reverse=false;
    uint64_t map_ns=0,store_ns=0;
    Arguments* views=nullptr;
};

// The closure carries immutable operands. The two coordinate views
// denote the actual backing memory. Readers see a result only after
// publication of the associated command or event chain.
enum class Kernel : unsigned { Match, Select, Measure, Expand, Project, Lift, Periodic, Basis };
struct Operation {
    Kernel kind;
    const BitGrid* dictionary=nullptr;
    Size origin=0;
    Size lanes=0;
    uint64_t ns=0,submit_ns=0;
    bool complete=false;
    Size tensor_sites=0,isolated_rows=0;
};
struct Launch {
    mesh_tile x,y;
    Operation op;
    Ticket receive;
    std::atomic<Launch*> next{nullptr};
    // These links join disjoint applications of a pointwise map. They
    // never enter the stream's own predecessor/successor relation.
    Launch *peer=nullptr,*last=nullptr;
    Size count=0;
    Slot32 shape[3]{};
    Pages& slab() const {return receive.team->pages();}
    Size cost() const {return count?count:op.lanes;}
    void publish(){
        auto* item=this;
        const bool valid=op.complete;
        do {
            auto* after=item->peer;
            item->op.complete=valid;
            const Ticket send=item->receive;
            send.post();
            item=after;
        } while(item);
    }
};

// One physical submission stream. A predecessor and successor exchange
// ownership directly. The predecessor's own address marks completion
// between the tail exchange and the link. Neither side spins or waits.
struct Stream {
    alignas(128) std::atomic<Launch*> tail{nullptr};
    std::atomic<Size> pending{0};
    void* state=nullptr;
    mesh_tile resident_input{};
    void (*issue)(Stream&,Launch&);
    void submit(Launch& item) {
        pending.fetch_add(item.cost(),std::memory_order_relaxed);
        auto* prev=tail.exchange(&item,std::memory_order_acq_rel);
        if(!prev) {issue(*this,item);return;}
        if(prev->next.exchange(&item,std::memory_order_acq_rel)==prev) {
            prev->publish();
            issue(*this,item);
        }
    }
    void complete(Launch& item,bool ok,uint64_t time) {
        item.op.ns=time;item.op.complete=ok;
        pending.fetch_sub(item.cost(),std::memory_order_relaxed);
        Launch* expected=&item;
        if(tail.compare_exchange_strong(expected,nullptr,std::memory_order_acq_rel)) {
            item.publish();
        } else if(auto* next=item.next.exchange(&item,std::memory_order_acq_rel)) {
            item.publish();
            issue(*this,*next);
        }
    }
};
struct Streams {
    Stream* plane=nullptr;
    Size depth=0;
    // For equal service per lane, the least outstanding work is the
    // earliest completion. Saturation adds a successor to that stream.
    void submit(Launch& launch) const {
        auto start=launch.receive.owner%depth;
        auto* to=&plane[start];
        auto pending=to->pending.load(std::memory_order_relaxed);
        for(Size i=1;i<depth && pending;++i) {
            auto& p=plane[(start+i)%depth];
            auto n=p.pending.load(std::memory_order_relaxed);
            if(n<pending){pending=n;to=&p;}
        }
        to->submit(launch);
    }
};
struct Devices {
    Streams air,ane;
    Size spatial=0;
    // Input producers do not depend on the tensor result. A single
    // partially occupied plane is shared across all ready documents.
    // An exchange transfers ownership of the entire list. Its pages are
    // kept alive by each producer's existing completion ticket.
    mutable std::atomic<Size> producers{0};
    mutable std::atomic<Launch*> partial{nullptr};
    void flush() const {
        auto* tail=partial.exchange(nullptr);
        if(!tail) return;
        for(auto* x=tail;x;x=x->peer)
            x->shape[1]=Slot32(x->op.isolated_rows);
        air.submit(*tail);
    }
    void begin_input(Team& team) {
        if(!ane.depth) return;
        producers.fetch_add(1);
        team.begin_input(this,[](void* p) {
            auto& d=*static_cast<Devices*>(p);
            if(d.producers.fetch_sub(1)==1) d.flush();
        });
    }
    void lift(Launch& l) const {
        l.count=l.op.lanes;l.last=&l;
        auto* a=&l;
        while(a->count<spatial) {
            Launch* empty=nullptr;
            if(partial.compare_exchange_strong(empty,a)) {
                if(!producers.load()) flush();
                return;
            }
            if(auto* b=partial.exchange(nullptr)) {
                b->last->peer=a;
                b->last=a->last;
                b->count+=a->count;
                a=b;
            }
        }
        Size prefix=0;
        for(auto* x=a;x;x=x->peer) {
            x->op.origin=prefix;
            x->op.tensor_sites=std::min(x->op.lanes,spatial-prefix);
            x->shape[0]=Slot32(spatial);x->shape[1]=Slot32(x->op.isolated_rows);
            x->shape[2]=Slot32(prefix);
            prefix+=x->op.tensor_sites;
        }
        ane.submit(*a);
    }
    // The program accepts independent surfaces. A complete spatial
    // plane retains its destination through brief bursts of ready work.
    template<class F>
    void apply(Worker& w,mesh_tile x,mesh_tile y,Operation op,F done) const {
        auto* item=w.output.make<Launch>();
        item->x=x;item->y=y;item->op=op;
        item->receive=w.defer(w.id,[item,done](Worker& q){
            if(!item->op.complete) extent_error<std::runtime_error>("AIR or ANE completion");
            done(q,item->op);
        });
        if(op.kind==Kernel::Basis) ane.plane[op.origin].submit(*item);
        else if(op.kind==Kernel::Lift) lift(*item);
        else air.submit(*item);
    }
};

#if defined(__APPLE__) && defined(CCCTOK_DEVICE)
Devices& devices();
const void* bind(Worker&,mesh_tile,const void*);
std::shared_ptr<void> compile_table(std::span<const Slot16>,std::span<const Arc>,
                    std::span<const Successors>,std::span<const Slot32>,Bytes);
#else
inline std::shared_ptr<void> compile_table(std::span<const Slot16>,std::span<const Arc>,
                    std::span<const Successors>,std::span<const Slot32>,Bytes){return {};}
inline const void* bind(Worker&,mesh_tile,const void*) {return nullptr;}
inline Devices& devices() {static Devices d;return d;}
#endif
} // namespace cca::tiles
