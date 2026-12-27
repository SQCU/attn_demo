// Mesh strided page views and physical issuance for CCC closures.
#pragma once
#include "tile.h"
#include "tile_views.h"
#include <array>

namespace cca::tiles {
using I16x4=std::array<int16_t,4>;

struct RunStats {
    uint64_t cpu_color=0,ane_color=0,ane_calls=0,ane_lanes=0,ane_ns=0;
    uint64_t q32_slots=0;
    uint64_t air_color=0,air_color_calls=0,air_color_ns=0,ane_submit_ns=0;
    uint64_t cpu_products=0,cpu_wide_lanes=0,gpu_products=0,gpu_lanes=0,gpu_calls=0,gpu_ns=0;
    RunStats& operator+=(const RunStats& s) {
        cpu_color+=s.cpu_color;ane_color+=s.ane_color;ane_calls+=s.ane_calls;
        ane_lanes+=s.ane_lanes;ane_ns+=s.ane_ns;
        q32_slots+=s.q32_slots;
        air_color+=s.air_color;air_color_calls+=s.air_color_calls;
        air_color_ns+=s.air_color_ns;ane_submit_ns+=s.ane_submit_ns;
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
enum class Engine : unsigned { Cpu, Air, Ane };
enum class Kernel : unsigned { Match, Select, Measure, Expand, Project, Basis };
struct Operation {
    Kernel kind;
    const BitGrid* dictionary=nullptr;
    Size origin=0;
    Size lanes=0;
    uint64_t ns=0,submit_ns=0;
    bool complete=false;
    Engine engine=Engine::Air;
};
struct Launch {
    mesh_tile x,y;
    Operation op;
    Ticket receive;
    std::atomic<Launch*> next{nullptr};
    Pages& slab() const {return receive.team->pages();}
    void publish(){receive.post();}
};

// One physical submission stream. A predecessor and successor exchange
// ownership directly. The predecessor's own address marks completion
// between the tail exchange and the link. Neither side spins or waits.
struct Stream {
    alignas(128) std::atomic<Launch*> tail{nullptr};
    std::atomic<Size> pending{0};
    void* state=nullptr;
    void (*issue)(Stream&,Launch&);
    bool claim(Size lanes) {
        Size unused=0;
        return pending.compare_exchange_strong(unused,lanes,std::memory_order_acq_rel);
    }
    void submit(Launch& item,bool claimed=false) {
        if(!claimed) pending.fetch_add(item.op.lanes,std::memory_order_relaxed);
        auto* prev=tail.exchange(&item,std::memory_order_acq_rel);
        if(!prev) {issue(*this,item);return;}
        if(prev->next.exchange(&item,std::memory_order_acq_rel)==prev) {
            prev->publish();
            issue(*this,item);
        }
    }
    void complete(Launch& item,bool ok,uint64_t time) {
        item.op.ns=time;item.op.complete=ok;
        pending.fetch_sub(item.op.lanes,std::memory_order_relaxed);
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
    Stream* acquire(Size cursor,Size lanes) const {
        for(Size j=0;j<depth;++j) {
            auto& port=plane[(cursor+j)%depth];
            if(port.claim(lanes)) return &port;
        }
        return nullptr;
    }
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
    // All queues consume the same borrowed views. The private program
    // of each ANE port is also its one in-flight credit. No issuer
    // appends a second request to that program or waits for its event.
    template<class F>
    void apply(Worker& w,mesh_tile x,mesh_tile y,Operation op,F done,Stream* port=nullptr) const {
        auto* item=w.output.make<Launch>();
        item->x=x;item->y=y;item->op=op;
        item->receive=w.defer(w.id,[item,done](Worker& q){
            if(!item->op.complete) extent_error<std::runtime_error>("AIR or ANE completion");
            done(q,item->op);
        });
        if(port) port->submit(*item,true);
        else air.submit(*item);
    }
    // The fixed RHS contracts the same 4 input channels for every
    // occupied row. Dispatch to a free tensor plane, a free AIR plane,
    // or the issuing SIMD lane. Projection and trie work share those
    // AIR ports and bring no eligible static RHS to the tensor unit.
    template<class Host,class F>
    Engine contract(Worker& w,mesh_tile x,mesh_tile y,Size lanes,Host host,F done) const {
        Operation op{Kernel::Basis,nullptr,0,lanes};
        auto* port=lanes==spatial?ane.acquire(w.id,lanes):nullptr;
        if(port) op.engine=Engine::Ane;
        else if((port=air.acquire(w.id,lanes))) op.engine=Engine::Air;
        else {
            op.engine=Engine::Cpu;
            op.complete=true;
            map_rows(w,x,y,host,[op,done](Worker& q){done(q,op);});
            return op.engine;
        }
        apply(w,x,y,op,done,port);
        return op.engine;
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
