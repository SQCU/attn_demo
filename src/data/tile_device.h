// Mesh strided page views and physical issuance for CCC closures.
#pragma once
#include "tile_runtime.h"
#include <array>

namespace cca::tiles {
using I16x4=std::array<int16_t,4>;

struct RunStats {
    uint64_t cpu_color=0,ane_color=0,ane_calls=0,ane_lanes=0,ane_ns=0;
    uint64_t q32_slots=0,q32_inputs=0,q32_rows=0,q32_outputs=0,identity_rows=0;
    uint64_t air_color=0,ane_submit_ns=0;
    uint64_t gather_ns=0,ready_ns=0,queue_ns=0,reply_ns=0,scatter_ns=0;
    uint64_t cpu_products=0,cpu_wide_lanes=0,gpu_products=0,gpu_lanes=0,gpu_calls=0,gpu_ns=0;
    RunStats& operator+=(const RunStats& s) {
        cpu_color+=s.cpu_color;ane_color+=s.ane_color;ane_calls+=s.ane_calls;
        ane_lanes+=s.ane_lanes;ane_ns+=s.ane_ns;
        q32_slots+=s.q32_slots;q32_inputs+=s.q32_inputs;
        q32_rows+=s.q32_rows;q32_outputs+=s.q32_outputs;identity_rows+=s.identity_rows;
        air_color+=s.air_color;ane_submit_ns+=s.ane_submit_ns;
        ready_ns+=s.ready_ns;queue_ns+=s.queue_ns;
        gather_ns+=s.gather_ns;reply_ns+=s.reply_ns;scatter_ns+=s.scatter_ns;
        cpu_products+=s.cpu_products;cpu_wide_lanes+=s.cpu_wide_lanes;
        gpu_products+=s.gpu_products;gpu_lanes+=s.gpu_lanes;
        gpu_calls+=s.gpu_calls;gpu_ns+=s.gpu_ns;
        return *this;
    }
};

struct Arguments {
    BufferView x,y,rank_view;
    Size phase;
    const void* ranks=nullptr;
    const void* source=nullptr;
    const void* destination=nullptr;
};
// Up to seven borrowed vectors and the scalar parameters of an element
// map. Read-only short literals live with the arguments at submission.
struct Port {
    BufferView view{};
    const void *pointer=nullptr,*allocation=nullptr,*dictionary=nullptr;
};
struct Arrays {
    Slot64 shape[6]{};
    Port port[7]{};
};
struct BitGrid {
    const void* table;
    const void* source;
    Size size;
    const SpanView* parts=nullptr;
    const SpanIndex* index=nullptr;
    Selection* selection=nullptr;
    Size *offsets=nullptr,*counts=nullptr;
    Size grain=0,words=0;
    Slot32 planes=0,entries=0,extended=0,longest=1;
    void* dst=nullptr;
    bool reverse=false;
    uint64_t map_ns=0,store_ns=0;
    Arguments* views=nullptr;
};

// The physical thread coordinates and the independent leaf coordinates
// have separate extent maps. Both index the same borrowed disclosures.
struct Stripes {
    const BitGrid* first;
    Stripe* shapes;
    const SpanIndex *rows,*groups;
    Size threads,blocks;
    bool resident;
};

// The closure carries immutable operands. The two coordinate views
// denote the actual backing memory. Readers see a result only after
// publication of the associated command or event chain.
struct Operation {
    Kernel kind;
    const Stripes* dictionary=nullptr;
    Size origin=0;
    Size lanes=0;
    uint64_t ns=0,submit_ns=0;
    bool complete=false;
    Size tensor_sites=0,isolated_rows=0,planes=0;
    uint64_t gather_ns=0,ready_ns=0,queue_ns=0,reply_ns=0,scatter_ns=0;
    Engine engine=Engine::Air;
    Size vector_sites=0,rows=0;
    // Tensor stride is a property of the runner. This is only the
    // rectangle required by this contraction, including partial warps.
    Size columns=0;
    const Arrays* arrays=nullptr;
    const Port* source=nullptr;
    BufferView segments{};
};
struct Launch {
    BufferView x,y;
    Operation op;
    Ticket receive;
    Launch* next=nullptr;
    // Intrusive list of producers with a dependent dispatch at the
    // next depth. The detached ready list itself stays intact.
    Launch* consumer=nullptr;
    // These links join disjoint applications of a pointwise map. They
    // never enter the stream's own predecessor/successor relation.
    Launch *peer=nullptr,*last=nullptr;
    // A row slice owns disjoint inputs and outputs. The last finished
    // slice returns the original ticket to the dependent contraction.
    Launch *root=nullptr,*suffix=nullptr;
    std::atomic<Size> parts{1};
    Size count=0;
    Router::Route route{};
    using RowFn=void(*)(const Pages&,BufferView,BufferView);
    RowFn lower=nullptr;
    // Owned through device publication. Multiple dispatches in one
    // command never share the same writable set of scalar parameters.
    Slot32 shape[3]{};
    Pages& slab() const {return receive.team->pages();}
    Size cost() const {return count?count:op.lanes;}
    Launch* divide(Size n,Size sites) {
        auto* q=::new(slab().take(page_size)) Launch{};
        if(!root) root=this;
        root->parts.fetch_add(1,std::memory_order_relaxed);
        q->root=root;
        q->peer=peer;
        peer=suffix=q;
        q->receive=receive;
        q->op=op;q->lower=lower;
        q->x=slice(x,n,0,x.sizes[0]-n,x.sizes[1]);
        q->op.lanes-=sites;
        q->op.isolated_rows-=std::min(n,op.isolated_rows);
        x.sizes[0]=Slot32(n);
        op.lanes=sites;
        op.isolated_rows=std::min(n,op.isolated_rows);
        return q;
    }
    Operation result() const {
        auto r=op;
        for(auto* x=suffix;x;x=x->suffix) {
            r.complete&=x->op.complete;
            r.tensor_sites+=x->op.tensor_sites;
            r.vector_sites+=x->op.vector_sites;
            r.lanes+=x->op.lanes;
            r.planes+=x->op.planes;
            if(x->op.planes) {
                r.ns+=x->op.ns;r.submit_ns+=x->op.submit_ns;
                r.ready_ns+=x->op.ready_ns;r.queue_ns+=x->op.queue_ns;
                r.gather_ns+=x->op.gather_ns;r.reply_ns+=x->op.reply_ns;
                r.scatter_ns+=x->op.scatter_ns;
            }
        }
        return r;
    }
    void publish(){
        if(route.pool) route.complete(op.gather_ns+op.reply_ns+op.scatter_ns);
        auto* item=this;
        const bool valid=op.complete;
        do {
            auto* after=item->peer;
            item->op.complete=valid;
            const Ticket send=item->receive;
            auto* r=item->root;
            if(!r || r->parts.fetch_sub(1,std::memory_order_acq_rel)==1) send.post();
            item=after;
        } while(item);
    }
};

// Producers add independent, ready commands. Only a consumer which has
// detached a whole list reads its links. The exchange grants ownership
// without a shared consumer cursor or any producer-side wait for a link.
struct ReadyCommands {
    std::atomic<Launch*> head{nullptr};
    void put(Launch& x) {
        x.next=head.load(std::memory_order_relaxed);
        while(!head.compare_exchange_weak(x.next,&x,std::memory_order_seq_cst)) {}
    }
    Launch* take() {
        auto* list=head.exchange(nullptr,std::memory_order_seq_cst);
        Launch* first=nullptr;
        while(list) {
            auto* next=list->next;
            list->next=first;first=list;
            list=next;
        }
        return first;
    }
};
struct Streams;
struct alignas(128) Stream {
    Streams* fleet=nullptr;
    ReadyCommands* ready=nullptr;
    ReadyCommands pinned;
    std::atomic<bool> busy{false};
    bool batch=false;
    void* state=nullptr;
    BufferView resident_input{};
    Size commands=0,operations=0,mixed=0,edges=0,boundaries=0;
    uint64_t active_ns=0,gpu_ns=0,mixed_ns=0;
    Router* pool=nullptr;
    bool (*can_issue)(Stream&)=nullptr;
    bool (*issue)(Stream&,Launch&)=nullptr;
    // Completion and arrival are the only two wakeups. A release followed
    // by a probe pairs with put followed by acquisition. Either endpoint
    // may therefore finish the handoff, even across an empty transition.
    void drain();
    bool claim(){return !busy.load() && !busy.exchange(true);}
    bool offer() {
        if(!claim()) return false;
        drain();
        return true;
    }
    // A calibration referencing an already resident surface has a
    // physical address. Only this surface can consume such a request.
    void resident(Launch& item) {pinned.put(item);offer();}
    void publish_ring(Launch& first,Launch& last,bool ok,uint64_t ns);
    void complete(Launch& first,Launch& last,bool ok,uint64_t ns) {
        Launch* p=&first;
        while(p!=&last) {
            auto* next=p->next;
            p->op.complete=ok;
            p->publish();
            p=next;
        }
        complete(last,ok,ns);
    }
    void complete(Launch& item,bool ok,uint64_t time) {
        item.op.ns=time;item.op.complete=ok;
        item.publish();
        drain();
    }
};
struct Streams {
    Stream* plane=nullptr;
    Size depth=0,pitch=0;
    mutable ReadyCommands ready;
    mutable std::atomic<Size> rotation{0};
    void open(Stream* first,Size n,bool batch,Size columns=0) {
        plane=first;depth=n;pitch=columns;
        for(Size i=0;i<n;++i) {
            plane[i].fleet=this;plane[i].ready=&ready;plane[i].batch=batch;
        }
    }
    void wake() const {
        const auto start=rotation.fetch_add(1,std::memory_order_relaxed)%depth;
        for(Size i=0;i<depth && ready.head.load();++i)
            if(plane[(start+i)%depth].offer()) return;
    }
    void submit(Launch& launch) const {ready.put(launch);wake();}

    // A tensor's second dimension is an unordered disjoint union.
    // Compute its exclusive origins on the detached list. Neighbours
    // need only share the contraction. Slabs, weights in dictionaries,
    // epilogues, document clocks and return tickets are independent.
    // Round each half-pointer origin to one 16-byte vector.
    Launch* partition(Launch* first) const {
        auto* p=first;
        if(pitch) {
            Size end=0;
            for(;;) {
                p->op.origin=end;
                end+=align(p->op.columns,8);
                if(!p->next || end+p->next->op.columns>pitch) break;
                p=p->next;
            }
        }
        return std::exchange(p->next,nullptr);
    }
    // Return additional tensors to idle surfaces, then to the ready set.
    void spread(Launch* list) const {
        const auto start=rotation.fetch_add(1,std::memory_order_relaxed)%depth;
        for(Size i=0;list && i<depth;++i) {
            auto& s=plane[(start+i)%depth];
            if(!s.claim()) continue;
            auto* task=list;
            list=partition(task);
            s.issue(s,*task);
        }
        if(!list) return;
        while(list) {
            auto* x=list;
            list=list->next;
            ready.put(*x);
        }
        // A concurrent completion may have released its slot just
        // before put. Recheck after the publication to cover that edge.
        wake();
    }
};
inline void Stream::publish_ring(Launch& first,Launch& last,bool ok,uint64_t ns) {
    Launch* p=&first;
    while(p!=&last) {
        auto* next=p->next;
        p->op.complete=ok;
        p->publish();
        p=next;
    }
    last.op.ns=ns;last.op.complete=ok;
    last.publish();
    if(pinned.head.load(std::memory_order_acquire)) offer();
    else if(ready->head.load(std::memory_order_acquire)) {
        if(!offer() && fleet) fleet->wake();
    }
}
inline void Stream::drain() {
    for(;;) {
        if(can_issue && !can_issue(*this)) {
            busy.store(false,std::memory_order_seq_cst);
            if(!can_issue(*this)) {
                if(fleet && ready->head.load(std::memory_order_acquire)) fleet->wake();
                return;
            }
            if((!ready->head.load() && !pinned.head.load()) || busy.exchange(true)) return;
            continue;
        }
        auto* x=pinned.head.load()?pinned.take():nullptr;
        if(x) {
            // A resident calibration explicitly names its input surface.
            auto* list=std::exchange(x->next,nullptr);
            while(list) {
                auto* p=list;list=list->next;
                pinned.put(*p);
            }
        } else if(ready->head.load()) {
            x=ready->take();
            if(x && !batch && x->next) fleet->spread(fleet->partition(x));
        }
        if(x) {
            if(!issue(*this,*x)) return;
            continue;
        }
        busy.store(false,std::memory_order_seq_cst);
        if((!ready->head.load() && !pinned.head.load()) || busy.exchange(true)) return;
    }
}

struct Devices {
    mutable Router pool;
    Streams air,ane,prefix;
    Size spatial=0;
    // Input producers do not depend on the tensor result. A single
    // partially occupied plane is shared across all ready documents.
    // An exchange transfers ownership of the entire list. Its pages are
    // kept alive by each producer's existing completion ticket.
    mutable std::atomic<Launch*> partial{nullptr};
    Supply supply{this,[](const void* owner,Worker& w){
        static_cast<const Devices*>(owner)->flush(w);
    }};
    // Route a ready view. A plane may mix page tables. No runner sees a
    // partial submission as queued service, or a hold on one of its slots.
    void dispatch(Worker& w,Launch& a) const {
        Size slices=0,n=0;
        for(auto* p=&a;p;p=p->peer) {++slices;n+=p->x.sizes[0];}
        const Size sites=a.count;
        a.route=pool.route({Kernel::Lift,sites,n*sizeof(LiftRun)+sites*sizeof(LiftSite),
                            4*lift_nonzeros()*sites,true,w.team->size(),spatial,16});
        const auto engine=a.route.engine;
        Size prefix=0;
        for(auto* p=&a;p;p=p->peer) {
            auto& op=p->op;
            op.engine=engine;
            // The final ragged group uses the same rebasing as a full
            // plane. Its first run may start inside a previously split view.
            const auto start=row<LiftRun>(p->slab(),p->x,0)->first;
            op.origin=prefix;
            p->shape[0]=engine==Engine::Ane?Slot32(spatial):0;
            p->shape[1]=Slot32(op.isolated_rows);
            p->shape[2]=Slot32(prefix-start);
            if(engine==Engine::Ane) {
                op.tensor_sites=op.lanes;
                op.planes=p==&a;
            } else if(engine==Engine::Vector) op.vector_sites=op.lanes;
            prefix+=op.lanes;
        }
        if(engine==Engine::Ane) {ane.submit(a);return;}
        if(engine==Engine::Air) {air.submit(a);return;}
        auto* left=w.output.make<Size>(slices);
        for(auto* p=&a;p;) {
            auto* item=p;
            p=p->peer;
            const auto grain=std::max<Size>(1,hardware().l1/(4*sizeof(LiftSite)*16));
            Grid grid{item->x.sizes[0],0,0,grain,sizeof(LiftRun)};
            map_rows(w,item->slab(),item->x,{},grid,item->lower,[&a,left](Worker& r) {
                r.arrived(*left,[&a](Worker&){a.op.complete=true;a.publish();});
            });
        }
    }
    void flush(Worker& w) const {
        if(auto* tail=partial.exchange(nullptr)) dispatch(w,*tail);
    }
    // The ragged physical end is at most 15 sites short. A row owns
    // its ballot and cannot straddle planes. Cut the address range only.
    // Input and result storage, including every rank, is unchanged.
    Launch* plane(Worker& w,Launch* a) const {
        const Size total=a->count;
        auto* last=a->last;
        Launch* end=nullptr;
        Size prefix=0;
        for(auto* x=a;x && prefix<spatial;x=x->peer) {
            auto* rows=row<LiftRun>(x->slab(),x->x,0);
            const Size start=rows->first;
            if(x->op.lanes>spatial-prefix) {
                const Size limit=start+spatial-prefix;
                auto* split=std::upper_bound(rows,rows+x->x.sizes[0],limit,
                    [](Size k,const LiftRun& r){return k<r.first;})-1;
                if(split==rows) break;
                auto* tail=x->divide(split-rows,split->first-start);
                if(x==last) last=tail;
            }
            prefix+=x->op.lanes;
            end=x;
        }
        auto* rest=std::exchange(end->peer,nullptr);
        if(rest) {rest->count=total-prefix;rest->last=last;}
        a->count=prefix;
        dispatch(w,*a);
        return rest;
    }
    void lift(Worker& w,Launch& l) const {
        l.count=l.op.lanes;l.last=&l;
        auto* a=&l;
        while(a) {
            if(a->count>=spatial) {a=plane(w,a);continue;}
            Launch* empty=nullptr;
            if(partial.compare_exchange_strong(empty,a)) return;
            if(auto* b=partial.exchange(nullptr)) {
                b->last->peer=a;
                b->last=a->last;
                b->count+=a->count;
                a=b;
            }
        }
    }
    // The program accepts independent surfaces. A complete spatial
    // plane retains its destination through brief bursts of ready work.
    template<class F>
    Launch* packet(Worker& w,BufferView x,BufferView y,Operation op,F done) const {
        auto* item=w.output.make<Launch>();
        item->x=x;item->y=y;item->op=op;
        item->receive=w.defer(w.id,[item,done](Worker& q){
            auto result=item->result();
            if(!result.complete) extent_error<std::runtime_error>("AIR or ANE completion");
            done(q,result);
        });
        return item;
    }
    template<class F>
    void apply(Worker& w,BufferView x,BufferView y,Operation op,F done) const {
        auto* item=packet(w,x,y,op,done);
        if(op.segments.sizes[0]) {
            const auto& start=*row<ClockRow>(w.team->pages(),op.segments,0);
            item->shape[1]=Slot32(start.first+start.column);
        }
        if(op.kind==Kernel::Basis) {item->op.engine=Engine::Ane;ane.plane[op.origin].resident(*item);}
        else if(op.engine==Engine::Ane) prefix.submit(*item);
        else air.submit(*item);
    }
    // A contraction has one signature over views. Only its lowerings see
    // the execution resource. The consumer receives the same result view.
    template<class F,class Done>
    void lift_grid(Worker& w,BufferView x,Operation op,F f,Done done) {
        auto* item=packet(w,x,{},op,done);
        item->lower=f;
        if(ane.depth) lift(w,*item);
        else {item->count=op.lanes;dispatch(w,*item);}
    }
    static Grid row_grid(Size n,Size bytes,Size stride) {
        const auto per_row=std::max<Size>(ceil_div(bytes,n),stride);
        return {n,0,0,std::max<Size>(1,hardware().l1/4/per_row),per_row};
    }
    template<class F,class Done>
    void rows(Worker& w,BufferView x,BufferView y,Router::Route choice,
              Operation op,Grid grid,F f,Done done) {
        pool.launch(w,choice,[=](Worker& q,auto ready) {
            map_rows(q,q.team->pages(),x,y,grid,f,[=](Worker& lane) {
                auto result=op;
                result.engine=Engine::Vector;
                result.complete=true;
                ready(lane,result);
            });
        },[=,this](Worker& q,Engine e,auto ready) {
            auto submission=op;
            submission.engine=e;
            apply(q,x,y,submission,ready);
        },done);
    }
};

#if defined(__APPLE__) && defined(CCCTOK_DEVICE)
Devices& devices();
void resident(Pages&);
const void* mapped_pages(Pages&);
const void* bind(Worker&,BufferView,const void*);
std::shared_ptr<void> compile_table(std::span<const Slot16>,std::span<const Thirds>,std::span<const Arc>,
                    std::span<const Successors>,std::span<const Slot32>,std::span<const Slot32>,
                    std::span<const __int128>,Bytes,std::span<const Slot64> rep={});
#else
inline std::shared_ptr<void> compile_table(std::span<const Slot16>,std::span<const Thirds>,std::span<const Arc>,
                    std::span<const Successors>,std::span<const Slot32>,std::span<const Slot32>,
                    std::span<const __int128>,Bytes,std::span<const Slot64> ={}){return {};}
inline void resident(Pages&){}
inline const void* mapped_pages(Pages&){return nullptr;}
inline const void* bind(Worker&,BufferView,const void*) {return nullptr;}
inline Devices& devices() {static Devices d;return d;}
#endif
} // namespace cca::tiles
