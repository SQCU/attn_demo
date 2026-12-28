// Runtime bindings for the binary AIR archive. The driver submits already
// emitted functions. Only this translation unit imports the Apple APIs.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurface.h>
#import <objc/message.h>
#include <dlfcn.h>
#include <mesh-tile-sched.hpp>
#include <mutex>
#include <string>

#include "tile_device.h"
extern "C" const unsigned char ccctok_air[];
extern "C" const unsigned char ccctok_air_end[];

namespace cca::tiles {
namespace {
void require(bool ok,NSString* where,NSError* error=nil) {
    if(!ok) {
        std::string what=[where UTF8String];
        if(error) what+=" "+std::string([[error localizedDescription] UTF8String]);
        throw std::runtime_error(what);
    }
}

// One global residency set attached once to every queue before processing.
// Buffers are pinned at creation; commands never mutate or commit residency.
struct PinnedSet {
    id<MTLResidencySet> set=nil;
    std::mutex lock;
    void open(id<MTLDevice> d) {
        std::lock_guard guard(lock);
        if(set) return;
        NSError* error=nil;
        auto desc=[MTLResidencySetDescriptor new];
        desc.initialCapacity=64;
        set=[d newResidencySetWithDescriptor:desc error:&error];
        require(set!=nil,@"global residency",error);
        [set commit];
        [set requestResidency];
    }
    void add(id<MTLBuffer> m) {
        std::lock_guard guard(lock);
        [set addAllocation:m];
        [set commit];
        [set requestResidency];
    }
    void remove(id<MTLBuffer> m) {
        std::lock_guard guard(lock);
        if(set) {[set removeAllocation:m];[set commit];}
    }
};
inline std::shared_ptr<PinnedSet>& pinned_set() {
    static auto instance=std::make_shared<PinnedSet>();
    return instance;
}

struct Allocation {
    id<MTLBuffer> memory=nil;
    std::shared_ptr<PinnedSet> owner;
    void retain_pages() {
        if(owner) return;
        owner=pinned_set();
        owner->open(memory.device);
        owner->add(memory);
    }
    ~Allocation(){if(owner && memory) owner->remove(memory);}
    void attach(id<MTLBuffer> m) {
        require(m!=nil,@"shared tile storage");
        memory=m;
        retain_pages();
    }
    void borrow(id<MTLDevice> d,const void* address,Size n) {
        const auto ptr=uintptr_t(address),lo=ptr&~uintptr_t(vm_page_size-1);
        const Size size=align(ptr-lo+n,vm_page_size);
        attach([d newBufferWithBytesNoCopy:reinterpret_cast<void*>(lo) length:size
                  options:MTLResourceStorageModeShared deallocator:nil]);
    }
    MTLGPUAddress translate(const void* p) const {
        return memory.gpuAddress+uintptr_t(p)-uintptr_t(memory.contents);
    }
};
Allocation& mapping(id<MTLDevice> d,Pages& store) {
    auto* p=store.binding().load(std::memory_order_acquire);
    if(!p) {
        auto value=std::make_unique<Allocation>();
        value->borrow(d,store.data(),store.reserved());
        auto* offered=new Mapping{value.release(),[](void* ptr){delete static_cast<Allocation*>(ptr);}};
        if(store.binding().compare_exchange_strong(p,offered,std::memory_order_acq_rel)) p=offered;
        else delete offered;
    }
    return *static_cast<Allocation*>(p->buffer);
}
struct Book:Allocation {
    Size arcs,children,off,pool;
};
using Pipeline=id<MTLComputePipelineState>;
using Queue=id<MTL4CommandQueue>;
struct Archive {
    id<MTLDevice> device;
    Pipeline maps[Router::kinds],before[Router::kinds],after[Router::kinds];
#define CCC_TILE(...)
#define CCC_PHASE(field,...) Pipeline field;
#include "tile_program.def"
#undef CCC_PHASE
#undef CCC_TILE
    void open() {
        device=MTLCreateSystemDefaultDevice();
        require(device!=nil,@"AIR device");
        NSError* error=nil;
        auto data=dispatch_data_create(ccctok_air,size_t(ccctok_air_end-ccctok_air),
                  dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{});
        auto library=[device newLibraryWithData:data error:&error];
        require(library!=nil,@"Mesh AIR archive",error);
        auto pipeline=[&](NSString* name) {
            auto p=[device newComputePipelineStateWithFunction:[library newFunctionWithName:name]
                                                        error:&error];
            require(p && p.threadExecutionWidth==32,name,error);
            return p;
        };
#define CCC_TILE(op,tag,layout,contract,name,emit) maps[unsigned(Kernel::op)]=pipeline(@#name);
#define CCC_PHASE(field,name,emit) field=pipeline(@#name);
#define CCC_PROJECT(op,source,target,columns) before[unsigned(Kernel::op)]=source;after[unsigned(Kernel::op)]=target;
#include "tile_program.def"
#undef CCC_PHASE
#undef CCC_TILE
#undef CCC_PROJECT
    }
};

// Persistent command memory is bound once per in-flight stream.
struct Command {
    Queue queue;
    id<MTL4CommandAllocator> arena;
    id<MTL4CommandBuffer> command;
    id<MTL4ArgumentTable> args;
    id<MTL4ComputeCommandEncoder> enc;
    void open(id<MTLDevice> d,Queue q) {
        queue=q;
        auto& pin=pinned_set();
        pin->open(d);
        [queue addResidencySet:pin->set];
        command=[d newCommandBuffer];
        arena=[d newCommandAllocator];
        auto desc=[MTL4ArgumentTableDescriptor new];
        desc.maxBufferBindCount=13;
        NSError* error=nil;
        args=[d newArgumentTableWithDescriptor:desc error:&error];
        require(q && command && arena && args,@"AIR argument table",error);
    }
    Launch* pending=nullptr;
    void after(Launch& job) {
        job.consumer=pending;
        pending=&job;
    }
    void begin() {
        pending=nullptr;
        [arena reset];
        [command beginCommandBufferWithAllocator:arena];
        enc=[command computeCommandEncoder];
        [enc setArgumentTable:args];
    }
    void encode(Pipeline p,std::initializer_list<MTLGPUAddress> bindings,Size n) {
        NSUInteger i=0;
        for(auto address:bindings) [args setAddress:address atIndex:i++];
        launch(p,n);
    }
    void boundary() {
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                      visibilityOptions:MTL4VisibilityOptionDevice];
    }
    void launch(Pipeline next,Size n) {
        [enc setComputePipelineState:next];
        const NSUInteger tg=std::min<NSUInteger>(128,next.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
    }
    void end() {
        [enc endEncoding];
        enc=nil;
        [command endCommandBuffer];
    }
    void commit(MTL4CommitOptions* opts=nil) {
        id<MTL4CommandBuffer> list[1]={command};
        if(opts) [queue commit:list count:1 options:opts];
        else [queue commit:list count:1];
    }
};
struct Endpoint {
    Archive* library;
    Launch *current=nullptr,*last=nullptr;
    Stream* pipe;
    Command out;
    MTL4CommitFeedbackHandler finish;
    uint64_t since=0,issued=0;
    bool mixed=false;
    Size batch_cost(bool lanes,Size* count=nullptr) const {
        Size n=0,c=0;
        for(auto* p=current;;p=p->next) {
            ++c;
            n+=lanes?p->op.lanes:p->cost();
            if(p==last) break;
        }
        if(count) *count=c;
        return n;
    }
    void landed(bool ok,uint64_t ns) {
        const auto live=st_tile::now_ns()-issued;
        pipe->pool->handoff(Engine::Air,live,ns);
        pipe->active_ns+=live;
        pipe->gpu_ns+=ns;
        // A mixed GPU timestamp has no per-kernel decomposition. Learn
        // rates from homogeneous commands only, charging each one once.
        if(ok && !mixed)
            pipe->pool->observe(Engine::Air,current->op.kind,batch_cost(false),ns);
        if(mixed) {++pipe->mixed;pipe->mixed_ns+=ns;}
        pipe->complete(*current,*last,ok,mixed?0:ns);
    }
    // macOS 26 consumes feedback handlers from MTL4CommitOptions on commit;
    // build a fresh options instance per commit while reusing the block.
    void commit_with(Command& cmd,MTL4CommitFeedbackHandler handler) {
        @autoreleasepool {
            auto* opts=[MTL4CommitOptions new];
            [opts addFeedbackHandler:handler];
            cmd.commit(opts);
        }
    }
    void commit_output(){commit_with(out,finish);}
    void submit_commands(){issued=st_tile::now_ns();commit_output();}
    template<class T>
    void open(Archive& a,Queue queue,Stream& stream,T* op) {
        library=&a;pipe=&stream;
        out.open(a.device,queue);
        auto* self=op;
        finish=^(id<MTL4CommitFeedback> info) {
            auto elapsed=info.GPUEndTime-info.GPUStartTime;
            uint64_t ns=self->since?st_tile::now_ns()-self->since:
                        uint64_t(elapsed>0?elapsed*1e9:0);
            if(self->since) self->current->op.scatter_ns=uint64_t(elapsed>0?elapsed*1e9:0);
            if(info.error) NSLog(@"AIR dispatch %@",info.error);
            self->landed(!info.error,ns);
        };
        stream.state=op;
        stream.issue=[](Stream& s,Launch& l)->bool {
            auto& t=*static_cast<T*>(s.state);
            t.current=t.last=&l;
            t.submit();
            return false;
        };
    }
    template<class T> static void encode(T& t) {
        @autoreleasepool {
            t.since=0;
            try {
                auto& m=mapping(t.library->device,t.current->slab());
                t.record(m);
                t.submit_commands();
            } catch(...) {
                t.pipe->complete(*t.current,*t.last,false,0);
            }
        }
    }
    void submit() {encode(*this);}
    void record(Allocation& first) {
        // A submission owns a detached list. Independent kernel kinds
        // can share the encoder since each owns disjoint output views.
        // Drain any ready arrivals that landed while encoding into the same
        // command buffer (zero wait, zero extra commit, higher ops/cmd).
        mixed=false;
        out.begin();
        ++pipe->commands;
        Size encoded=0;
        for(;;) {
            auto& slab=last==current?first:mapping(library->device,last->slab());
            lower(*last,slab);
            ++pipe->operations;
            ++encoded;
            auto* next=last->next;
            if(!next && pipe->batch && encoded<128 && pipe->ready->head.load(std::memory_order_acquire))
                next=last->next=pipe->ready->take();
            if(!next) break;
            mixed|=next->op.kind!=current->op.kind;
            last=next;
        }
        subsequent(first,out);
        out.end();
    }
    // All producers at a given depth see disjoint views. Emit them
    // together before exposing their results to the next depth. Both
    // direct dispatches and the input side of a tensor use this walk.
    // Borrow the original argument list in a singleton command.
    void subsequent(Allocation& first,Command& cb,Allocation* plane=nullptr) {
        for(unsigned depth=1;cb.pending;++depth) {
            std::atomic_ref<Size>(pipe->boundaries).fetch_add(1,std::memory_order_relaxed);
            cb.boundary();
            for(auto* p=std::exchange(cb.pending,nullptr);p;) {
                auto& l=*p;
                p=l.consumer;
                std::atomic_ref<Size>(pipe->edges).fetch_add(1,std::memory_order_relaxed);
                auto& slab=&l==current?first:mapping(library->device,l.slab());
                if(signature(l.op.kind).layout==GeometryABI::Dictionary) {
                    dictionary(l,slab,cb,plane,true,depth);
                } else {
                    auto fn=plane?library->before[unsigned(l.op.kind)]:
                        l.op.kind==Kernel::Settle?library->word_order:library->ordinal;
                    auto n=l.op.rows*32;
                    if(current==last && (!plane || l.op.kind!=Kernel::Settle)) {cb.launch(fn,n);continue;}
                    auto base=slab.memory.gpuAddress;
                    if(plane) cb.encode(fn,{base+l.x.offset,base+l.y.offset,base,
                                           slab.translate(l.shape),plane->memory.gpuAddress+2*l.op.origin},n);
                    else cb.encode(fn,{base+l.x.offset,base+l.y.offset,base},n);
                }
            }
        }
    }
    static MTLGPUAddress address(Allocation& page,BufferView x,const void* remote,const void* mapping) {
        if(!x.base) return page.memory.gpuAddress+x.offset;
        return static_cast<const Allocation*>(mapping)->translate(remote);
    }
    // The driver snapshots argument bindings at each dispatch. A plane
    // may cover many page sets, with a different base and origin each.
    // The only shared coordinate is a range of independent tensor columns.
    void planes(Launch& l,Allocation& slab,Command& cb,Allocation* plane,bool gather) {
        auto enc=cb.enc;
        for(auto* q=&l;q;q=q->peer) {
            if(gather && !q->op.tensor_sites) continue;
            auto& here=q==&l?slab:mapping(library->device,q->slab());
            auto base=here.memory.gpuAddress;
            [cb.args setAddress:base+q->x.offset atIndex:0];
            [cb.args setAddress:here.translate(q->shape) atIndex:1];
            [cb.args setAddress:plane?plane->memory.gpuAddress:base atIndex:2];
            [cb.args setAddress:base atIndex:3];
            auto run=[&](Pipeline kernel,Size rows) {
                if(!rows) return;
                [enc setComputePipelineState:kernel];
                [enc dispatchThreads:MTLSizeMake(rows*16,1,1)
                       threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            };
            if(gather) run(library->gather,std::min(Size(q->x.sizes[0]),q->op.tensor_sites));
            else {
                run(library->isolated,q->op.isolated_rows);
                run(library->maps[unsigned(Kernel::Lift)],Size(q->x.sizes[0])-q->op.isolated_rows);
            }
        }
    }
    void word(Launch& l,Allocation& slab,Command& cb) {
        auto& p=*l.op.source;
        auto& b=*static_cast<const Book*>(p.dictionary);
        const auto base=slab.memory.gpuAddress,lut=b.memory.gpuAddress;
        auto src=address(slab,p.view,p.pointer,p.allocation);
        cb.encode(library->maps[unsigned(l.op.kind)],{base+l.x.offset,base+l.y.offset,base,
                  src,lut,lut+b.arcs,lut+b.children,lut+b.off},l.op.rows*32);
        cb.after(l);
    }
    void dispatch_abi(Launch& l,Allocation& slab,Command& cb,Allocation* plane,
                      bool gather,Size pitch) {
        const auto layout=signature(l.op.kind).layout;
        const auto k=unsigned(l.op.kind);
        auto base=slab.memory.gpuAddress;
        if(layout==GeometryABI::Dictionary) return dictionary(l,slab,cb,plane,!plane || gather);
        if(layout==GeometryABI::Spatial || (plane && signature(l.op.kind).contract==Contract::Haar))
            return planes(l,slab,cb,plane,gather);
        if(plane) l.shape[0]=Slot32(pitch);
        const auto body=plane?(gather?library->before[k]:library->after[k]):library->maps[k];
        const auto surf=plane?plane->memory.gpuAddress+2*l.op.origin:0;
        switch(layout) {
        case GeometryABI::Arrays: {
            const auto& a=*l.op.arrays;
            auto port=[&](unsigned i) {
                const auto& b=a.port[i];
                return address(slab,b.view,b.pointer,b.allocation);
            };
            if(plane)
                cb.encode(body,{slab.translate(a.shape),port(0),port(1),port(2),
                          port(3),port(4),port(5),port(6),surf},l.op.rows);
            else
                cb.encode(body,{slab.translate(a.shape),port(0),port(1),port(2),
                          port(3),port(4),port(5),port(6)},l.op.rows);
            return;
        }
        case GeometryABI::BorrowedRows: {
            const auto* p=l.op.source;
            const auto source=p?address(slab,p->view,p->pointer,p->allocation):base;
            if(plane)
                cb.encode(body,{base+l.x.offset,base+l.y.offset,base,
                          slab.translate(l.shape),surf,source},l.op.rows*32);
            else
                cb.encode(body,{base+l.x.offset,base+l.y.offset,base,source},l.op.rows*32);
            return;
        }
        case GeometryABI::Paths:
            if((!plane || gather) && l.op.kind==Kernel::Settle) return word(l,slab,cb);
            if(plane) {
                const bool pair=gather;
                cb.encode(pair?library->maps[k]:body,
                          {base+l.x.offset,base+l.y.offset,base,slab.translate(l.shape),surf},
                          l.op.rows*32);
                if(pair) cb.after(l);
            } else {
                cb.encode(body,{base+l.x.offset,base+l.y.offset,base},l.op.rows*32);
                cb.after(l);
            }
            return;
        case GeometryABI::Rows16:
        case GeometryABI::Ranks32:
        case GeometryABI::Ranks16: {
            const auto a=(layout==GeometryABI::Rows16 && plane && gather)?l.op.segments:l.x;
            const Size lanes=layout==GeometryABI::Rows16?Size(a.sizes[0])*16:
                             l.op.rows*(layout==GeometryABI::Ranks32?32:16);
            if(plane)
                cb.encode(body,{base+a.offset,base+l.y.offset,base,
                          slab.translate(l.shape),surf},lanes);
            else
                cb.encode(body,{base+l.x.offset,base+l.y.offset,base},lanes);
            return;
        }
        case GeometryABI::Probe: {
            auto* shape=l.shape;
            shape[0]=l.x.sizes[0]-1;shape[1]=Slot32(l.op.lanes/l.x.sizes[0]);
            cb.encode(body,{base+l.x.offset,base+l.op.origin,
                      slab.translate(shape),base+l.y.offset},l.x.sizes[0]);
            return;
        }
        default: return;
        }
    }
    void lower(Launch& l,Allocation& slab) {dispatch_abi(l,slab,out,nullptr,false,0);}
    void dictionary(Launch& l,Allocation& slab,Command& cb,Allocation* plane=nullptr,
                    bool gather=true,unsigned depth=0) {
        auto& batch=*l.op.dictionary;
        auto op=l.op.kind;
        const bool match=op==Kernel::Match,measure=op==Kernel::Measure;
        Pipeline body=library->maps[unsigned(op)];
        if(match && !gather) body=library->coverage_out;
        if(measure && plane) body=gather?library->width_in:library->width_out;
        if(plane && op==Kernel::Select) body=gather?library->start_in:library->start_out;
        if(plane && op==Kernel::Expand) body=gather?library->size_in:library->size_out;
        Size n=(gather || (!match && !measure))?batch.threads:batch.blocks;
        if(gather && match) {
            if(depth<2) cb.after(l);
            if(depth==1) body=library->cover;
            if(depth==2) {body=plane?library->coverage_in:library->coverage;n=batch.blocks;}
        }
        if(measure && !plane) {
            if(!depth) cb.after(l);
            else {body=library->rank;n=batch.blocks;}
        }
        if(depth && current==last) {cb.launch(body,n);return;}
        auto& g=*batch.first;
        auto& b=*static_cast<const Book*>(g.table);
        const auto lut=b.memory.gpuAddress,base=slab.memory.gpuAddress;
        auto ref=[&](const void* p){return p?slab.translate(p):base;};
        auto src=base,dst=base,ranks=base;
        if(!batch.resident) {
            auto& v=*g.views;
            if(v.x.base) src=address(slab,v.x,g.source,v.source);
            if(v.y.base) dst=address(slab,v.y,g.dst,v.destination);
            if(v.ranks) ranks=address(slab,v.rank_view,g.offsets,v.ranks);
        }
        cb.encode(body,{ref(batch.shapes),src,ref(batch.rows),ref(batch.groups),lut,lut+b.arcs,
            lut+b.children,base,ranks,lut+b.off,lut+b.pool,dst,plane?plane->memory.gpuAddress+2*l.op.origin:base},
            n);
    }
};

// Multi-slot hardware command-buffer ring per MTL4CommandQueue: eliminates
// userspace MTL4CommitFeedbackHandler round-trip stalls while coalescing
// concurrent arrivals into batched multi-dispatch command buffers.
struct RingEndpoint : Endpoint {
    static constexpr unsigned kRing=8;
    struct Slot {
        Command cmd;
        MTL4CommitFeedbackHandler done;
        std::atomic<bool> in_use{false};
        Launch *first=nullptr,*last=nullptr;
        uint64_t issued=0;
        bool mixed=false;
        Size cost_lanes=0;
        Kernel kind=Kernel::Count;
    } ring[kRing];
    unsigned depth=2;
    unsigned head=0;

    bool has_free_slot() const {
        for(unsigned s=0;s<depth;++s)
            if(!ring[(head+s)%depth].in_use.load(std::memory_order_acquire)) return true;
        return false;
    }
    unsigned acquire_slot() {
        for(unsigned s=0;s<depth;++s) {
            const unsigned idx=(head+s)%depth;
            bool expected=false;
            if(!ring[idx].in_use.load(std::memory_order_relaxed) &&
               ring[idx].in_use.compare_exchange_strong(expected,true,std::memory_order_acq_rel)) {
                head=(idx+1)%depth;
                return idx;
            }
        }
        return depth;
    }

    void open_ring(Archive& a,Queue queue,Stream& stream,unsigned ring_depth) {
        library=&a;pipe=&stream;
        depth=std::clamp(ring_depth,1u,kRing);
        for(unsigned s=0;s<depth;++s) {
            auto* sl=&ring[s];
            sl->cmd.open(a.device,queue);
            auto* self=this;
            sl->done=^(id<MTL4CommitFeedback> info) {
                auto elapsed=info.GPUEndTime-info.GPUStartTime;
                uint64_t ns=uint64_t(elapsed>0?elapsed*1e9:0);
                if(info.error) NSLog(@"AIR dispatch %@",info.error);
                const auto live=st_tile::now_ns()-sl->issued;
                self->pipe->pool->handoff(Engine::Air,live,ns);
                std::atomic_ref<uint64_t>(self->pipe->active_ns).fetch_add(live,std::memory_order_relaxed);
                std::atomic_ref<uint64_t>(self->pipe->gpu_ns).fetch_add(ns,std::memory_order_relaxed);
                if(!info.error && !sl->mixed)
                    self->pipe->pool->observe(Engine::Air,sl->kind,sl->cost_lanes,ns);
                if(sl->mixed) {
                    std::atomic_ref<Size>(self->pipe->mixed).fetch_add(1,std::memory_order_relaxed);
                    std::atomic_ref<uint64_t>(self->pipe->mixed_ns).fetch_add(ns,std::memory_order_relaxed);
                }
                auto* f=sl->first;auto* l=sl->last;
                const bool ok=!info.error,mx=sl->mixed;
                sl->in_use.store(false,std::memory_order_seq_cst);
                self->pipe->publish_ring(*f,*l,ok,mx?0:ns);
            };
        }
        stream.state=this;
        stream.can_issue=[](Stream& s) {
            return static_cast<RingEndpoint*>(s.state)->has_free_slot();
        };
        stream.issue=[](Stream& s,Launch& l)->bool {
            auto& t=*static_cast<RingEndpoint*>(s.state);
            const unsigned idx=t.acquire_slot();
            if(idx>=t.depth) {
                // Return the detached list to ready and let completion wake a free stream.
                Launch* p=&l;
                while(p) {auto* nxt=p->next;s.ready->put(*p);p=nxt;}
                return true;
            }
            t.current=t.last=&l;
            t.submit_slot(idx);
            return true;
        };
    }
    void submit_slot(unsigned idx) {
        @autoreleasepool {
            auto& sl=ring[idx];
            try {
                auto& first_map=mapping(library->device,current->slab());
                mixed=false;
                sl.cmd.begin();
                std::atomic_ref<Size>(pipe->commands).fetch_add(1,std::memory_order_relaxed);
                Size encoded=0;
                for(;;) {
                    auto& slab=last==current?first_map:mapping(library->device,last->slab());
                    dispatch_abi(*last,slab,sl.cmd,nullptr,false,0);
                    std::atomic_ref<Size>(pipe->operations).fetch_add(1,std::memory_order_relaxed);
                    ++encoded;
                    auto* next=last->next;
                    if(!next && pipe->batch && encoded<256 && pipe->ready->head.load(std::memory_order_acquire))
                        next=last->next=pipe->ready->take();
                    if(!next) break;
                    mixed|=next->op.kind!=current->op.kind;
                    last=next;
                }
                subsequent(first_map,sl.cmd);
                sl.cmd.end();
                sl.first=current;sl.last=last;
                sl.mixed=mixed;sl.kind=current->op.kind;
                sl.cost_lanes=mixed?0:batch_cost(false);
                sl.issued=st_tile::now_ns();
                commit_with(sl.cmd,sl.done);
            } catch(...) {
                auto* f=current;auto* l=last;
                sl.in_use.store(false,std::memory_order_seq_cst);
                pipe->publish_ring(*f,*l,false,0);
            }
        }
    }
};

template<class Result=id,class... A>
Result message(id object,const char* selector,A... args) {
    return reinterpret_cast<Result(*)(id,SEL,A...)>(objc_msgSend)
        (object,sel_registerName(selector),args...);
}

// Shared ANE MIL model handle; all requests dispatch async FW-to-FW directly.
struct Program {
    static constexpr unsigned slots=4;
    st_ane::StAneStreamLane model;
};

struct Transform:Endpoint {
    Program* program;
    unsigned slot;
    Size pitch;
    st_tile::StTileRing ring;
    st_ane::StAneSurfaceBank result;
    Command in;
    MTL4CommitFeedbackHandler in_finish;
    double in_end_s=0,out_start_s=0;
    Allocation x,y;
    id mapping_request,produced,consumed,request;
    uint64_t elapsed=0;
    NSDictionary* policy;
    NSArray *input,*output,*index;
    Class wait_cls,signal_cls,bundle_cls,request_cls;
    std::atomic<unsigned> finished{0};
    std::atomic<uint64_t> awaiting{0};
    uint64_t seq=0,submitted=0;
    void bind(Archive& a,Stream& stream,Program& p,unsigned i,Size cells) {
        program=&p;slot=i;pitch=2*cells;
        auto& lane=p.model;
        auto d=a.device;
        auto q=[d newMTL4CommandQueue];
        open(a,q,stream,this);
        in.open(d,q);
        auto* self=this;
        in_finish=^(id<MTL4CommitFeedback> info) {
            auto dt=info.GPUEndTime-info.GPUStartTime;
            self->current->op.gather_ns=uint64_t(dt>0?dt*1e9:0);
            self->in_end_s=info.GPUEndTime;
            if(info.error) NSLog(@"AIR gather dispatch %@",info.error);
            self->arrive(4,!info.error);
        };
        finish=^(id<MTL4CommitFeedback> info) {
            auto dt=info.GPUEndTime-info.GPUStartTime;
            self->current->op.scatter_ns=uint64_t(dt>0?dt*1e9:0);
            self->out_start_s=info.GPUStartTime;
            uint64_t ns=self->since?st_tile::now_ns()-self->since:uint64_t(dt>0?dt*1e9:0);
            if(info.error) NSLog(@"AIR scatter dispatch %@",info.error);
            self->landed(!info.error,ns);
        };
        Size n=cells*2*16*sizeof(_Float16);
        require(ring.init(d,1,n)&&result.init(d,1,n),@"ANE surface pair");
        auto& source=ring.slot_for(1);
        auto& dest=result.slots.front();
        x.attach(source.mtl_buf);y.attach(dest.mtl_buf);
        input=@[source.ane_obj];output=@[dest.ane_obj];index=@[@0];
        produced=message(ring.produced_ev,"IOSurfaceSharedEvent");
        consumed=message(ring.consumed_ev,"IOSurfaceSharedEvent");
        wait_cls=NSClassFromString(@"_ANESharedWaitEvent");
        signal_cls=NSClassFromString(@"_ANESharedSignalEvent");
        bundle_cls=NSClassFromString(@"_ANESharedEvents");
        request_cls=NSClassFromString(@"_ANERequest");
        require(produced && consumed && wait_cls && signal_cls && bundle_cls && request_cls,
                @"ANE FW-to-FW shared event bridge");
        policy=@{lane.kDisFence:@YES,lane.kFW2FW:@YES};
        mapping_request=lane.create_request(source.ane_obj,dest.ane_obj);
        require(lane.premap_request(mapping_request),@"ANE DART mappings");
    }
    ~Transform(){if(mapping_request) program->model.unmap_request(mapping_request);}
    void submit(){
        if(current->op.kind!=Kernel::Basis) {encode(*this);return;}
        // A standalone measurement reuses a completed, fully occupied
        // input surface. No gather or output reader on this command.
        @autoreleasepool {
            ++seq;since=st_tile::now_ns();
            in_end_s=out_start_s=0;
            finished.store(0,std::memory_order_relaxed);
            prepare_request(false);
            if(enqueue_fw()) arrive(1|4,true);
        }
    }
    void submit_commands() {
        // Hostless GPU -> ANE -> GPU firmware-to-firmware chain via native
        // MTLSharedEvent / IOSurfaceSharedEvent. All three legs are queued
        // back-to-back with zero CPU wait or GCD hop between them.
        since=st_tile::now_ns();
        in_end_s=out_start_s=0;
        finished.store(0,std::memory_order_relaxed);
        commit_with(in,in_finish);
        [in.queue signalEvent:ring.produced_ev value:seq];
        if(!enqueue_fw()) {arrive(1|2,false);return;}
        [out.queue waitForEvent:ring.consumed_ev value:seq];
        commit_output();
    }
    // ANE completion callback and GPU in/out feedback may race; release
    // the surface only after all three arrive (or immediately on Basis).
    void arrive(unsigned event,bool ok) {
        auto mask=event|(ok?0u:8u);
        auto prior=finished.fetch_or(mask,std::memory_order_acq_rel);
        if(((prior|event)&7u)!=7u || ((prior&event)&7u)==(event&7u)) return;
        finished.store(0,std::memory_order_relaxed);
        auto& op=current->op;
        if(in_end_s>0 && out_start_s>=in_end_s)
            op.reply_ns=uint64_t((out_start_s-in_end_s)*1e9);
        const auto service=op.gather_ns+op.reply_ns+op.scatter_ns;
        pipe->pool->handoff(Engine::Ane,elapsed,service);
        if(triangular(signature(op.kind).contract)) {
            Size n=0;
            const Size lanes=batch_cost(true,&n);
            pipe->pool->contracted(n,mixed);
            if(!mixed) pipe->pool->observe(Engine::Ane,op.kind,lanes,service);
        }
        pipe->complete(*current,*last,ok && !(prior&8u),elapsed);
    }
    void landed(bool ok,uint64_t ns) {elapsed=ns;arrive(1,ok);}
    // A failed submission and its asynchronous answer can refer to
    // the same request. Exactly one of them owns the result continuation.
    void answer(uint64_t epoch,bool ok,NSError* error) {
        if(!awaiting.compare_exchange_strong(epoch,0,std::memory_order_acq_rel)) return;
        const auto now=st_tile::now_ns();
        current->op.reply_ns=now-submitted;
        if(!ok) NSLog(@"ANE contraction %@",error);
        if(current->op.kind==Kernel::Basis) elapsed=now-since;
        arrive(2,ok);
    }
    void prepare_request(bool wait_gpu=true) {
        id sk=message(signal_cls,"signalEventWithValue:symbolIndex:eventType:sharedEvent:",
                        seq,uint32_t(0),int64_t(0),consumed);
        NSArray* waits=@[];
        if(wait_gpu) {
            id wk=message(wait_cls,"waitEventWithValue:sharedEvent:",seq,produced);
            waits=@[wk];
        }
        id events=message(bundle_cls,"sharedEventsWithSignalEvents:waitEvents:",@[sk],waits);
        request=message(request_cls,
             "requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:",
             input,index,output,index,nil,nil,@0,events);
        auto* self=this;
        const auto epoch=seq;
        message<void>(request,"setCompletionHandler:",^(BOOL ok,NSError* error){
            self->answer(epoch,ok,error);
        });
    }
    bool enqueue_fw() {
        auto& lane=program->model;
        NSError* error=nil;
        submitted=st_tile::now_ns();
        current->op.ready_ns=submitted-since;
        current->op.queue_ns=0;
        awaiting.store(seq,std::memory_order_release);
        const auto ok=message<BOOL>(lane.in_mem_model,
              "evaluateWithQoS:options:request:error:",
              21u,policy,request,&error);
        current->op.submit_ns=st_tile::now_ns()-submitted;
        request=nil;
        if(!ok || error) {
            if(!awaiting.compare_exchange_strong(seq,0,std::memory_order_acq_rel)) return true;
            NSLog(@"ANE FW-to-FW dispatch %@",error);
            elapsed=st_tile::now_ns()-since;
            if(current->op.kind==Kernel::Basis)
                pipe->complete(*current,*last,false,elapsed);
            return false;
        }
        return true;
    }
    void project(Launch& l,Allocation& slab,Command& cb,Allocation& plane,bool gather) {
        dispatch_abi(l,slab,cb,&plane,gather,pitch);
    }
    void record(Allocation& slab) {
        // One gather, one contraction and one scatter for the complete
        // ready union. The plane is strided by pitch, each view is bound
        // at its own column origin. No intermediate repacking or copy.
        mixed=false;
        in.begin();
        out.begin();
        for(;;) {
            auto& here=last==current?slab:mapping(library->device,last->slab());
            project(*last,here,in,x,true);
            project(*last,here,out,y,false);
            auto* next=last->next;
            if(!next) break;
            mixed|=next->op.kind!=current->op.kind;
            last=next;
        }
        subsequent(slab,in,&x);
        in.end();
        ++seq;
        pipe->resident_input=strided(uintptr_t(x.memory.contents),0,16,pitch,2*pitch,2);
        prepare_request(true);
        out.end();
    }
};

// H tensor O is the 16 by 16 linear part of the spatial lift. Each
// intermediate is a sum of at most eight signed bytes, bounded by 2040.
void load_basis(st_ane::StAneStreamLane& lane,Size spatial,Size ordinal,Kernel kind) {
    // Both endpoints remain consecutive. Splitting the physical plane
    // into aligned rows changes no index and keeps each row within the
    // supported convolution width as the number of sites grows.
    const Size cols=std::min(2*spatial,std::bit_floor(std::max<Size>(32,
                      option("CCCTOK_ANE_COLUMNS",hardware().l1/(16*8)))));
    const Size rows=2*spatial/cols;
    auto program=[NSString stringWithFormat:
      @"program(1.3)\n"
       "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}})]\n"
       "{\n"
       "  func main<ios18>(tensor<fp16, [1, 16, %zu, %zu]> x) {\n"
       "    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
       "    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1, 1])];\n"
       "    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n"
       "    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
       "    tensor<fp16, [16, 16, 1, 1]> w = const()[name=string(\"w\"), val=tensor<fp16, [16, 16, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/c%zu.bin\"), offset=uint64(64)))];\n"
       "    tensor<fp16, [1, 16, %zu, %zu]> y = conv(dilations=st, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w, x=x)[name=string(\"contract\")];\n"
       "  } -> (y);\n}\n",rows,cols,ordinal,rows,cols];
    auto text=[program dataUsingEncoding:NSUTF8StringEncoding];
    _Float16 matrix[256];
    for(unsigned i=0;i<256;++i)
        matrix[i]=triangular(signature(kind).contract)?(i/16>=i%16):lift_entry(i/16,i%16);
    Byte blob[128+sizeof(matrix)]{};
    blob[0]=1;blob[4]=2;blob[64]=0xef;blob[65]=0xbe;blob[66]=0xad;blob[67]=0xde;blob[68]=1;
    const uint64_t length=sizeof(matrix);
    std::memcpy(blob+72,&length,sizeof(length));blob[80]=128;
    std::memcpy(blob+128,matrix,sizeof(matrix));
    auto coefficients=[NSData dataWithBytes:blob length:sizeof(blob)];
    auto path=[NSString stringWithFormat:@"@model_path/weights/c%zu.bin",ordinal];
    auto weights=@{path:@{@"offset":@0,@"data":coefficients}};
    require(lane.load_mil(text,weights,-1,false),@"ANE field basis");
}

struct Machine {
    Devices product;
    Archive archive;
    std::unique_ptr<Stream[]> engines;
    std::unique_ptr<RingEndpoint[]> dispatch;
    std::unique_ptr<Program[]> models;
    std::unique_ptr<Transform[]> surfaces;
    Machine() {
        @autoreleasepool {
            archive.open();
            const auto hw=st_tile::HwProfile::probe();
            const Size lanes=std::max<Size>(1,hw.num_anes);
            const Size programs=option("CCCTOK_ANE_PROGRAMS",2*lanes),depth=Program::slots*programs;
            const Size slots=option("CCCTOK_AIR_STREAMS",8);
            const unsigned ring_depth=unsigned(option("CCCTOK_AIR_RING",3));
            // Right-size spatial and prefix IOSurfaces to SLC/SRAM-resident
            // tiles (16,384 sites = 2 MiB; 16,384 columns = 1 MiB) decoupled
            // from CCCTOK_AIR_STRIP_BYTES so ANE stays continuously active.
            const Size spatial=std::bit_floor(std::max<Size>(16,
                option("CCCTOK_ANE_SITES",Size(16384))));
            const Size columns=std::bit_ceil(std::max<Size>(32,
                option("CCCTOK_PREFIX_COLUMNS",Size(16384))));
            const Size total=depth+Program::slots;
            engines.reset(new Stream[slots+total]);
            dispatch.reset(new RingEndpoint[slots]);
            product.air.open(engines.get(),slots,true);
            product.ane.open(engines.get()+slots,depth,false);
            product.prefix.open(engines.get()+slots+depth,Program::slots,false,columns);
            product.spatial=spatial;
            product.pool.configure(option("CCCTOK_AIR_SLOTS",32),depth,Program::slots,columns);
            for(Size i=0;i<slots+total;++i) engines[i].pool=&product.pool;
            auto d=archive.device;
            for(Size i=0;i<slots;++i)
                dispatch[i].open_ring(archive,[d newMTL4CommandQueue],engines[i],ring_depth);
            models.reset(new Program[programs+1]);
            surfaces.reset(new Transform[total]);
            for(Size i=0;i<programs;++i) load_basis(models[i].model,spatial,i,Kernel::Lift);
            for(Size i=0;i<depth;++i)
                surfaces[i].bind(archive,product.ane.plane[i],models[i%programs],unsigned(i/programs),spatial);
            load_basis(models[programs].model,columns/2,programs,Kernel::Measure);
            for(Size i=0;i<Program::slots;++i)
                surfaces[depth+i].bind(archive,product.prefix.plane[i],models[programs],unsigned(i),columns/2);
        }
    }
};
} // namespace

static Machine& machine(){static Machine instance;return instance;}
Devices& devices(){return machine().product;}
void resident(Pages& pages) {
    @autoreleasepool {mapping(machine().archive.device,pages).retain_pages();}
}
const void* mapped_pages(Pages& pages) {
    @autoreleasepool {return &mapping(machine().archive.device,pages);}
}
const void* bind(Worker& w,BufferView x,const void* src) {
    if(!x.base) return nullptr;
    @autoreleasepool {
        auto d=machine().archive.device;
        if(auto* p=w.destination.backing();p && byte_offset(*p,src)<p->reserved()) return &mapping(d,*p);
        auto* a=w.import_view<Allocation>();
        a->borrow(d,src,bytes(x));
        return a;
    }
}
std::shared_ptr<void> compile_table(std::span<const Slot16> pairs,std::span<const Thirds> thirds,
                                    std::span<const Arc> arcs,
                                    std::span<const Successors> children,
                                    std::span<const Slot32> off,std::span<const Slot32> priority,
                                    std::span<const __int128> credit,Bytes pool,
                                    std::span<const Slot64> rep) {
    @autoreleasepool {
        auto d=machine().archive.device;
        auto b=std::make_shared<Book>();
        b->arcs=pairs.size_bytes()+thirds.size_bytes();
        b->children=align(b->arcs+arcs.size_bytes(),16);
        b->off=align(b->children+children.size_bytes(),16);
        const auto scores=align(b->off+off.size_bytes()+priority.size_bytes(),16);
        const auto reps=scores+credit.size_bytes();
        b->pool=reps+rep.size_bytes();
        b->attach([d newBufferWithLength:b->pool+pool.size_bytes() options:MTLResourceStorageModeShared]);
        b->retain_pages();
        auto* p=static_cast<Byte*>(b->memory.contents);
        std::memcpy(p,pairs.data(),pairs.size_bytes());
        if(!thirds.empty()) std::memcpy(p+pairs.size_bytes(),thirds.data(),thirds.size_bytes());
        std::memcpy(p+b->arcs,arcs.data(),arcs.size_bytes());
        std::memcpy(p+b->children,children.data(),children.size_bytes());
        std::memcpy(p+b->off,off.data(),off.size_bytes());
        std::memcpy(p+b->off+off.size_bytes(),priority.data(),priority.size_bytes());
        std::memcpy(p+scores,credit.data(),credit.size_bytes());
        if(!rep.empty()) std::memcpy(p+reps,rep.data(),rep.size_bytes());
        std::memcpy(p+b->pool,pool.data(),pool.size_bytes());
        return b;
    }
}
} // namespace cca::tiles
