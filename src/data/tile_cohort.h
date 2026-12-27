// A batch of ready rows with one operation and independent destinations.
// The order of physical rows has no bearing on any logical destination.
#pragma once
#include "tile_device.h"

namespace cca::tiles {
// External buffers need one allocation binding. Scalar literal inputs
// may share an executable page, which must never become a GPU buffer.
inline Port bind_port(Worker& w,mesh_tile view,const void* pointer) {
    if(view.slab_idx==source_slab && bytes(view)<=sizeof(mesh_tile)) {
        auto* arg=w.output.array<Byte>(bytes(view));
        copy_bytes(arg,static_cast<const Byte*>(pointer),bytes(view));
        view=borrow(w.team->pages(),arg,view.rows,view.cols,view.stride_c,
                    mesh_tile_dtype(view.dtype));
    }
    return {view,pointer,tiles::bind(w,view,pointer)};
}

// One queue per operation on the current producer. A ready list leaves
// at its physical footprint, on a binding change or at producer yield.
// An incomplete list is runnable even if no further input arrives.
template<class B,class Issue> void coalesce(Worker& w,Kernel kind,B item,Issue issue) {
    auto& slot=w.partial[unsigned(kind)];
    if(!slot) {
        slot=w.output.make<B>();
        w.at_yield([kind,issue](Worker& q) {
            auto* p=static_cast<B*>(std::exchange(q.partial[unsigned(kind)],nullptr));
            if(p->size) issue(q,*p);
        });
    }
    auto& b=*static_cast<B*>(slot);
    if(b.size && !b.compatible(item)) issue(w,std::exchange(b,item));
    else if(b.size) B::merge(b,item);
    else b=item;
    if(b.size && b.full()) issue(w,std::exchange(b,B{}));
}
struct RowPool {
    struct Part {
        mesh_tile x;
        Part* next;
        void* context;
        void (*complete)(Worker&,void*);
        Size columns=0;
    };
    struct Bundle {
        Size size,parts,rows,bytes,ops;
        Part *first,*last;
        Size columns=0;
        const Port* source=nullptr;
        bool full() const {return bytes>=hardware().share;}
        bool compatible(const Bundle& b) const {
            auto pitch=columns?devices().pool.columns:0;
            return source==b.source && (!pitch || (first->x.stride_r?columns+b.columns:20*(rows+b.rows))<=pitch);
        }
        static void merge(Bundle& a,Bundle& b) {
            a.size+=b.size;a.rows+=b.rows;a.parts+=b.parts;
            a.bytes+=b.bytes;a.ops+=b.ops;a.columns+=b.columns;
            a.last->next=b.first;
            a.last=b.last;
        }
    };
    Kernel kind;
    Launch::RowFn lower;
    Pack<Bundle> ready;
    void open(Kernel op,Size inputs,Size lane_bytes,Launch::RowFn f) {
        kind=op;lower=f;
        ready.remaining=inputs;
        ready.capacity=std::bit_floor(std::max<Size>(1,hardware().share/lane_bytes));
    }
    // A producer may refine its obligation into n independent panels.
    // This happens before any child can publish or release its view.
    void refine(Size n) {
        if(n>1) std::atomic_ref<Size>(ready.remaining).fetch_add(n-1,std::memory_order_relaxed);
    }
    static void release(Worker& w,Part* p) {
        while(p) {
            auto* part=p;p=p->next;
            part->complete(w,part->context);
        }
    }
    // The only temporary on an indirect issue is an endpoint ballot per
    // 64 rows and a displacement per contributor. Each workgroup reads
    // the original slab without copying its task, input or output rows.
    static const Byte* source(const Pages& s,mesh_tile y) {
        return y.rows?static_cast<const Byte*>(row<Port>(s,y,0)->pointer):s.data();
    }
    static void issue(Worker& w,Bundle b,Kernel kind,Launch::RowFn lower) {
        auto& pool=devices().pool;
        Demand op{kind,b.size,b.bytes,b.ops};
        op.columns=b.columns;
        if(kind==Kernel::Locate) {
            op.columns=20*b.rows;
            op.filled=b.columns;
        }
        pool.map(w,op,[b,f=lower](Worker& q,auto publish) {
            auto& slab=q.team->pages();
            const auto y=b.source?borrow(slab,b.source,1,1,sizeof(Port),TILE_U8):mesh_tile{};
            for(auto* p=b.first;p;p=p->next) {
                auto x=p->x;
                if(!x.stride_r) {f(slab,x,y);continue;}
                const auto n=x.rows;
                x.rows=1;
                for(Size j=0;j<n;++j) {
                    f(slab,x,y);
                    x.byte_off+=x.stride_r;
                    x.base_page=Slot32(x.byte_off/page_size);
                }
            }
            publish(q);
        },[b,k=kind](Worker& q,Engine e,auto publish) {
            auto& slab=q.team->pages();
            auto* tmp=q.output.make<Arena>();
            tmp->enter(q.output);
            const Size words=ceil_div(b.rows,64);
            auto* index=tmp->array<SpanIndex>(words);
            std::fill_n(index,words,SpanIndex{});
            const bool projected=e==Engine::Ane;
            const bool numbered=b.first->x.stride_r==0;
            const Size pitch=(numbered || projected)?2:1;
            auto* shifts=tmp->array<Slot64>(pitch*b.parts);
            Size base=0,at=0,columns=0;
            for(auto* p=b.first;p;p=p->next) {
                auto x=p->x;
                shifts[at++]=(x.byte_off>>3)-base*(x.stride_r>>3);
                if(pitch==2) shifts[at++]=numbered?base:columns;
                columns+=p->columns;
                base+=x.rows;
                index[(base-1)>>6].ends|=Slot64(1)<<((base-1)&63);
            }
            at=0;
            for(Size i=0;i<words;++i) {
                index[i].base=at;
                at+=std::popcount(index[i].ends);
            }
            auto x=borrow(slab,index,words,2,8,TILE_I64);
            auto y=borrow(slab,shifts,b.parts,pitch,8,TILE_I64);
            Operation work{k,nullptr,0,b.size};
            work.engine=e;work.rows=b.rows;
            work.columns=numbered?20*b.rows:b.columns;
            if(b.source)
                work.source=tmp->make<Port>(bind_port(q,b.source->view,b.source->pointer));
            devices().apply(q,x,y,work,[publish,tmp](Worker& r,const Operation&) {
                tmp->retire(r.output);
                publish(r);
            });
        },[first=b.first](Worker& q){release(q,first);});
    }
    // An irregular dependency graph need not know a future count of
    // operands. Combine just the currently ready descriptors. A flush
    // at the end of the ready stack also works for a singleton.
    template<class Done>
    static void offer(Worker& w,Kernel kind,Launch::RowFn lower,mesh_tile x,
                      Size lanes,Size bytes,Size ops,Done done,const Port* source=nullptr,Size columns=0) {
        auto* p=w.output.make<Part>(x,nullptr,w.output.make<Done>(done),[](Worker& q,void* p){
            auto publish=*static_cast<Done*>(p);
            publish(q);
        });
        p->columns=columns;
        Bundle item{lanes,1,Size(x.rows),bytes,ops,p,p,columns,source};
        coalesce(w,kind,item,[kind,lower](Worker& q,Bundle group){issue(q,group,kind,lower);});
    }
    template<class Done>
    void submit(Worker& w,Arena& home,mesh_tile x,Size lanes,Size bytes,Size ops,Done done,Size columns=0) {
        // Empty domains have no operation to lower, but they still
        // contribute their producer count to the finite ready frontier.
        Bundle empty{};
        Bundle* bundle=&empty;
        if(lanes) {
            auto* part=home.make<Part>(x,nullptr,home.make<Done>(done),[](Worker& q,void* p) {
                auto publish=*static_cast<Done*>(p);
                publish(q);
            });
            part->columns=columns;
            bundle=home.make<Bundle>(lanes,Size(1),Size(x.rows),bytes,ops,part,part,columns);
        }
        ready.push(w,*bundle,Bundle::merge,[this](Worker& q,Bundle& group) {
            if(group.size) issue(q,group,kind,lower);
        });
        if(!lanes) done(w);
    }
};
} // namespace cca::tiles
