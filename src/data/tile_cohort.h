// A batch of ready rows with one operation and independent destinations.
// The order of physical rows has no bearing on any logical destination.
#pragma once
#include "tile_device.h"

namespace cca::tiles {
struct RowPool {
    struct Part {
        mesh_tile x;
        Part* next;
        void* context;
        void (*complete)(Worker&,void*);
    };
    struct Bundle {
        Size size,parts,rows,bytes,ops;
        Part *first,*last;
        static void merge(Bundle& a,Bundle& b) {
            a.size+=b.size;a.rows+=b.rows;a.parts+=b.parts;
            a.bytes+=b.bytes;a.ops+=b.ops;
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
    void issue(Worker& w,Bundle b) const {
        auto& pool=devices().pool;
        const Demand op{kind,b.size,b.bytes,b.ops};
        pool.map(w,op,[b,f=lower](Worker& q,auto publish) {
            auto& slab=q.team->pages();
            for(auto* p=b.first;p;p=p->next) {
                auto x=p->x;
                const auto n=x.rows;
                x.rows=1;
                for(Size j=0;j<n;++j) {
                    f(slab,x,{});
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
            auto* shifts=tmp->array<Slot64>(b.parts);
            Size base=0,at=0;
            for(auto* p=b.first;p;p=p->next) {
                auto x=p->x;
                shifts[at++]=(x.byte_off>>3)-base*(x.stride_r>>3);
                base+=x.rows;
                index[(base-1)>>6].ends|=Slot64(1)<<((base-1)&63);
            }
            at=0;
            for(Size i=0;i<words;++i) {
                index[i].base=at;
                at+=std::popcount(index[i].ends);
            }
            auto x=borrow(slab,index,words,2,8,TILE_I64);
            auto y=borrow(slab,shifts,b.parts,1,8,TILE_I64);
            Operation work{k,nullptr,0,b.size};
            work.engine=e;work.rows=b.rows;
            devices().apply(q,x,y,work,[publish,tmp](Worker& r,const Operation&) {
                tmp->retire(r.output);
                publish(r);
            });
        },[first=b.first](Worker& q){release(q,first);});
    }
    template<class Done>
    void submit(Worker& w,Arena& home,mesh_tile x,Size lanes,Size bytes,Size ops,Done done) {
        // Empty domains have no operation to lower, but they still
        // contribute their producer count to the finite ready frontier.
        Bundle empty{};
        Bundle* bundle=&empty;
        if(lanes) {
            auto* part=home.make<Part>(x,nullptr,home.make<Done>(done),[](Worker& q,void* p) {
                auto publish=*static_cast<Done*>(p);
                publish(q);
            });
            bundle=home.make<Bundle>(lanes,Size(1),Size(x.rows),bytes,ops,part,part);
        }
        ready.push(w,*bundle,Bundle::merge,[this](Worker& q,Bundle& group) {
            if(group.size) issue(q,group);
        });
        if(!lanes) done(w);
    }
};
} // namespace cca::tiles
