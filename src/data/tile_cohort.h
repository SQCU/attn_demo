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

// Borrow an already paged input or output arena once for the whole
// computation. Each descriptor carries a displacement in this address space.
inline Port page_port(Pages& pages,Slot32 slab=source_slab) {
    auto view=strided(slab,0,pages.reserved()/page_size,page_size,page_size,1,
                      TILE_U8,slab==source_slab?read_only:0);
    return {view,pages.data(),mapped_pages(pages)};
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
            if(source==b.source) return true;
            if(!source || !b.source || !source->dictionary) return false;
            // The source displacement lives in the word view. Distinct
            // intervals borrowing the same slab and lookup table share
            // one physical address, irrespective of interval identity.
            return source->dictionary==b.source->dictionary &&
                   source->allocation==b.source->allocation &&
                   source->pointer==b.source->pointer;
        }
        static void merge(Bundle& a,Bundle& b) {
            a.size+=b.size;a.rows+=b.rows;a.parts+=b.parts;
            a.bytes+=b.bytes;a.ops+=b.ops;a.columns+=b.columns;
            a.last->next=b.first;
            a.last=b.last;
        }
    };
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
    // A cut is a slice of the same borrowed descriptors used by the
    // rank directory. A stride-zero descriptor broadcasts its operands
    // to a range of rows. An indivisible product owns one whole matrix.
    struct Cursor {
        Part* part;
        Size lo=0;
        template<class Visit> void take(Size n,bool product,Visit visit) {
            while(n) {
                const Size limit=product?1:part->x.rows;
                const Size k=std::min(n,limit-lo);
                visit(part->x,Range{lo,lo+k});
                lo+=k;n-=k;
                if(lo==limit) {part=part->next;lo=0;}
            }
        }
        template<class F>
        void evaluate(Worker& worker,mesh_tile y,F f,Size count,bool product) const {
            auto& slab=worker.team->pages();
            auto current=*this;
            current.take(count,product,[&](mesh_tile x,Range rows) {
                if constexpr(std::is_invocable_v<F,Worker&,mesh_tile,mesh_tile>)
                    f(worker,x,y);
                else if constexpr(std::is_invocable_v<F,const Pages&,mesh_tile,mesh_tile,Range>)
                    f(slab,x,y,rows);
                else if(product) f(slab,x,y);
                else for(Size j=rows.lo;j<rows.hi;++j)
                    f(slab,slice(x,j,0,1,x.cols),y);
            });
        }
    };
    // A view can start at any row of any contributor. In a fixed-width
    // shape the contracted column starts at row*width. A ragged shape
    // already carries the exclusive column index as its final field.
    // A shared projection and an ordered product are indivisible.
    static Size origin(const Pages& s,Kernel k,const Part& p,Size i) {
        if(!i) return 0;
        if(auto w=columns_per_row(k)) return w*i;
        if(i==p.x.rows) return p.columns;
        auto* q=tiles::row<Slot64>(s,p.x,i);
        auto x=q[p.x.cols-1];
        return k==Kernel::Incidence?x>>48:k==Kernel::Layout?x>>32:x;
    }
    struct Window {
        Cursor begin;
        Size rows,parts,columns,used;
        // The cut is a bid. If another runner wins it never splits the
        // original views and never builds a second span directory.
        Window fit(const Pages& s,Kernel k,Size pitch) const {
            const Size width=columns_per_row(k);
            Window face{begin,0,0,0,0};
            for(auto x=begin;x.part;x={x.part->next}) {
                auto& p=*x.part;
                Size i=x.lo,end=p.x.rows,base=origin(s,k,p,i);
                Size stop=base+pitch-face.columns;
                auto total=origin(s,k,p,end);
                if(total>stop) {
                    if(k==Kernel::Bind || signature(k).layout==GeometryABI::Paths) break;
                    if(width) end=stop/width;
                    else {
                        Size l=i,h=end;
                        while(h-l>1) {
                            Size m=l+(h-l)/2;
                            if(origin(s,k,p,m)<=stop) l=m;else h=m;
                        }
                        end=l;
                    }
                    if(end==i) break;
                    total=origin(s,k,p,end);
                }
                face.rows+=end-i;++face.parts;
                face.columns+=total-base;
                face.used+=width && p.columns?std::min(total,p.columns)-std::min(base,p.columns):total-base;
                if(end<p.x.rows || face.columns==pitch) break;
            }
            return face;
        }
        void consume(Window prefix) {
            rows-=prefix.rows;columns-=prefix.columns;used-=prefix.used;
            parts-=prefix.parts;
            begin.take(prefix.rows,false,[](mesh_tile,Range){});
            parts+=begin.lo!=0;
        }
    };
    template<class Done>
    static void submit(Worker& w,Window v,const Port* source,Router::Route choice,Done publish) {
        auto& slab=w.team->pages();
        auto* tmp=w.output.make<Arena>();
        tmp->enter(w.output);
        SpanDirectory index(*tmp,v.rows);
        const bool projected=choice.engine==Engine::Ane;
        const bool numbered=v.begin.part->x.stride_r==0;
        const auto k=choice.kind;
        const Size fixed=columns_per_row(k),pitch=(numbered || projected)?2:1;
        auto* shifts=tmp->array<Slot64>(pitch*v.parts);
        Size base=0,at=0,columns=0;
        auto p=v.begin;
        p.take(v.rows,false,[&](mesh_tile x,Range rows) {
            shifts[at++]=(x.byte_off>>3)+(rows.lo-base)*(x.stride_r>>3);
            if(pitch==2) {
                // A numbered descriptor subtracts the first row ordinal.
                // A ragged projection adds its own column ordinal. Both
                // unsigned translations can be negative at a physical cut.
                auto first=origin(slab,k,*p.part,rows.lo);
                shifts[at++]=!numbered?columns-first:
                    projected && !fixed?Slot32(base-rows.lo)|(columns<<32):base-rows.lo;
                columns+=origin(slab,k,*p.part,rows.hi)-first;
            }
            base+=rows.hi-rows.lo;
            index.end(base);
        });
        auto x=borrow(slab,index.data,index.words,2,8,TILE_I64);
        auto y=borrow(slab,shifts,v.parts,pitch,8,TILE_I64);
        Operation work{k,nullptr,0,choice.lanes};
        work.engine=choice.engine;work.rows=v.rows;
        work.columns=v.columns;
        if(source) work.source=source->dictionary || source->allocation
                ?source:tmp->make<Port>(bind_port(w,source->view,source->pointer));
        devices().apply(w,x,y,work,[publish,tmp](Worker& r,const Operation&) {
            tmp->retire(r.output);
            publish(r);
        });
    }
    template<class F> static void issue(Worker& w,Bundle b,Kernel kind,F lower) {
        auto& pool=devices().pool;
        const Size width=columns_per_row(kind);
        const bool product=signature(kind).layout==GeometryABI::Paths;
        const Size columns=width?width*b.rows:b.columns;
        Window rest{{b.first},b.rows,b.parts,columns,b.columns?b.columns:columns};
        Size* pending=nullptr;
        Demand total{kind,b.size,b.bytes,b.ops};
        Size offset=0;
        auto price=[&](Window v) {
            auto op=total.section(offset,offset+v.rows,b.rows);
            op.parallelism=std::max<Size>(1,std::min(product?v.parts:v.rows,
                std::min(w.team->size(),std::max(ceil_div(op.bytes,hardware().l1),
                                                 ceil_div(op.ops,Size(4096))))));
            op.columns=v.columns;op.filled=v.used;
            return op;
        };
        pool.schedule(rest,price,
            [&](Window v,Size pitch){return v.fit(w.team->pages(),kind,pitch);},
            [&](Window& v,Window head){v.consume(head);offset+=head.rows;},
            [&](Window v,Demand,Router::Route r,bool cut) {
            if(cut) {
                if(!pending) pending=w.output.make<Size>(Size(1));
                std::atomic_ref<Size>(*pending).fetch_add(1,std::memory_order_relaxed);
            }
            auto send=[pending,first=b.first](Worker& q) {
                if(!pending || std::atomic_ref<Size>(*pending).fetch_sub(1,std::memory_order_acq_rel)==1)
                    release(q,first);
            };
            auto* input=b.source;
            pool.launch(w,r,[v,input,f=lower,product,groups=r.parallel](Worker& q,auto publish) {
                auto& slab=q.team->pages();
                const auto y=input?borrow(slab,input,1,1,sizeof(Port),TILE_U8):mesh_tile{};
                auto begin=v.begin;
                const Size items=product?v.parts:v.rows;
                if(groups<=1) {
                    begin.evaluate(q,y,f,items,product);
                    publish(q);
                    return;
                }
                auto* open=q.output.make<Size>(groups);
                auto* completed=q.output.make<decltype(publish)>(publish);
                for(Size i=0;i<groups;++i) {
                    const Size n=items/groups+(i<items%groups);
                    auto run=[=](Worker& t) {
                        begin.evaluate(t,y,f,n,product);
                        t.arrived(*open,*completed);
                    };
                    if(i+1==groups) {run(q);return;}
                    begin.take(n,product,[](mesh_tile,Range){});
                    q.submit(q.near(i+1),run);
                }
            },[v,input,r](Worker& q,Engine,auto publish){submit(q,v,input,r,publish);},send);
        });
    }
    // An irregular dependency graph need not know a future count of
    // operands. Combine just the currently ready descriptors. A flush
    // at the end of the ready stack also works for a singleton.
    template<class F,class Done>
    static void offer(Worker& w,Kernel kind,F lower,mesh_tile x,
                      Size lanes,Size bytes,Size ops,Done done,const Port* source=nullptr,Size columns=0) {
        auto* p=w.output.make<Part>(x,nullptr,w.output.make<Done>(done),[](Worker& q,void* p){
            auto publish=*static_cast<Done*>(p);
            publish(q);
        });
        p->columns=columns;
        Bundle item{lanes,1,Size(x.rows),bytes,ops,p,p,columns,source};
        coalesce(w,kind,item,[kind,lower](Worker& q,Bundle group){issue(q,group,kind,lower);});
    }
};
} // namespace cca::tiles
