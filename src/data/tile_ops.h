// Consolidated tile operations over borrowed Mesh page views.
#pragma once
#include "tile_device.h"
#include <tuple>

namespace cca::tiles {
// A batch of ready rows with one operation and independent destinations.
// The order of physical rows has no bearing on any logical destination.

// External buffers need one allocation binding. Scalar literal inputs
// may share an executable page, which must never become a GPU buffer.
inline Port bind_port(Worker& w,BufferView view,const void* pointer) {
    if(view.base && bytes(view)<=sizeof(BufferView)) {
        auto* arg=w.output.array<Byte>(bytes(view));
        copy_bytes(arg,static_cast<const Byte*>(pointer),bytes(view));
        view=borrow(w.team->pages(),arg,view.sizes[0],view.sizes[1],view.strides[1]);
    }
    return {view,pointer,tiles::bind(w,view,pointer)};
}

// Borrow an already paged input or output arena once for the whole
// computation. Each descriptor carries a displacement in this address space.
inline Port page_port(Pages& pages) {
    auto view=strided(uintptr_t(pages.data()),0,pages.reserved()/page_size,page_size,page_size,1);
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
        BufferView x;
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
    static const Byte* source(const Pages& s,BufferView y) {
        return y.sizes[0]?static_cast<const Byte*>(row<Port>(s,y,0)->pointer):s.data();
    }
    // A cut is a slice of the same borrowed descriptors used by the
    // rank directory. A stride-zero descriptor broadcasts its operands
    // to a range of rows. An indivisible product owns one whole matrix.
    struct Cursor {
        Part* part;
        Size lo=0;
        template<class Visit> void take(Size n,bool product,Visit visit) {
            while(n) {
                const Size limit=product?1:part->x.sizes[0];
                const Size k=std::min(n,limit-lo);
                visit(part->x,Range{lo,lo+k});
                lo+=k;n-=k;
                if(lo==limit) {part=part->next;lo=0;}
            }
        }
        template<class F>
        void evaluate(Worker& worker,BufferView y,F f,Size count,bool product) const {
            auto& slab=worker.team->pages();
            auto current=*this;
            current.take(count,product,[&](BufferView x,Range rows) {
                if constexpr(std::is_invocable_v<F,Worker&,BufferView,BufferView>)
                    f(worker,x,y);
                else if constexpr(std::is_invocable_v<F,const Pages&,BufferView,BufferView,Range>)
                    f(slab,x,y,rows);
                else if(product) f(slab,x,y);
                else for(Size j=rows.lo;j<rows.hi;++j)
                    f(slab,slice(x,j,0,1,x.sizes[1]),y);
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
        if(i==p.x.sizes[0]) return p.columns;
        auto* q=tiles::row<Slot64>(s,p.x,i);
        auto x=q[p.x.sizes[1]-1];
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
                Size i=x.lo,end=p.x.sizes[0],base=origin(s,k,p,i);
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
                if(end<p.x.sizes[0] || face.columns==pitch) break;
            }
            return face;
        }
        void consume(Window prefix) {
            rows-=prefix.rows;columns-=prefix.columns;used-=prefix.used;
            parts-=prefix.parts;
            begin.take(prefix.rows,false,[](BufferView,Range){});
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
        const bool numbered=v.begin.part->x.strides[0]==0;
        const auto k=choice.kind;
        const Size fixed=columns_per_row(k),pitch=(numbered || projected)?2:1;
        auto* shifts=tmp->array<Slot64>(pitch*v.parts);
        Size base=0,at=0,columns=0;
        auto p=v.begin;
        p.take(v.rows,false,[&](BufferView x,Range rows) {
            shifts[at++]=(x.offset>>3)+(rows.lo-base)*(x.strides[0]>>3);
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
        auto x=borrow(slab,index.data,index.words,2,8);
        auto y=borrow(slab,shifts,v.parts,pitch,8);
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
                const auto y=input?borrow(slab,input,1,1,sizeof(Port)):BufferView{};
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
                    begin.take(n,product,[](BufferView,Range){});
                    q.submit(q.near(i+1),run);
                }
            },[v,input,r](Worker& q,Engine,auto publish){submit(q,v,input,r,publish);},send);
        });
    }
    // An irregular dependency graph need not know a future count of
    // operands. Combine just the currently ready descriptors. A flush
    // at the end of the ready stack also works for a singleton.
    template<class F,class Done>
    static void offer(Worker& w,Kernel kind,F lower,BufferView x,
                      Size lanes,Size bytes,Size ops,Done done,const Port* source=nullptr,Size columns=0) {
        auto* p=w.output.make<Part>(x,nullptr,w.output.make<Done>(done),[](Worker& q,void* p){
            auto publish=*static_cast<Done*>(p);
            publish(q);
        });
        p->columns=columns;
        Bundle item{lanes,1,Size(x.sizes[0]),bytes,ops,p,p,columns,source};
        coalesce(w,kind,item,[kind,lower](Worker& q,Bundle group){issue(q,group,kind,lower);});
    }
    template<class T,class F,class Done>
    static void offer_tiled(Worker& w,Kernel kind,F lower,const T* data,Size n,
                            Size lanes,Size bytes,Size ops,Done done,
                            const Port* source=nullptr,Size columns=0) {
        static_assert(sizeof(T)%8==0);
        auto x=borrow(w.team->pages(),data,n,sizeof(T)/8,8);
        offer(w,kind,lower,x,lanes,bytes,ops,done,source,columns);
    }
    template<class T,class F,class Done>
    static void offer_broadcast(Worker& w,Kernel kind,F lower,const T* data,Size rows,
                                Size lanes,Size bytes,Size ops,Done done,
                                const Port* source=nullptr,Size columns=0) {
        static_assert(sizeof(T)%8==0);
        auto x=borrow(w.team->pages(),data,1,sizeof(T)/8,8);
        x.sizes[0]=Slot32(rows);x.strides[0]=0;
        offer(w,kind,lower,x,lanes,bytes,ops,done,source,columns);
    }
};

// Array maps over the very same mapped slabs as the sparse field kernels.

struct Vectors {
    Arrays args;
    Size threads;
    // Logical rows can contain several complete warps. Tensor widths
    // are per warp, with one column group per repeated field.
    Size row_threads=32,repeats=1;
    bool representable=true,bound=false;
    void bind(Worker& w) {
        for(auto& p:args.port) p=bind_port(w,p.view,p.pointer);
        bound=true;
    }
    template<class T> void set(Worker& w,unsigned i,T* p,Size n) {
        if(!n) return;
        representable&=n<=UINT32_MAX;
        const auto view=borrow(w.team->pages(),p,n,1,sizeof(T));
        args.port[i]={view,p};
    }
    void input(Worker& w,unsigned i,const void* data,Size n) {
        set(w,i,static_cast<const Byte*>(data),n);
    }
    void output(Worker& w,unsigned i,void* data,Size n) {
        set(w,i,static_cast<Byte*>(data),n);
    }
    template<class Done>
    void submit(Worker& w,Demand demand,Engine e,Done publish) const {
        auto* a=w.output.make<Arrays>(args);
        a->shape[5]=devices().pool.columns;
        if(!bound) for(auto& p:a->port) p=bind_port(w,p.view,p.pointer);
        Operation op{demand.kind,nullptr,0,demand.lanes};
        op.arrays=a;op.rows=threads;op.engine=e;
        op.columns=demand.columns;
        devices().apply(w,a->port[0].view,a->port[1].view,op,
            [publish](Worker& r,const Operation&){publish(r);});
    }
    template<class F,class Done>
    void dispatch(Worker& w,Router::Route route,Demand demand,Grid grid,F f,Done done) const {
        devices().pool.launch(w,route,[=](Worker& q,auto publish) {
            map_tiles(q,grid,f,publish);
        },[this,demand](Worker& q,Engine e,auto publish) {
            submit(q,demand,e,publish);
        },done);
    }
    template<class F,class Done>
    void map(Worker& w,Demand op,Grid grid,F f,Done done) const {
        auto& pool=devices().pool;
        const Size width=columns_per_row(op.kind)*repeats;
        const Size limit=width?(pool.columns/width)*32/row_threads:0;
        op.columns=ceil_div(threads,32)*width;
        op.parallelism=std::min(grid.groups(),w.team->size());
        op.shared&=representable && threads<=UINT32_MAX;
        if(!limit || grid.size<=limit || !op.shared) {
            dispatch(w,pool.route(op),op,grid,f,done);
            return;
        }
        auto* view=w.output.make<Vectors>(*this);
        view->bind(w);
        const auto align_rows=ceil_div(32,row_threads);
        const Size band=std::max(limit,Router::band(align_rows,grid.element)*align_rows);
        const Size n=ceil_div(grid.size,band);
        auto* pending=w.output.make<Size>(n);
        for(Size k=0;k<n;++k) w.submit(w.id+k,[=](Worker& q) {
            Range domain{k*band,std::min((k+1)*band,grid.size)};
            auto span=[&](Range x){
                return std::min(x.hi*view->row_threads,view->threads)-x.lo*view->row_threads;
            };
            auto rows=[&](Range x) {
                auto sub=grid;
                sub.size=x.hi-x.lo;
                sub.group=std::min(sub.size,sub.group);
                return sub;
            };
            devices().pool.schedule(domain,[&](Range x) {
                auto d=op.section(x.lo,x.hi,grid.size);
                d.parallelism=std::min(rows(x).groups(),q.team->size());
                d.columns=ceil_div(span(x),32)*width;
                return d;
            },[&](Range x,Size){return Range{x.lo,std::min(x.lo+limit,x.hi)};},
            [](Range& x,Range head){x.lo=head.hi;},
            [&](Range x,Demand d,Router::Route r,bool cut) {
                if(cut) std::atomic_ref<Size>(*pending).fetch_add(1,std::memory_order_relaxed);
                auto stripe=*view;
                stripe.args.shape[4]=x.lo*stripe.row_threads;
                stripe.threads=span(x);
                stripe.dispatch(q,r,d,rows(x),[=](Worker& t,Size i){f(t,i+x.lo);},
                    [=](Worker& t){t.arrived(*pending,done);});
            });
        });
    }
};

// Exclusive ranks in place. The only temporary rows are one count
// per 32 inputs and its ancestors. No per-row callback or host copy
// between levels. Origins are 64-bit on every runner.
struct Ordinals {
    Size* data;
    Size n;
    To<Size> end;
    bool tagged=false;
    template<bool Down>
    static void apply(const Pages& slab,BufferView x,BufferView,Range rows) {
        auto& run=*row<RankRun>(slab,x,0);
        auto* p=reinterpret_cast<Size*>(slab.data()+run.values);
        auto* parents=reinterpret_cast<Size*>(slab.data()+run.parents);
        for(Size j=rows.lo;j<rows.hi;++j) {
            const auto stop=std::min<Size>(run.count,(j+1)*32);
            Size sum=Down?parents[j]:0,fault=0;
            for(auto i=j*32;i<stop;++i) {
                const Size v=p[i];
                if(!Down && (run.flags&1) && (v>>63) && !fault) fault=v;
                if(Down || (run.flags&2)) p[i]=sum;
                sum+=v;
            }
            if constexpr(!Down) parents[j]=fault?fault:sum;
        }
    }
    template<bool Down,class Done> void map(Worker& w,Size* parents,Done done) const {
        // Every input is in this team's pages. A directory entry
        // describes an entire contiguous strip of 32-lane rows.
        const Size groups=ceil_div(n,32);
        const Size width=Router::band(32,2*sizeof(Size));
        auto* pending=w.output.make<Size>(ceil_div(groups,width));
        auto& slab=w.team->pages();
        for(Size i=0;i<groups;i+=width) {
            const Size m=std::min(width,groups-i),length=std::min(n-i*32,m*32);
            auto* v=w.output.make<RankRun>(byte_offset(slab,data+32*i),
                byte_offset(slab,parents+i),length,Slot64(tagged)+2*Slot64(groups==1));
            RowPool::offer_broadcast(w,Down?Kernel::Rebase:Kernel::Locate,apply<Down>,v,m,length,
                           (Down || groups==1?16:8)*length+8*m,length,[done,pending](Worker& q){q.arrived(*pending,done);},
                           nullptr,ceil_div(length,16)*10);
        }
    }
    void rebase(Worker& w,Size* parents,Size total) const {
        data[n]=total;
        map<true>(w,parents,[finish=end,total](Worker& q){finish(q,total);});
    }
    void run(Worker& w) const {
        const Size groups=ceil_div(n,32);
        auto* parents=w.output.array<Size>(groups+1);
        map<false>(w,parents,[op=*this,groups,parents](Worker& q) {
            if(groups==1) {
                op.data[op.n]=parents[0];
                op.end(q,parents[0]);
            } else {
                auto send=To<Size>::bind(q,[op,parents](Worker& r,Size total) {
                    if(op.tagged && total>>63) op.end(r,total);
                    else op.rebase(r,parents,total);
                });
                Ordinals{parents,groups,send,op.tagged}.run(q);
            }
        });
    }
};
template<class Ready>
inline void ranks(Worker& w,Size n,Size* data,Ready ready,bool tagged=false) {
    if(n<=1) {
        auto total=n?data[0]:0;data[0]=0;data[n]=total;
        ready(w,total);return;
    }
    Ordinals{data,n,To<Size>::bind(w,ready),tagged}.run(w);
}

// Independent panels share the pool of in-flight page cursors. Final
// publication returns a cursor directly to a new panel. A panel can
// consist of any number of operations and never owns a waiting thread.
template<class F>
inline void stream(Worker& w,Size panels,F produce) {
    if(!panels) return;
    struct Frontier {
        Size n;
        F start;
        std::atomic<Size> next{0};
        void admit(Worker& q) {
            auto i=next.fetch_add(1,std::memory_order_relaxed);
            if(i<n) q.submit(q.near(i),[this,i](Worker& lane) {
                start(lane,i,[this](Worker& r){admit(r);});
            });
        }
    };
    auto* state=w.output.make<Frontier>(panels,produce);
    const auto& d=devices();
    for(Size i=0;i<std::min(panels,w.team->size()+d.air.depth+d.ane.depth);++i)
        state->admit(w);
}

// A byte copy, a 16-bit constant field, or both with the same domain.
// The callback owns the input through the final destination store.
template<class Done>
inline void transfer(Worker& w,Bytes src,std::span<Byte> dst,std::span<Slot16> scope,
                     Slot16 key,Done done) {
    const auto n=std::max(dst.size(),scope.size_bytes());
    if(!n) {done(w);return;}
    const Size grain=hardware().l1/4;
    const auto chunk=[=](Worker& q,Size base,Size size,auto finish) {
        Vectors v{};
        v.threads=align(size,32);
        v.row_threads=grain;
        v.repeats=!scope.empty();
        v.args.shape[2]=size;
        v.args.shape[0]=Slot64(!dst.empty())+2*Slot64(!scope.empty());
        v.args.shape[1]=key;
        if(!dst.empty()) {
            v.input(q,0,src.data()+base,size);
            v.output(q,1,dst.data()+base,size);
        }
        if(!scope.empty()) v.output(q,2,scope.data()+base/2,size);
        const Size traffic=(dst.empty()?0:2*size)+(scope.empty()?0:size);
        v.map(q,{Kernel::Transfer,size,traffic,size},
            {ceil_div(size,grain),0,0,1,grain},[=](Worker&,Size j) {
                const auto p=j*grain,k=std::min(size-p,grain);
                if(!dst.empty()) copy_bytes(dst.data()+base+p,src.data()+base+p,k);
                if(!scope.empty()) std::fill_n(scope.data()+(base+p)/2,k/2,key);
            },finish);
    };
    constexpr Size limit=Size(1)<<31;
    if(n<=limit) {chunk(w,0,n,done);return;}
    auto* left=w.output.make<Size>(ceil_div(n,limit));
    for(Size i=0;i<n;i+=limit) chunk(w,i,std::min(limit,n-i),
        [left,done](Worker& q){q.arrived(*left,done);});
}

template<class Done>
inline void actions(Worker& w,std::span<const Slot16> src,std::span<Slot16> dst,
                    std::span<Slot16> scopes,Slot16 key,Done done) {
    transfer(w,{reinterpret_cast<const Byte*>(src.data()),src.size_bytes()},
               {reinterpret_cast<Byte*>(dst.data()),dst.size_bytes()},scopes,key,done);
}
// The producer's final ID is the next call's initial ID. Slices own
// disjoint targets, shifted inputs and mask positions. A borrowed tape
// can supply y and scopes directly, avoiding a copy of either field.
inline void targets(Worker& w,std::span<const Slot16> src,Slot16 key,
                    std::span<Slot16> x,std::span<Slot16> y,std::span<Slot16> scopes,
                    std::span<float> weight,Size skip) {
    const Size n=src.size(),m=x.size();
    const bool write=y.data()!=src.data();
    Vectors v{};
    v.threads=align(n,32);
    const Size bytes=write?12:8,grain=std::bit_floor(hardware().l1/bytes);
    v.row_threads=grain;
    v.args.shape[0]=key;v.args.shape[1]=skip;v.args.shape[2]=m;v.args.shape[3]=Slot64(write)|(Slot64(n)<<1);
    v.set(w,0,src.data(),n);
    if(write) v.set(w,1,y.data(),n);
    v.set(w,2,x.data(),m);
    if(write) v.set(w,3,scopes.data(),m);
    v.set(w,4,weight.data(),n);
    v.map(w,{Kernel::Targets,n,n*bytes,n},
        {ceil_div(n,grain),0,0,1,grain*bytes},[=](Worker&,Size j) {
            const auto lo=j*grain,hi=std::min(n,lo+grain);
            const auto exposed=std::min(m,hi)-lo,cut=std::clamp(skip,lo,hi);
            if(write) {
                std::copy_n(src.data()+lo,hi-lo,y.data()+lo);
                std::fill_n(scopes.data()+lo,exposed,key);
            }
            std::copy_n(src.data()+lo,exposed,x.data()+lo);
            std::fill(weight.data()+lo,weight.data()+cut,0.f);
            std::fill(weight.data()+cut,weight.data()+hi,1.f);
        },[](Worker&){});
}

// Stable ordering on the low 'bits' of the first unsigned field. An
// item's destination is the sum of populations of earlier digits,
// earlier runs of this digit, and earlier peers in its own run.
// Row size affects neither address identity nor stability.
struct Order {
    Byte *source,*dest;
    DigitRun* runs;
    Size *bases,count,n,grain;
    Slot32 words,bits;
    To<Byte*> done;

    template<bool Place> static void move(const Pages& slab,BufferView x,BufferView) {
        const auto& r=*row<DigitRun>(slab,x,0);
        const Byte* input=slab.data()+r.source;
        const auto stride=4*r.words;
        auto read=[&](Size i) {
            Slot64 v=0;
            std::memcpy(&v,input+i*stride,r.wide?8:4);
            return (v>>r.shift)&31;
        };
        auto* bases=reinterpret_cast<Size*>(slab.data()+r.prefix);
        Size offset[DigitRun::radix]{};
        if(!Place || r.rows==1) {
            for(Size i=0;i<r.count;++i) ++offset[read(i)];
            Size total=0;
            for(Size j=0;j<DigitRun::radix;++j) {
                if constexpr(Place) {
                    auto old=std::exchange(offset[j],total);
                    total+=old;
                } else bases[r.rows*j+r.ordinal]=offset[j];
            }
        } else {
            for(Size j=0;j<DigitRun::radix;++j) offset[j]=bases[r.rows*j+r.ordinal];
        }
        if constexpr(Place) {
            auto* output=slab.data()+r.destination;
            for(Size i=0;i<r.count;++i) {
                Size k=offset[read(i)]++;
                copy_bytes(output+k*stride,input+i*stride,stride);
            }
        }
    }
    void pass(Worker& w,Slot32 shift) {
        auto& s=w.team->pages();
        const Size full_cols=32*ceil_div(grain,512);
        const Size tail=count-(n-1)*grain;
        const Size columns=(n-1)*full_cols+32*ceil_div(tail,512);
        auto fill=[this,&s,shift,full_cols](Size j) {
            const auto start=j*grain;
            runs[j]={byte_offset(s,source+start*words*4),byte_offset(s,dest),
                     bases?byte_offset(s,bases):0,n,j,words,Slot32(std::min(grain,count-start)),shift,Slot32(bits>32),j*full_cols};
        };
        auto issue=[this,shift,columns](Worker& lane) {
            auto& pages=lane.team->pages();
            const auto x=borrow(pages,runs,n,sizeof(DigitRun)/8,8);
            auto place=[this,x,shift,columns](Worker& q,Size) {
                const auto traffic=8*words*count+sizeof(DigitRun)*n+8*DigitRun::radix*(n>1?n:0);
                RowPool::offer(q,Kernel::Permute,move<true>,x,count,traffic,12*count,
                    [this,shift](Worker& r) {
                        const Slot32 next=shift+DigitRun::depth;
                        if(next>=bits) {done(r,dest);return;}
                        std::swap(source,dest);
                        pass(r,next);
                    },nullptr,columns);
            };
            if(n==1) {place(lane,count);return;}
            const Size cells=DigitRun::radix*n;
            RowPool::offer(lane,Kernel::Census,move<false>,x,count,4*count+8*cells,6*count,
                [this,cells,place](Worker& q){ranks(q,cells,bases,place);},nullptr,columns);
        };
        if(n==1) {fill(0);issue(w);return;}
        const Grid grid{n,0,0,std::max<Size>(1,ceil_div(n,std::max<Size>(1,w.team->size())*4)),sizeof(DigitRun)};
        map_tiles(w,grid,[fill](Worker&,Size j){fill(j);},issue);
    }
    template<class T,class Done>
    static void by_key(Worker& w,Arena& home,T* input,Size count,Slot32 bits,Done done,Arena* alternate=nullptr) {
        if(count<2 || !bits) {done(w,input);return;}
        const auto width=std::max<Size>(32,std::bit_floor(hardware().l1/4/sizeof(T)));
        const auto groups=ceil_div(count,width);
        auto end=To<Byte*>::bind(w,[done](Worker& q,Byte* x){done(q,reinterpret_cast<T*>(x));});
        auto* a=home.make<Order>(reinterpret_cast<Byte*>(input),
            reinterpret_cast<Byte*>((alternate?*alternate:home).array<T>(count)),home.array<DigitRun>(groups),
            groups==1?nullptr:home.array<Size>(groups*DigitRun::radix+1),
            count,groups,width,Slot32(sizeof(T)/4),bits,end);
        a->pass(w,0);
    }
};

// A support plane is sorted. Inherited supports concatenate such planes.
// Keep just the assignments in the requested window and use the same
// stable digit order as the spatial records. Storage follows occupied
// addresses even when the enclosing extent is much larger.
struct Bindings {
    std::span<const Slot64> sites;
    std::span<const int64_t> values;
    Byte* out;
    Size lo,extent;
    bool wide,differential;
    std::atomic<bool>* valid=nullptr;

    // For a sorted interval, the only information its successor can
    // need is the last key and XOR of that key's suffix. Concatenation
    // is associative. All lower keys in the left interval are closed.
    void project(Worker& w,BindingEntry* entries,Size n,BindingEntry* parent,
                 unsigned step,To<BindingEntry*> done) const {
        Vectors v{};
        const bool fold=entries && differential;
        const Size mode=Size(wide)+2*Size(differential)+4*Size(entries!=nullptr)+step+
                        32*Size(parent!=nullptr);
        v.threads=align(n,32);
        v.args.shape[0]=lo;v.args.shape[1]=extent;
        v.args.shape[2]=n;v.args.shape[3]=mode;
        if(entries) v.set(w,0,entries,n);
        else {
            v.set(w,0,sites.data(),n);
            v.set(w,1,values.data(),n);
        }
        if(parent) v.set(w,3,parent,ceil_div(n,32));
        if(!step) {
            if(wide) v.set(w,2,reinterpret_cast<int64_t*>(out),extent);
            else v.output(w,2,out,extent);
        }
        const Size bytes=16+(step==BindingFold?1:step?8:wide?8:differential?2:1);
        const Size grain=std::bit_floor(hardware().l1/(4*bytes));
        v.row_threads=grain;
        v.repeats=fold;
        v.map(w,{Kernel::Restore,n,n*bytes,n*(fold?16:entries?5:2)},
            {ceil_div(n,grain),0,0,1,grain*bytes},
            [a=*this,entries,n,grain,fold,step,parent](Worker&,Size j) {
                const Size stop=std::min((j+1)*grain,n);
                for(Size start=j*grain;start<stop;start+=32) {
                    const Size block=start/32,end=std::min(stop,start+32);
                    BindingEntry last=step!=BindingFold && block && parent?
                        parent[block-1]:BindingEntry{};
                    for(Size i=start;i<end;++i) {
                        const auto k=entries?entries[i].target:a.sites[i]-a.lo;
                        auto value=entries?entries[i].value:Slot64(a.values[i]);
                        if(fold) value=Byte(value)^(last.target==k?last.value:0);
                        last={k,value};
                        if(step==BindingPrefix) entries[i].value=value;
                        if(step || k>=a.extent || (entries && i+1<n && entries[i+1].target==k)) continue;
                        if(a.wide) reinterpret_cast<int64_t*>(a.out)[k]=int64_t(value);
                        else if(a.differential) a.out[k]^=Byte(value);
                        else a.out[k]=Byte(value);
                    }
                    if(step==BindingFold) parent[block]=last;
                }
            },[done,entries](Worker& q){done(q,entries);});
    }
    void restore(Worker& w,BindingEntry* p,Size n,unsigned step,To<BindingEntry*> done) const {
        const auto groups=ceil_div(n,32);
        if(groups==1 || !differential || !p) {
            project(w,p,n,nullptr,step,done);
            return;
        }
        auto* tail=w.output.array<BindingEntry>(groups);
        project(w,p,n,tail,BindingFold,To<BindingEntry*>::bind(w,[=,a=*this](Worker& q,BindingEntry*){
            a.restore(q,tail,groups,BindingPrefix,To<BindingEntry*>::bind(q,[=](Worker& r,BindingEntry*){
                a.project(r,p,n,tail,step,done);
            }));
        }));
    }
    void place(Worker& w,BindingEntry* p,Size n) const {
        restore(w,p,n,0,To<BindingEntry*>{nullptr,[](void*,Worker&,BindingEntry*){}});
    }
    template<class Ready>
    void window(Worker& w,Size* ranks,BindingEntry* entries,Ready ready) const {
        const auto n=sites.size();
        Vectors v{};
        v.threads=align(n,32);
        v.args.shape[0]=lo;v.args.shape[1]=extent;
        v.args.shape[2]=n;v.args.shape[3]=Size(entries!=nullptr);
        v.set(w,0,sites.data(),n);
        v.set(w,1,ranks,ceil_div(n,32));
        if(entries) {
            v.set(w,2,values.data(),n);
            v.set(w,3,entries,ranks[ceil_div(n,32)]);
        }
        const Size grain=hardware().l1/128;
        v.row_threads=grain;
        v.map(w,{Kernel::IndexBindings,n,(entries?32:8)*n,n*4},
            {ceil_div(n,grain),0,0,1,grain*32},[a=*this,n,entries,ranks,grain](Worker&,Size j){
                const auto end=std::min(n,(j+1)*grain);
                for(auto first=j*grain;first<end;first+=32) {
                    auto& base=ranks[first>>5];
                    Size k=entries?base:0;
                    for(auto i=first;i<std::min(end,first+32);++i) {
                        auto at=a.sites[i]-a.lo;
                        if(at>=a.extent) continue;
                        if(entries) entries[k]={at,Slot64(a.values[i])};
                        ++k;
                    }
                    if(!entries) base=k;
                }
            },ready);
    }
    void apply(Worker& w,bool distinct) const {
        const auto n=sites.size();
        if(!n) return;
        if(!extent) {if(valid) valid->store(false);return;}
        if(distinct || n==1) {
            if(valid && sites.back()-lo>=extent) valid->store(false);
            place(w,nullptr,n);
            return;
        }
        const Size groups=ceil_div(n,32);
        auto* bases=w.output.array<Size>(groups+1);
        window(w,bases,nullptr,[a=*this,bases,groups,n](Worker& q) {
            ranks(q,groups,bases,[=](Worker& r,Size count) {
                if(a.valid && count!=n) a.valid->store(false);
                if(!count) return;
                auto* p=r.output.array<BindingEntry>(count);
                a.window(r,bases,p,[=](Worker& t){
                    Order::by_key(t,t.output,p,count,std::bit_width(a.extent-1),
                        [a,count](Worker& u,BindingEntry* sorted){a.place(u,sorted,count);});
                });
            });
        });
    }
};

// An action is a slice of an already ordered significance run and a
// value slice. A new sign replaces the accumulated value. A refinement
// changes the magnitude with the sign in force at that point. The
// receiver owns the output interval through the whole composition.
struct Refinements {
    std::span<const Slot64> sites;
    std::span<const int64_t> values;
    std::span<const Refinement> steps;
    std::span<int64_t> out;
    void run(Worker& w) const {
        if(steps.empty() || out.empty()) return;
        Vectors v{};
        v.threads=align(out.size(),32);
        v.args.shape[0]=out.size();
        v.args.shape[1]=steps.size();
        v.set(w,0,sites.data(),sites.size());
        v.set(w,1,values.data(),values.size());
        v.set(w,2,steps.data(),steps.size());
        v.set(w,3,out.data(),out.size());
        const auto grain=std::bit_floor(hardware().l1/(sizeof(int64_t)*4));
        v.row_threads=grain;
        v.repeats=steps.size();
        Size n=0;
        for(auto step:steps) n+=step.count;
        v.map(w,{Kernel::Refine,n,16*n+out.size_bytes()+steps.size_bytes(),n*8},
            {ceil_div(out.size(),grain),0,0,1,grain*sizeof(int64_t)},
            [a=*this,grain](Worker&,Size j) {
                const auto lo=j*grain,hi=std::min(lo+grain,a.out.size());
                for(auto step:a.steps) {
                    const auto* first=a.sites.data()+step.sites;
                    const auto* end=first+step.count;
                    if(*first>=hi || end[-1]<lo) continue;
                    const auto mag=Slot64(1)<<(step.code>>1);
                    for(auto* p=std::lower_bound(first,end,lo);p<end && *p<hi;++p) {
                        auto& x=a.out[*p];
                        const auto bit=a.values[step.values+Size(p-first)]!=0;
                        if(step.code&1) x=int64_t(bit?-mag:mag);
                        else if(bit) x=int64_t(Slot64(x)+(x<0?-mag:mag));
                    }
                }
            },[](Worker&){});
    }
};

// Compile the same relative support and literal representation for
// every byte-valued child, including the variable-width carry stream.
struct OctetsMap {
    OctetRow* rows;
    Size count=0,bytes=0,columns=0;
    void append(Arena& home,Byte* data,Size n) {
        auto* bitmap=home.array<Slot64>(ceil_div(n,64));
        const auto& s=*home.backing();
        rows[count++]={byte_offset(s,data),n,byte_offset(s,bitmap),0,columns};
        bytes+=n;columns+=ceil_div(n,1024);
    }
    static void apply(const Pages& s,BufferView x,BufferView) {
        auto& a=*row<OctetRow>(s,x,0);
        auto* data=s.data()+a.input;
        auto* masks=reinterpret_cast<Slot64*>(s.data()+a.masks);
        Size used=0;
        for(Size i=0;i<a.count;i+=64) {
            Bytes span{data+i,std::min<Size>(a.count-i,64)};
            auto mask=masks[i>>6]=ballot(span);
            used+=gather(data+used,span,mask);
        }
        a.used=used;
    }
    template<class Ready> void run(Worker& w,Ready ready) const {
        if(!count) {ready(w);return;}
        RowPool::offer_tiled(w,Kernel::Compact,apply,rows,count,bytes,
            2*bytes+count*sizeof(OctetRow),3*bytes,ready,nullptr,columns);
    }
};
struct MaskProjection {
    MaskColumn* first;
    Size count=0,lanes=0,columns=0;
    static ClaimPair load(const Byte* raw,const Pages& pages,const MaskColumn& c,Size i) {
        auto* src=raw+c.input;
        switch(c.source()) {
        case ClaimSource::Ordinals:return {reinterpret_cast<const Slot64*>(src)[i],1};
        case ClaimSource::Measured:return {c.base+64*i,reinterpret_cast<const Presence*>(src)[i].mask};
        case ClaimSource::Words:return {c.base+64*i,reinterpret_cast<const Slot64*>(src)[i]};
        case ClaimSource::Pairs:return reinterpret_cast<const ClaimPair*>(src)[i];
        case ClaimSource::Channel: {
            const auto& x=reinterpret_cast<const RankItem*>(src)[i];
            const auto* word=reinterpret_cast<const RankHeader*>(pages.data()+x.word);
            return {c.base+x.base,word->mask[c.channel()]};
        }
        }
        __builtin_unreachable();
    }
    static void project(const Byte* raw,const Pages& pages,MaskColumn& c) {
        auto* dst=reinterpret_cast<Slot64*>(pages.data()+c.destination);
        const Slot64 count=c.count,base0=c.base;
        const unsigned sh=c.shift();
        const auto* src=raw+c.input;
        Slot64 len=c.length,last=c.last,first=c.first;
        auto push=[&](Slot64 key,Slot64 bits) {
            if(!bits) return;
            if(len && key==last) dst[len-1]|=bits;
            else {
                if(!len) first=key;
                last=key;
                dst[len++]=bits;
            }
        };
        auto emit_shifted=[&](Slot64 key,Slot64 bits) {
            if(!bits) return;
            const auto child=key>>(sh-6);
            push(child>>6,Slot64(1)<<(child&63));
        };
        auto emit_pair=[&](Slot64 site,Slot64 bits) {
            if(!bits) return;
            const auto s=site&63,k=site>>6;
            if(sh) {
                emit_shifted(k,bits<<s);
                if(s) emit_shifted(k+1,bits>>(64-s));
            } else {
                push(k,bits<<s);
                if(s) push(k+1,bits>>(64-s));
            }
        };
        switch(c.source()) {
        case ClaimSource::Ordinals: {
            const auto* in=reinterpret_cast<const Slot64*>(src);
            if(sh) for(Size j=0;j<count;++j) emit_shifted(in[j]>>6,1);
            else for(Size j=0;j<count;++j) {const auto site=in[j];push(site>>6,Slot64(1)<<(site&63));}
            break;
        }
        case ClaimSource::Measured: {
            const auto* in=reinterpret_cast<const Presence*>(src);
            for(Size j=0;j<count;++j) emit_pair(base0+64*j,in[j].mask);
            break;
        }
        case ClaimSource::Words: {
            const auto* in=reinterpret_cast<const Slot64*>(src);
            for(Size j=0;j<count;++j) emit_pair(base0+64*j,in[j]);
            break;
        }
        case ClaimSource::Pairs: {
            const auto* in=reinterpret_cast<const ClaimPair*>(src);
            for(Size j=0;j<count;++j) emit_pair(in[j].site,in[j].bits);
            break;
        }
        case ClaimSource::Channel: {
            const auto* in=reinterpret_cast<const RankItem*>(src);
            const unsigned ch=c.channel();
            const Byte* pdata=pages.data();
            for(Size j=0;j<count;++j) {
                const auto& x=in[j];
                emit_pair(base0+x.base,reinterpret_cast<const RankHeader*>(pdata+x.word)->mask[ch]);
            }
            break;
        }
        }
        c.length=len;c.last=last;c.first=first;
    }
    MaskColumn* append(Arena& arena,Slot64 extent,unsigned height,Size capacity,
                       ClaimSource type,Size offset,Size n,Slot64 base=0,unsigned channel=0,
                       Slot64 span=UINT64_MAX) {
        auto* begin=first+count;
        const bool pairs=type==ClaimSource::Pairs || type==ClaimSource::Channel ||
                         (type==ClaimSource::Words && (base&63));
        const Size pitch=2*ceil_div(n*(pairs?2:1),31);
        for(unsigned h=0;h<height;++h) {
            extent=ceil_div(extent,64);
            span=ceil_div(span,64);
            const auto limit=std::min<Size>({capacity,Size(extent),Size(span)+1});
            auto* dst=arena.array<Slot64>(limit);
            first[count++]={offset,n,base,(6*h)|(Slot64(type)<<8)|(Slot64(channel)<<16),
                           byte_offset(*arena.backing(),dst),0,0,0,columns};
            columns+=pitch;
        }
        lanes+=n*height;
        return begin;
    }
    static void apply(const Pages& pages,BufferView x,BufferView y) {
        project(RowPool::source(pages,y),pages,*row<MaskColumn>(pages,x,0));
    }
    template<class Done>
    void run(Worker& w,Bytes records,Done done) const {
        if(!count || !lanes) {done(w);return;}
        auto& pages=w.team->pages();
        const auto raw=borrow(pages,records.data(),records.size(),1,1);
        const Port* source=nullptr;
        if(!raw.base)
            for(Size i=0;i<count;++i) first[i].input+=raw.offset;
        else source=w.output.make<Port>(raw,records.data());
        const Size work=lanes*8+count*sizeof(MaskColumn);
        RowPool::offer_tiled(w,Kernel::Collapse,apply,first,count,lanes,work,lanes*8,done,source,columns);
    }
};

// A data directory is a product over the endpoints of positive runs.
// Each word holds its first owner and one end bit per local position.
// The last member of either input descriptor is its exclusive end.
struct Directory {
    static void expand(const Pages& s,BufferView x,BufferView,Range rows) {
        const auto& a=*tiles::row<DirectoryMap>(s,x,0);
        auto* dst=reinterpret_cast<SpanIndex*>(s.data()+a.output);
        auto* src=reinterpret_cast<const Slot64*>(s.data()+a.source);
        auto end=[&](Size i){return src[(i+1)*a.stride-1];};
        const Size first=32*rows.lo,stop=std::min<Size>(32*rows.hi,a.words);
        Size k=0,hi=a.parts;
        while(k<hi) {
            auto m=(k+hi)>>1;
            if(end(m)<=64*first) k=m+1;
            else hi=m;
        }
        for(auto j=first;j<stop;++j) {
            const Size base=k;
            Slot64 mask=0;
            while(k<a.parts && end(k)<=(j+1)*64) mask|=Slot64(1)<<((end(k++)-1)&63);
            dst[j]={base,mask};
        }
    }
    template<class T,class Done>
    static void index(Worker& w,Arena& a,const T* source,Size count,Size length,Done done) {
        const auto& s=w.team->pages();
        const auto n=ceil_div(length,64);
        auto* dst=a.array<SpanIndex>(n);
        auto* m=a.make<DirectoryMap>(byte_offset(s,source),byte_offset(s,dst),count,n,sizeof(T)/8);
        RowPool::offer_broadcast(w,Kernel::Directory,expand,m,ceil_div(n,32),n,count*8+n*16,4*(count+n),
                        [dst,done](Worker& r){done(r,dst);},nullptr,ceil_div(n,16));
    }
};

// Project occupied coefficients or group boundaries directly to their
// final ordinals. Source rows can occupy unrelated regions of the slab.
struct Records {
    RecordMap map;
    Slot32* bits;
    Size* offsets;
    Size groups;

    void open(Worker& w,Arena& a,Size n,const void* src,
              const RankSegment* parts=nullptr,const Slot32* position=nullptr) {
        const auto& slab=w.team->pages();
        groups=ceil_div(n,32);
        bits=a.array<Slot32>(groups);
        offsets=a.array<Size>(groups+1);
        map={byte_offset(slab,src),parts?byte_offset(slab,parts):0,
             position?byte_offset(slab,position):0,byte_offset(slab,bits),
             byte_offset(slab,offsets),0,n,parts?HeadKey::Present:HeadKey::Tick};
    }
    template<class Done>
    static void boundaries(Worker& w,Arena& a,const LowPoint* p,Size n,
                           const Size* lines,Done done) {
        auto* op=a.make<Records>();
        op->open(w,a,n,p);
        op->map.key=lines?HeadKey::LowTick:HeadKey::LowRow;
        if(lines) op->map.segments=byte_offset(w.team->pages(),lines);
        op->select<Size>(w,a,done);
    }
    template<bool Place> static void apply(const Pages& slab,BufferView view,BufferView,Range rows) {
        const auto& a=*row<RecordMap>(slab,view,0);
        auto ptr=[&](Size at){return slab.data()+at;};
        const auto* src=reinterpret_cast<const RankItem*>(ptr(a.source));
        auto key=[&](Size j) {
            if(a.key==HeadKey::Tick) return Slot64(src[j].tick);
            const bool tick=a.key==HeadKey::LowTick;
            if(tick) j=reinterpret_cast<const Size*>(ptr(a.segments))[j];
            const auto& p=reinterpret_cast<const LowPoint*>(ptr(a.source))[j];
            return (Slot64(p.tick)<<32)|(tick?0:p.site>>5);
        };
        const auto* runs=reinterpret_cast<const SpanIndex*>(ptr(a.source));
        const auto* parts=reinterpret_cast<const RankSegment*>(ptr(a.segments));
        const auto* position=reinterpret_cast<const Slot32*>(ptr(a.positions));
        auto* masks=reinterpret_cast<Slot32*>(ptr(a.masks));
        auto* offsets=reinterpret_cast<Size*>(ptr(a.bases));
        auto part=[&](Size i) {
            auto& r=runs[i>>6];
            return parts[r.base+Register::rank(r.ends,i&63)];
        };
        auto get=[&](Size i,RankSegment s) {
            return *reinterpret_cast<ResultCell*>(ptr((s.offset+2*i)*8));
        };
        for(Size j=rows.lo;j<rows.hi;++j) {
            const Size lo=32*j;
            if constexpr(!Place) {
                const auto n=std::min<Size>(32,a.count-lo);
                Slot32 mask=0;
                if(a.key!=HeadKey::Present) {
                    for(Size k=0;k<n;++k)
                        mask|=Slot32(lo+k==0 || key(lo+k)!=key(lo+k-1))<<k;
                } else {
                    for(Size k=0;k<n;++k)
                        mask|=Slot32(get(lo+k,part(lo+k)).address!=0)<<k;
                }
                masks[j]=mask;
                offsets[j]=std::popcount(mask);
            } else {
                Size at=offsets[j];
                for(auto m=masks[j];m;m&=m-1) {
                    const auto i=lo+std::countr_zero(m);
                    if(a.key!=HeadKey::Present) reinterpret_cast<Size*>(ptr(a.output))[at++]=i;
                    else {
                        const auto s=part(i);
                        const auto x=get(i,s);
                        const auto key=x.tick?position[x.tick]+1:0;
                        reinterpret_cast<RankItem*>(ptr(a.output))[at++]={key,x.air_bytes,s.base,x.address};
                    }
                }
            }
        }
    }

    template<bool Place,class Done>
    void stage(Worker& w,Done done) {
        const Size bytes=groups*12+map.count*(map.key!=HeadKey::Present?8:24)*(1+Place);
        RowPool::offer_broadcast(w,Place?Kernel::Emit:Kernel::Mark,apply<Place>,&map,groups,
            map.count,bytes,8*map.count,done,nullptr,ceil_div(map.count,16));
    }
    template<class T,class Done>
    void select(Worker& w,Arena& a,Done done) {
        stage<false>(w,[this,&a,done](Worker& q) {
            ranks(q,groups,offsets,[this,&a,done](Worker& r,Size n) {
                a.enter(r.output);
                auto* data=a.array<T>(n+Size(map.key!=HeadKey::Present));
                if constexpr(std::is_same_v<T,Size>) data[n]=map.count;
                if(!n) {done(r,data,n);return;}
                map.output=byte_offset(r.team->pages(),data);
                stage<true>(r,[=](Worker& lane){done(lane,data,n);});
            });
        });
    }
};

// Dense output is optional. In this reader the only auxiliary index
// on the wire is a 16-bit local rank per present mask, plus one full
// rank per 32 masks. The scatter has one independent 64-byte row.

struct ByteTrees {
    Bytes wire,prior;
    std::span<Byte> output;
    ByteRoot* roots;
    Size size=0,words=0,rows=0,bytes=0;
    Slot16* local=nullptr;
    Size* block=nullptr;
    void add(Size n,Size start,Size count,Size values,Slot64 mask,Size shift,bool x) {
        roots[size++]={words,rows,n,start,count,values,mask,shift,2*bytes+Size(x)};
        words+=count;
        rows+=ceil_div(n,64);
        bytes+=n;
    }
    const ByteRoot& owner(Size i,Slot64 ByteRoot::*axis) const {
        return *(std::upper_bound(roots,roots+size,i,[axis](Size k,const auto& t){
            return k<t.*axis;
        })-1);
    }
    Slot64 word(const ByteRoot& t,Size j) const {
        if(!t.shift) return t.head;
        Slot64 x;
        std::memcpy(&x,wire.data()+t.wire+8*j,8);
        if constexpr(std::endian::native==std::endian::big) x=__builtin_bswap64(x);
        return x;
    }
    Slot64 raw(Size j) const {
        Slot64 x;std::memcpy(&x,wire.data()+8*j,8);return x;
    }
    Size rank(Size i) const {return block[i>>5]+local[i];}
    void read(Size row) const {
        const auto& t=owner(row,&ByteRoot::row);
        const Size base=(row-t.row)*64,at=(t.target>>1)+base;
        const auto origin=rank(t.word);
        Size j=0;
        auto mask=word(t,j);
        for(auto shift=t.shift;shift && mask;shift-=6) {
            const auto k=(base>>shift)&63;
            if(!(mask&Register::lane(k))) {mask=0;break;}
            j=first_child(rank(t.word+j),origin)+Register::rank(mask,k);
            mask=word(t,j);
        }
        auto out=output.subspan(at,std::min<Size>(64,t.extent-base));
        if(mask) {
            const Size value=t.values+first_child(rank(t.word+j),origin)-t.count;
            scatter_octets(out,wire.subspan(value,std::popcount(mask)),mask);
        } else std::memset(out.data(),0,out.size());
        if((t.target&1) && at<prior.size())
            for(Size k=0;k<std::min(out.size(),prior.size()-at);++k) out[k]^=prior[at+k];
    }
    Vectors ports(Worker& w,bool reading) const {
        Vectors v{};
        v.args.shape[0]=size;v.args.shape[1]=words;v.args.shape[2]=prior.size();
        v.set(w,0,roots,size);
        v.input(w,1,wire.data(),wire.size());
        if(local) v.set(w,2,local,words);
        v.set(w,3,block,ceil_div(words,32));
        if(reading) {
            v.input(w,4,prior.data(),prior.size());
            v.output(w,5,output.data(),output.size());
        }
        return v;
    }
    void emit(Worker& w) const {
        auto v=ports(w,true);
        v.threads=rows*32;
        v.map(w,{Kernel::TreeRead,bytes,bytes+wire.size()+2*words+std::min(bytes,prior.size()),
                 bytes*2+rows*8},{rows,0,0,1,128},
                 [op=*this](Worker&,Size i){op.read(i);},[](Worker&){});
    }
    // One survey covers both the incoming support frontier and the
    // rank index used by a dense consumer. A failed word j contributes
    // ~j to the reduction, with earlier failures absorbing later ones.
    template<class Done>
    void index(Worker& w,Slot64 tail,bool nonempty,bool positions,Done done) {
        const auto groups=ceil_div(words,32);
        if(positions) local=w.output.array<Slot16>(words);
        block=w.output.array<Size>(groups+1);
        auto v=ports(w,false);
        v.args.shape[2]=Size(nonempty)+2*Size(positions);v.args.shape[3]=tail;
        v.threads=groups*32;
        v.map(w,{Kernel::TreeRank,words,(positions?10:8)*words+8*groups,words*2},
              {groups,0,0,1,328},[op=*this,nonempty,tail](Worker&,Size j) {
                const auto stop=std::min(op.words,(j+1)*32);
                Size i=j*32,total=0;
                auto* t=op.size?&op.owner(i,&ByteRoot::word):nullptr;
                for(;i<stop;++i) {
                    if(t && i>=t->word+t->count) ++t;
                    const auto mask=t?op.word(*t,i-t->word):op.raw(i);
                    if((nonempty && !mask) || (i+1==op.words && (mask&~tail))) {total=~i;break;}
                    if(op.local) op.local[i]=Slot16(total);
                    total+=std::popcount(mask);
                }
                op.block[j]=total;
              },[op=*this,groups,done](Worker& q) {
                ranks(q,groups,op.block,[op,done](Worker& r,Size total){done(r,op,total);},!op.size);
              });
    }
    void run(Worker& w) {
        if(size) index(w,UINT64_MAX,false,true,[](Worker& q,const ByteTrees& op,Size){op.emit(q);});
    }
    // Internal edges can also name (parent mask, child bit) directly.
    // In that case the position in the sparse mask stream is the base.
    template<class Done>
    void expand(Worker& w,const Slot64* bases,Slot64* sites,Size total,Size shift,Done done) const {
        Vectors v{};
        v.args.shape[0]=shift;v.args.shape[1]=bases==nullptr;
        v.threads=words*32;
        if(bases) v.set(w,0,bases,words);
        v.input(w,1,wire.data(),wire.size());
        v.set(w,2,local,words);
        v.set(w,3,block,ceil_div(words,32));
        v.set(w,4,sites,total);
        v.map(w,{Kernel::TreeSites,total,18*words+8*total,3*total},
              {words,0,0,1,18+8*ceil_div(total,words)},
              [op=*this,bases,sites,shift](Worker&,Size i) {
                const auto start=op.rank(i);
                auto bits=op.raw(i);
                Register{{bits}}.each([&](unsigned,unsigned k,unsigned n) {
                    sites[start+n]=(bases?bases[i]:i*64)+(Slot64(k)<<shift);
                });
              },done);
    }
    static Size survey(Bytes words,Slot64 tail,bool nonempty,Size shift,
                       const Slot64* bases,std::vector<Slot64>& dst) {
        Size count=0;
        with_scratch([&](Team&,Worker& w) {
            ByteTrees input{words,{},{},nullptr};
            input.words=words.size()/8;
            input.index(w,tail,nonempty,bases!=nullptr,
                [bases,shift,&dst,&count](Worker& r,const ByteTrees& op,Size n){
                    count=n;
                    if(bases && n && !(n>>63)) {
                        const auto before=dst.size();
                        dst.resize(before+n);
                        op.expand(r,bases,dst.data()+before,n,shift,[](Worker&){});
                    }
                });
        });
        return count;
    }
};
} // namespace cca::tiles
