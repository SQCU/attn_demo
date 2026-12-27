// Array maps over the very same mapped slabs as the sparse field kernels.
#pragma once
#include "tile_cohort.h"
#include <tuple>

namespace cca::tiles {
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
    template<class T> void set(Worker& w,unsigned i,T* p,Size n,mesh_tile_dtype type,bool input) {
        if(!n) return;
        representable&=n<=UINT32_MAX;
        const auto view=borrow(w.team->pages(),p,n,1,sizeof(T),type,input?source_slab:target_slab);
        args.port[i]={view,p};
    }
    void input(Worker& w,unsigned i,const void* data,Size n) {
        set(w,i,static_cast<const Byte*>(data),n,TILE_U8,true);
    }
    void output(Worker& w,unsigned i,void* data,Size n) {
        set(w,i,static_cast<Byte*>(data),n,TILE_U8,false);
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
            Size lo=k*band;
            const Size hi=std::min(lo+band,grid.size);
            const auto plan=[&](Size stop){
                auto stripe=*view;
                const Size start=lo*stripe.row_threads;
                stripe.args.shape[4]=start;
                stripe.threads=std::min(stop*stripe.row_threads,view->threads)-start;
                auto sub=grid;
                sub.size=stop-lo;
                sub.group=std::min(sub.size,sub.group);
                auto share=[&](Size total) {
                    return Size((__uint128_t(total)*stop)/grid.size-(__uint128_t(total)*lo)/grid.size);
                };
                Demand d=op;
                d.lanes=share(op.lanes);d.bytes=share(op.bytes);d.ops=share(op.ops);
                d.parallelism=std::min(sub.groups(),q.team->size());
                d.columns=ceil_div(stripe.threads,32)*width;
                return std::tuple{stripe,d,sub};
            };
            while(lo<hi) {
                auto large=plan(hi);
                auto end=std::min(lo+limit,hi);
                auto small=plan(end);
                auto r=devices().pool.route(std::get<1>(large),&std::get<1>(small));
                const bool cut=r.engine==Engine::Ane && end!=hi;
                auto& [stripe,d,sub]=cut?small:large;
                if(cut) std::atomic_ref<Size>(*pending).fetch_add(1,std::memory_order_relaxed);
                stripe.dispatch(q,r,d,sub,[=](Worker& t,Size i){f(t,i+lo);},
                    [=](Worker& t){t.arrived(*pending,done);});
                if(!cut) return;
                lo=end;
            }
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
    static void apply(const Pages& slab,mesh_tile x,mesh_tile,Range rows) {
        auto& run=*row<RankRun>(slab,x,0);
        auto* p=reinterpret_cast<Size*>(slab.data()+run.values);
        auto* parents=reinterpret_cast<Size*>(slab.data()+run.parents);
        for(Size j=rows.lo;j<rows.hi;++j) {
            const auto stop=std::min<Size>(run.count,(j+1)*32);
            Size sum=Down?parents[j]:0,fault=0;
            for(auto i=j*32;i<stop;++i) {
                const Size v=p[i];
                if(!Down && (run.flags&1) && v>>63) fault=std::max(fault,v);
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
            auto x=borrow(slab,v,1,sizeof(RankRun)/8,8,TILE_I64);
            x.rows=Slot32(m);x.stride_r=0;
            RowPool::offer(w,Down?Kernel::Rebase:Kernel::Locate,apply<Down>,x,length,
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
    v.set(w,0,src.data(),n,TILE_I16,true);
    if(write) v.set(w,1,y.data(),n,TILE_I16,false);
    v.set(w,2,x.data(),m,TILE_I16,false);
    if(write) v.set(w,3,scopes.data(),m,TILE_I16,false);
    v.set(w,4,weight.data(),n,TILE_F32,false);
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
} // namespace cca::tiles
