// Array maps over the very same mapped slabs as the sparse field kernels.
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

struct Vectors {
    Arrays args;
    Size threads;
    bool representable=true;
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
    template<class F,class Done>
    void map(Worker& w,Demand demand,Grid grid,F f,Done done) const {
        demand.shared&=representable && threads<=UINT32_MAX;
        demand.parallelism=std::min(grid.groups(),w.team->size());
        devices().pool.map(w,demand,[=](Worker& q,auto publish) {
            map_tiles(q,grid,f,publish);
        },[this,demand](Worker& q,Engine e,auto publish) {
            auto* a=q.output.make<Arrays>(args);
            for(auto& p:a->port) p=bind_port(q,p.view,p.pointer);
            Operation op{demand.kind,nullptr,0,demand.lanes};
            op.arrays=a;op.rows=threads;op.engine=e;
            devices().apply(q,a->port[0].view,a->port[1].view,op,
                [publish](Worker& r,const Operation&){publish(r);});
        },done);
    }
};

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
        v.threads=size;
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
} // namespace cca::tiles
