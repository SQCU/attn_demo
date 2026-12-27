#pragma once
#include "builder.h"

namespace cca::air {
inline void transfer(Region& r) {
    r.init({TY_GI64,TY_GI8,TY_GI8,TY_GI16,TY_GI8},2);
    V flags=r.arg(0).load(0),i=r.gid();
    r.when((flags&1)!=0,[&]{r.arg(2).store(i,r.arg(1).load(i));});
    r.when(((flags&2)!=0)&((i&1)==0),[&]{
        r.arg(3).store(i>>1,r.arg(0).load(1).u16());
    });
}

// Shift by a single action. The target belongs to this lane and its
// following input inherits the same key. A cut only changes its weight.
inline void targets(Region& r) {
    r.init({TY_GI64,TY_GI16,TY_GI16,TY_GI16,TY_GI16,TY_GI32},2);
    V cfg=r.arg(0),i=r.gid(),key=cfg.load(0),skip=cfg.load(1),n=cfg.load(2);
    V id=r.arg(1).load(i),materialize=cfg.load(3)!=0;
    r.when(materialize,[&]{r.arg(2).store(i,id);});
    r.when(i.u64()<n,[&]{
        r.arg(3).store(i,id);
        r.when(materialize,[&]{r.arg(4).store(i,key.u16());});
    });
    r.arg(5).store(i,choose(i.u64()>=skip,r.u32(0x3f800000),0));
}

// A 32-lane group keeps two bins per lane. The bit planes of the
// first significant bit give both the membership of a bin and all
// earlier sites in the same bin. No atomics or dense site directory.
template<bool Scatter>
void planes(Region& r) {
    r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI64,TY_GI64},Scatter?3:2);
    V shape=r.arg(0),input=r.arg(1),counts=r.arg(2),sites=r.arg(3),values=r.arg(4);
    V row=(r.gid()>>5).u64(),lane=r.lane(),bit=1<<lane;
    V size=shape.load(0),grain=shape.load(1),left=row*grain,right=min(left+grain,size);
    V minimum=shape.load(2).u32();
    auto end=r.loop(std::array{left,r.u32(0),r.u32(0)},
        [&](auto x){return x[0]<right;},[&](auto x) {
            V i=x[0]+lane.u64();
            V v=r.where(i<right,r.u64(0),[&]{return input.load(i);});
            V sign=v.ashr(63),bits=(v^sign)-sign;
            for(unsigned d=1;d<=32;d*=2) bits=bits|(bits>>d);
            V level=pop(bits).u32()-1;
            V live=unite(choose(v!=0,bit,0)),bin=live,peers=live;
            V high;
            for(unsigned k=0;k<6;++k) {
                V domain=(level&(1u<<k))!=0;
                V occupancy=unite(choose(domain,bit,0));
                if(k==5) high=occupancy;
                else bin=bin&choose((lane&(1u<<k))!=0,occupancy,occupancy^0xffffffffu);
                if constexpr(Scatter)
                    peers=peers&choose(domain,occupancy,occupancy^0xffffffffu);
            }
            if constexpr(Scatter) {
                V a=shuffle(x[1],level&31),b=shuffle(x[2],level&31);
                V offset=choose(level<32,a,b)+pop(peers&(bit-1));
                r.when((v!=0)&(level>=minimum),[&]{
                    V base=counts.load(shape.load(3)+level.u64())+counts.load(row*64+level.u64());
                    V at=base+offset.u64();
                    sites.store(at,i);values.store(at,v);
                });
            }
            return std::array{x[0]+32,x[1]+pop(bin&(high^0xffffffffu)),x[2]+pop(bin&high)};
        });
    if constexpr(!Scatter) {
        counts.store(row*64+lane.u64(),end[1].u64());
        counts.store(row*64+32+lane.u64(),end[2].u64());
    }
}
} // namespace cca::air
