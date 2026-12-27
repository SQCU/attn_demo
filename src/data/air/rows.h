#pragma once
#include "builder.h"
#include "tile_bits.h"

namespace cca::air {
// The same inclusive integer sum in registers or in two adjacent
// 16-channel columns. Each local sum must be at most 2048. Column
// groups can share a surface with other operations and page sets.
template<int Phase> struct Rank32 {
    Region& r;
    V lane,row,slab,base,plane,pitch,origin;
    explicit Rank32(Region& r):r(r),lane(r.lane()) {
        if constexpr(Phase) {
            pitch=r.arg(0).load(5);plane=r.arg(8);origin=r.u64(0);
            base=(lane&15).u64()*pitch+(lane>>4).u64();
        }
    }
    Rank32(Region& r,unsigned stride,bool external=false):r(r) {
        if constexpr(Phase==0) {
            if(external) r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI8},2);
            else r.init({TY_GI64,TY_GI64,TY_GI64},2);
        } else {
            if(external) r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI32,TY_GF16,TY_GI8},2);
            else r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI32,TY_GF16},2);
        }
        lane=r.lane();
        V i=r.gid()>>5;
        slab=r.arg(2);
        if constexpr(Phase==0) {
            if(stride) row=packed_row(r,i,stride);
            else {
                V p=span_rank(r,i)*2;
                row=r.arg(1).load(p);
                origin=r.arg(1).load(p+1);
            }
        } else {
            V p=span_rank(r,i)*2;
            row=r.arg(1).load(p)+i.u64()*stride;
            origin=r.arg(1).load(p+1);
            pitch=r.arg(3).load(0).u64();plane=r.arg(4);
            base=(lane&15).u64()*pitch+(lane>>4).u64();
        }
    }
    V column(V index,V channel) const {
        return origin+index.u64()+pitch*channel.u64();
    }
    void send(V index,V channel,V value) const {
        plane.store(column(index,channel),value.u16().convert(TY_F16));
    }
    V read(V index,V channel) const {
        return plane.load(column(index,channel)).convert(TY_I16).u32();
    }
    // One column per bin per 512 sites. Every slot holds the number
    // of hits in one 32-lane ballot. The inclusive sum is at most 512.
    template<unsigned Bins> void ballot(V bin,V item,V count) const {
        send(bin+(item.u64()>>9)*Bins,(item>>5)&15,count);
    }
    template<unsigned Bins> V included(V bin,V item) const {
        return read(bin+(item.u64()>>9)*Bins,(item>>5)&15);
    }
    template<unsigned Bins> V before(V bin,V item) const {
        return r.where((item&511)!=0,r.u32(0),[&]{return included<Bins>(bin,item-32);});
    }
    template<unsigned Bins> V advance(V bin,V item) const {
        return choose((item&511)==480,included<Bins>(bin,item),0);
    }
    // Lane j owns (2j,2j+1). A single prefix on the population
    // of the pair gives both byte ranks by a one-bit correction.
    V pair_begin(V mask) {
        V shift=lane.u64()*2;
        if constexpr(!Phase) return pop(mask&((r.u64(1)<<shift)-1));
        V count=pop((mask>>shift)&3).u32();
        return (sum(count)-count).u64();
    }
    V sum(V x,unsigned field=0,unsigned fields=1) {
        return sum_at(x,(r.gid()>>5).u64()*(2*fields)+2*field);
    }
    V sum_at(V x,V offset) {
        if constexpr(Phase==0) return exclusive(x)+x;
        else {
            V j=base+offset;
            if constexpr(Phase==1) {
                plane.store(j,x.u16().convert(TY_F16));
                return x;
            } else {
                V local=plane.load(j).convert(TY_I16).u32();
                return local+choose(lane>=16,shuffle(local,r.u32(15)),0);
            }
        }
    }
};
} // namespace cca::air
