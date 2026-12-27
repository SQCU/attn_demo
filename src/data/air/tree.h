// The support tree is in breadth-first order. Starting at a root,
// each population rank names a child word, then a byte. A missing
// parent ends the lookup without touching any of its implicit children.
#pragma once
#include "rows.h"
#include "tile_bits.h"

namespace cca::air {
struct Tree {
    Region& r;
    V shape,roots,wire,local,blocks;
    explicit Tree(Region& r):r(r),shape(r.arg(0)),roots(r.arg(1)),
        wire(r.arg(2)),local(r.arg(3)),blocks(r.arg(4)) {}
    template<int Phase=0> static void init(Region& r,int reads) {
        r.array<Phase>({TY_GI64,TY_GI64,TY_GI8,TY_GI16,TY_GI64,TY_GI8,TY_GI8},reads);
    }
    static constexpr unsigned pitch=sizeof(tiles::ByteRoot)/8;
    V owner(V pos,unsigned axis) {
        auto found=r.loop(std::array{r.u64(0),shape.load(0)},
            [&](auto a){return a[0]+1<a[1];},[&](auto a){
                V mid=(a[0]+a[1])>>1,inside=roots.load(mid*pitch+axis)<=pos;
                return std::array{choose(inside,mid,a[0]),choose(inside,a[1],mid)};
            });
        return roots.addr(found[0]*pitch);
    }
    V word(V t,V index) {
        return r.where(t.load(7)!=0,t.load(6),[&]{
            return wire.addr(t.load(3)).as(TY_GI64).load(index);
        });
    }
    V rank(V i) {return blocks.load(i>>5)+local.load(i).u64();}
    std::array<V,2> survey(V i) {
        auto& x=*this;
        V live=i<x.shape.load(1);
        V raw=x.shape.load(0)==0;
        V value=r.where(live,r.u64(0),[&]{
            return r.either(raw,[&]{
                return std::array{x.wire.as(TY_GI64).load(i)};
            },[&]{
                V t=x.owner(i,0);
                return std::array{x.word(t,i-t.load(0))};
            })[0];
        });
        V flags=x.shape.load(2),last=i+1==x.shape.load(1);
        V exceeds=last&((value&(x.shape.load(3)^UINT64_MAX))!=0);
        V invalid=live&raw&((((flags&1)!=0)&(value==0))|exceeds);
        V faults=unite(choose(invalid,1<<r.lane(),0));
        V first=(i&~uint64_t(31))+pop((faults&(0-faults))-1).u64();
        return {pop(value).u32(),choose(faults!=0,first^UINT64_MAX,0)};
    }
    static void inventory(Region& r) {
        init(r,3);
        Tree x(r);
        V i=r.gid().u64()+x.shape.load(4),live=i<x.shape.load(1),flags=x.shape.load(2);
        auto [count,fault]=x.survey(i);
        V start=exclusive(count);
        V sum=choose(fault!=0,fault,(start+count).u64());
        r.when(live&((flags&2)!=0),[&]{x.local.store(i,start.u16());});
        r.when(r.lane()==31,[&]{x.blocks.store(i>>5,sum);});
    }
    template<int Phase> static void sites(Region& r) {
        r.array<Phase>({TY_GI64,TY_GI64,TY_GI64,TY_GI16,TY_GI64,TY_GI64},5);
        V row=(r.gid().u64()+r.arg(0).load(4))>>5,lane=r.lane().u64()*2;
        V bases=r.where(r.arg(0).load(1)==0,row*64,[&]{return r.arg(1).load(row);});
        V mask=r.arg(2).load(row);
        V first=Rank32<Phase>(r).pair_begin(mask);
        if constexpr(Phase==1) return;
        V begin=r.arg(3).load(row).u64()+r.arg(4).load(row>>5)+first;
        for(unsigned h:{0,1}) {
            V k=lane+h,bit=r.u64(1)<<k;
            r.when((mask&bit)!=0,[&]{
                V pos=begin+((mask>>lane)&h);
                r.arg(5).store(pos,bases+(k<<r.arg(0).load(0)));
            });
        }
    }
    template<int Phase> static void read(Region& r) {
        init<Phase>(r,6);
        Tree x(r);
        V row=(r.gid().u64()+x.shape.load(4))>>5,t=x.owner(row,1),lane=r.lane().u64()*2;
        V first=t.load(0),base=(row-t.load(1))<<6,origin=x.rank(first);
        V zero=r.u64(0),one=r.u64(1);
        auto end=r.loop(std::array{t.load(7),zero,x.word(t,zero)},
            [&](auto a){return (a[0]!=0)&(a[2]!=0);},[&](auto a){
                auto [shift,j,mask]=a;
                V bit=one<<((base>>shift)&63);
                V child=tiles::first_child(x.rank(first+j),origin)+pop(mask&(bit-1));
                return r.where((mask&bit)!=0,std::array{zero,zero,zero},[&]{
                    return std::array{shift-6,child,x.word(t,child)};
                });
            });
        V values=t.load(5)+tiles::first_child(x.rank(first+end[1]),origin)-t.load(4);
        V mask=end[2],limit=t.load(2),dest=t.load(8)>>1,prior=t.load(8)&1;
        V pair=Rank32<Phase>(r).pair_begin(mask);
        if constexpr(Phase==1) return;
        for(unsigned h:{0,1}) {
            V local=base+lane+h,at=dest+local,bit=one<<(lane+h);
            r.when(local<limit,[&]{
                V value=r.where((mask&bit)!=0,r.u32(0),[&]{
                    return x.wire.load(values+pair+((mask>>lane)&h)).u32();
                });
                V inherited=r.where((prior!=0)&(at<x.shape.load(2)),r.u32(0),[&]{
                    return r.arg(5).load(at).u32();
                });
                r.arg(6).store(at,(value^inherited).u8());
            });
        }
    }
};
} // namespace cca::air
