#pragma once
#include "rows.h"
#include "tile_engram.h"

namespace cca::air {
// A change at action i controls [i,next). Search the compressed
// predecessor relation directly, even if the destination aliases IDs.
template<int Phase> void scope_runs(Region& r) {
    r.array<Phase>({TY_GI64,TY_GI64,TY_GI16},2);
    V cfg=r.arg(0),i=r.gid().u64()+cfg.load(4),changes=r.arg(1);
    V start=(i&~uint64_t(31))+cfg.load(1),n=cfg.load(0);
    // One predecessor per 32-byte interval. There can be at most
    // one change per address after the zero-extent rules have run.
    V first=r.loop(std::array{r.u64(0),n},
        [&](auto p){return p[0]+1<p[1];},[&](auto p){
            V mid=(p[0]+p[1])>>1,admitted=changes.load(mid*2)<=start;
            return std::array{choose(admitted,mid,p[0]),choose(admitted,p[1],mid)};
        })[0];
    V lane=r.lane(),j=first+lane.u64();
    V at=changes.load(min(n-1,j)*2)-start;
    V mask=unite(choose((j<n)&(at<32)&(lane!=0),1<<(at.u32()&31),0));
    V k;
    if constexpr(!Phase) k=pop(mask&((1<<lane)|((1<<lane)-1)));
    else {
        k=Rank32<Phase>(r).sum((mask>>lane)&1);
        if constexpr(Phase==1) return;
    }
    r.when(i<cfg.load(2),[&]{r.arg(2).store(i,changes.load((first+k.u64())*2+1).u16());});
}
// Five binary unions per dispatch. The leaf level reads the compact
// tags, all later levels operate on one word per complete predecessor set.
template<int Phase> void scope_presence(Region& r) {
    r.array<Phase>({TY_GI64,TY_GI16,TY_GI64},2);
    Rank32<Phase> scan(r);
    V shape=r.arg(0),tags=r.arg(1),tree=r.arg(2);
    V n=shape.load(0),base=shape.load(1),i=r.gid().u64()+shape.load(4),lane=r.lane();
    V one=r.u64(1),zero=r.u64(0);
    V column=(r.gid()>>5).u64()*64;
    // A pair of scope bits forms a radix-32 digit. Sixteen such
    // digits sum to at most 528. Interval sums recover every subset
    // union, even for repeated entries in the same scope slot.
    if constexpr(Phase==2) {
        V depth=r.u32(5);
        for(unsigned d=1;d<=4;++d) depth=choose(lane>=(1u<<d),depth.literal(5-d),depth);
        V lo=(lane<<depth)-32,hi=lo+(1<<depth)-1;
        V start=i-lane.u64();
        r.when((lane!=0)&(start+hi.u64()<base),[&]{
            V mask=r.loop(std::array{zero,zero},[&](auto x){return x[0]<32;},[&](auto x){
                V pos=column+x[0]*2;
                V last=scan.read(pos+(hi>>4).u64(),hi&15);
                V prev=r.where((lo&15)!=0,r.u32(0),[&]{return scan.read(pos+(lo>>4).u64(),(lo-1)&15);});
                // The 32-entry root takes the union of the two halves.
                V value=last-prev;
                V bits=((value&31)!=0).u64()|(((value>>5)!=0).u64()<<1);
                V found=r.where(depth==5,bits,[&]{
                    V left=scan.read(pos,r.u32(15));
                    return bits|((left&31)!=0).u64()|(((left>>5)!=0).u64()<<1);
                });
                return std::array{x[0]+1,x[1]|(found<<(x[0]*2))};
            })[1];
            tree.store((base+start+lo.u64())>>depth.u64(),mask);
        });
        return;
    }
    V mask=r.where(i<base,zero,[&]{
        return r.either(shape.load(2)!=0,[&]{
            auto word=r.loop(std::array{i<<5,zero},[&](auto x){
                return (x[0]<n)&(x[0]<((i+1)<<5));
            },[&](auto x){
                V slot=tags.load(x[0]).u64()&63;
                return std::array{x[0]+1,x[1]|(one<<slot)};
            })[1];
            tree.store(base+i,word);
            return std::array{word};
        },[&]{return std::array{tree.load(base+i)};})[0];
    });
    if constexpr(Phase==1) {
        r.loop(std::array{zero},[&](auto x){return x[0]<32;},[&](auto x) {
            V bits=mask>>(x[0]*2),digit=(bits&1)|((bits&2)<<4);
            scan.send(column+x[0]*2+(lane>>4).u64(),lane&15,digit);
            return std::array{x[0]+1};
        });
        return;
    }
    for(unsigned d=1;d<=16;d*=2) {
        V other=shuffle(mask.u32(),lane^d).u64()|(shuffle((mask>>32).u32(),lane^d).u64()<<32);
        mask=mask|other;
        r.when((base>d)&(i<base)&((lane&(2*d-1))==0),[&]{
            tree.store((base+i)>>std::bit_width(2*d-1),mask);
        });
    }
}

inline V earlier_slot(Region& r,V tree,V leaves,V p,V bit) {
    V zero=r.u64(0);
    auto found=r.loop(std::array{leaves+(p>>5),zero},[&](auto x){
        return (x[0]>1)&(x[1]==0);
    },[&](auto x){
        V prev=x[0]-1;
        V match=r.where((x[0]&1)!=0,zero,[&]{return tree.load(prev)&bit;});
        return std::array{x[0]>>1,choose(match!=0,prev,0)};
    })[1];
    return r.where(found!=0,zero,[&]{
        auto leaf=r.loop(std::array{found},[&](auto x){return x[0]<leaves;},[&](auto x){
            V child=x[0]<<1;
            return std::array{child+((tree.load(child+1)&bit)!=0).u64()};
        })[0];
        return (leaf-leaves+1)<<5;
    });
}

template<int Phase> void engram_keys(Region& r) {
    r.array<Phase>({TY_GI64,TY_GI16,TY_GI16,TY_GI64,TY_GI64,TY_GI64,TY_GI64,TY_GI32},4);
    Rank32<Phase> rank(r);
    V cfg=r.arg(0),ids=r.arg(1),scopes=r.arg(2),tree=r.arg(3);
    V column=r.gid().u64(),t=column+cfg.load(4);
    V tag=scopes.load(t).u64(),slot=tag&63,bit=r.u64(1)<<slot;
    V leaves=cfg.load(1),divisor=max(cfg.load(2),r.u64(1));
    // Project the nearest sixteen candidate edges into two bytes.
    // An older incarnation in the same slot is a boundary. It must
    // remain visible in the ballot even though its full tag differs.
    if constexpr(Phase==1) {
        r.loop(std::array{r.u64(0)},[&](auto x){return x[0]<16;},[&](auto x) {
            V delta=x[0]+1,p=choose(t>=delta,t-delta,0);
            V same=(t>=delta)&((scopes.load(p).u64()&63)==slot);
            rank.send(column,x[0],choose(same,1<<(x[0]&7),0));
            return std::array{delta};
        });
        return;
    }
    std::array initial{t,r.u32(0),r.u64(0x30001),r.u64(0x30002)};
    if constexpr(Phase==2) {
        V lo=rank.read(column,r.u32(7));
        V near=lo|((rank.read(column,r.u32(15))-lo)<<8);
        auto recent=r.loop(std::array{near,initial[1],initial[2],initial[3],max(t,r.u64(16))-16},
            [&](auto x){return (x[0]!=0)&(x[1]<2);},[&](auto x) {
                V p=t-pop((x[0]&(0-x[0]))-1).u64()-1;
                V hit=scopes.load(p).u64()==tag,id=ids.load(p).u64();
                return std::array{choose(hit,x[0]&(x[0]-1),0),x[1]+hit.u32(),
                    choose(hit&(x[1]==0),id,x[2]),choose(hit&(x[1]==1),id,x[3]),
                    choose(hit,x[4],0)};
            });
        initial={recent[4],recent[1],recent[2],recent[3]};
    }
    auto state=r.loop(initial,
        [&](auto x){return (x[0]!=0)&(x[1]<2);},[&](auto x){
            V edge=r.where((x[0]&31)==0,x[0],[&]{return earlier_slot(r,tree,leaves,x[0],bit);});
            V p=choose(edge!=0,edge-1,0),key=scopes.load(p).u64();
            V same=(key&63)==slot,hit=(edge!=0)&(key==tag),id=ids.load(p).u64();
            return std::array{choose(same&(hit==0),0,p),x[1]+hit.u32(),
                choose(hit&(x[1]==0),id,x[2]),choose(hit&(x[1]==1),id,x[3])};
        });
    auto prior=[&](V a,unsigned k,unsigned sentinel) {
        return choose(t>=k,a.load(choose(t>=k,t-k,0)).u64(),sentinel+k);
    };
    std::array<V,9> h{ids.load(t).u64(),prior(ids,1,0x10000),prior(ids,2,0x10000),
        prior(ids,3,0x10000),tag,prior(scopes,1,0x20000),prior(scopes,2,0x20000),state[2],state[3]};
    std::array<V,24> keys;
    tiles::engram::keys(h,[&](unsigned i,V v){
        keys[i]=v;
        if(i<12) r.arg(4).store(t*12+i,v);
        else if(i<20) r.arg(5).store(t*8+(i-12),v);
        else r.arg(6).store(t*4+(i-20),v);
    });
    V mask=divisor-1;
    r.when((divisor&mask)==0,[&]{
        for(unsigned i=0;i<24;++i) r.arg(7).store(t*24+i,(keys[i]&mask).u32());
    });
    r.when((divisor&mask)!=0,[&]{
        for(unsigned i=0;i<24;++i) r.arg(7).store(t*24+i,(keys[i]%divisor).u32());
    });
}
} // namespace cca::air
