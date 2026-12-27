#pragma once
#include "builder.h"
#include "tile_engram.h"

namespace cca::air {
// A change at action i controls [i,next). Search the compressed
// predecessor relation directly, even if the destination aliases IDs.
inline void scope_runs(Region& r) {
    r.init({TY_GI64,TY_GI64,TY_GI16},2);
    V i=r.gid().u64()+r.arg(0).load(1),changes=r.arg(1);
    auto cut=r.loop(std::array{r.u64(0),r.arg(0).load(0)},
        [&](auto p){return p[0]+1<p[1];},[&](auto p){
            V mid=(p[0]+p[1])>>1,admitted=changes.load(mid*2)<=i;
            return std::array{choose(admitted,mid,p[0]),choose(admitted,p[1],mid)};
        });
    r.arg(2).store(r.gid(),changes.load(cut[0]*2+1).u16());
}
// Five binary unions per dispatch. The leaf level reads the compact
// tags, all later levels operate on one word per complete predecessor set.
inline void scope_presence(Region& r) {
    r.init({TY_GI64,TY_GI16,TY_GI64},2);
    V shape=r.arg(0),tags=r.arg(1),tree=r.arg(2);
    V n=shape.load(0),base=shape.load(1),i=r.gid().u64(),lane=r.lane();
    V one=r.u64(1),zero=r.u64(0);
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

inline void engram_keys(Region& r) {
    r.init({TY_GI64,TY_GI16,TY_GI16,TY_GI64,TY_GI64,TY_GI64,TY_GI64,TY_GI32},4);
    V cfg=r.arg(0),ids=r.arg(1),scopes=r.arg(2),tree=r.arg(3);
    V t=r.gid().u64(),tag=scopes.load(t).u64(),slot=tag&63,bit=r.u64(1)<<slot;
    V leaves=cfg.load(1),divisor=max(cfg.load(2),r.u64(1));
    auto state=r.loop(std::array{t,r.u32(0),r.u64(0x30001),r.u64(0x30002)},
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
