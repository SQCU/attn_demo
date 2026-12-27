#pragma once
#include "dictionary.h"
#include "product.h"
#include "rows.h"

namespace cca::air {
// One warp per exit column. Each lane holds the two vertices i and i+32
// of the same 64-start word. Frontier k adds exactly the starts which can
// first reach this exit in k dictionary entries. A start beyond the word
// is a through edge, never a new byte read. There is no document scan.
struct Frontiers : Spelling {
    using Record=std::array<V,4>;  // selected starts, numeric starts, signed credit
    using State=std::array<V,9>;
    V start,width,stop,entries,score,zero;
    explicit Frontiers(Region& k,V shape,V b):Spelling(k) {
        V input=r.arg(2).addr(shape.load(0)>>3);
        size=input.load(0);
        src=r.arg(3).addr(input.load(1));
        parts=r.arg(2).addr(input.load(2)>>3);
        index=r.arg(2).addr(input.load(3)>>3);
        fragmented=(input.load(4)>>33)!=0;
        entries=input.load(4).u32();reverse=((input.load(4)>>32)&1)!=0;
        pairs=r.arg(4);arcs=r.arg(5);children=r.arg(6);off=r.arg(7);
        score=off.as(TY_GI64).addr((entries+2)&~1u);
        start=shape.load(1);width=(shape.load(4)>>32).u32();
        stop=width+b;zero=r.u64(0);
    }
    Record advance(State x,unsigned base,V i,V head) {
        V unsettled=(i<width)&(x[base]==0),bit=r.u64(1)<<i.u64();
        // Visit all terminals in increasing length, comparing exact
        // credits only within the current count frontier.
        auto y=r.loop(std::array{r.u32(1),unsettled.u32(),zero,zero,zero,zero},
            [&](auto t){return unite(t[1])!=0;},[&](auto t) {
                auto [k,node,mask,numeric,lo,hi]=t;
                V end=i+k,b=end&31,inside=end<width;
                Record suffix;
                for(unsigned j=0;j<4;++j) {
                    V v=choose(end<32,Paths::move(x[j],b),Paths::move(x[j+4],b));
                    suffix[j]=choose(inside,v,0);
                }
                V atom=k==1,id=choose(atom,r.u32(0),terminal(node));
                V valid=(node!=0)&(atom|(id!=0))&((end==stop)|(suffix[0]!=0));
                V low=choose(reverse,zero,score.load(id*2))+suffix[2];
                V high=choose(reverse,zero,score.load(id*2+1))+suffix[3]+(low<suffix[2]).u64();
                V normal=atom|((off.load(entries+1+id)&1)!=0);
                V sign=r.u64(1)<<63;
                V better=((high^sign)>(hi^sign))|((high==hi)&((low>lo)|((low==lo)&normal)));
                V take=valid&((mask==0)|better);
                V next=r.where((node!=0)&(atom==0)&(start+end.u64()<size)&(end<stop),r.u32(0),
                               [&]{return child(node,byte(start+end.u64()));});
                next=choose(atom&unsettled,head,next);
                return std::array{k+1,next,choose(take,bit|suffix[0],mask),
                                  choose(take,choose(normal,zero,bit)|suffix[1],numeric),
                                  choose(take,low,lo),choose(take,high,hi)};
            });
        Record z;
        for(unsigned j=0;j<4;++j) z[j]=choose(unsettled,y[2+j],x[base+j]);
        return z;
    }
    V first(V i) {
        return r.where((i<width)&(start+i.u64()+1<size),r.u32(0),[&]{
            V p=start+i.u64();
            return root(byte(p),byte(p+1));
        });
    }
    void column(V p,V cols,V shape) {
        V lane=r.lane(),u=first(lane),v=first(lane+32);
        auto solution=r.loop(State{zero,zero,zero,zero,zero,zero,zero,zero,r.u64(1)},
            [&](auto x){return x[8]!=0;},[&](auto x) {
                auto a=advance(x,0,lane,u),b=advance(x,4,lane+32,v);
                V changed=unite(((x[0]!=a[0])|(x[4]!=b[0])).u32());
                return State{a[0],a[1],a[2],a[3],b[0],b[1],b[2],b[3],changed.u64()};
            });
        V n=shape.load(4).u32(),dst=r.arg(2).addr(shape.load(2)>>3);
        V choices=r.arg(2).addr(shape.load(3)>>3);
        r.loop(std::array{r.u32(0)},[&](auto t){return t[0]<n;},[&](auto t) {
            V i=t[0]+lane,k=i*cols+p;
            auto fetch=[&](unsigned j) {
                return choose(i<64,choose(i<32,solution[j],solution[j+4]),0);
            };
            r.when(i<n,[&]{
                V mask=fetch(0),present=(mask!=0)|(i==stop);
                choices.store(k*2,mask);choices.store(k*2+1,fetch(1));
                dst.store(k*4,fetch(2));dst.store(k*4+1,fetch(3));
                dst.store(k*4+2,pop(mask));
                dst.store(k*4+3,choose(present,zero,65535));
            });
            return std::array{t[0]+32};
        });
    }
    static void solve(Region& r) {
        r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI8,TY_GI16,TY_GI32,TY_GI32,TY_GI32},2);
        auto [cell,shape]=Paths::locate(r);
        V cols=shape.load(5).u32();
        r.when(cell<cols,[&]{Frontiers(r,shape,cell).column(cell,cols,shape);});
    }
};
// One range of up to 32 already solved words, or a selected port pair.
// A tile may have no starts at all when one edge spans an entire word.
template<int Phase> void rank_starts(Region& r) {
    Rank32<Phase> a(r,sizeof(tiles::WordRank)/8);
    V u=a.slab.addr(a.row),i=a.lane;
    V n=u.load(2).u32(),base=(u.load(2)>>32).u32();
    V one=(u.load(3)>>32)!=0,at=(u.load(0)>>3)+2*i.u64();
    V mask=r.where(i<n,r.u64(0),[&]{
        return a.slab.load(choose(one,u.load(1)>>3,at));
    });
    V size=pop(mask).u32(),end=a.sum(size);
    if constexpr(Phase!=1) r.when(i<n,[&] {
        V tail=choose(one,u.load(3).u32(),(a.slab.load(at+1)>>32).u32());
        a.slab.store(at,mask);
        a.slab.store(at+1,(base+end-size).u64()|(tail.u64()<<32));
    });
}
} // namespace cca::air
