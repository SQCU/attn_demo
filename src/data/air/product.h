#pragma once
#include "builder.h"

namespace cca::air {
// A transfer cell is a pair of boundary states. Thirty-two lanes
// enumerate the shared states and contract the exact lexicographic
// order (count, -credit, left order, right order, shared state).
// Credit is a signed 128-bit integer, least-significant limb first.
struct Paths {
    using Record=std::array<V,4>;
    static V move(V x,V lane) {
        if(x.v.ty==TY_I32) return shuffle(x,lane);
        return shuffle(x.u32(),lane).u64()|(shuffle((x>>32).u32(),lane).u64()<<32);
    }
    static Record best(Record a,Record b) {
        auto [na,ha,la,oa]=a;
        auto [nb,hb,lb,ob]=b;
        V win=(na<nb)|((na==nb)&((ha>hb)|((ha==hb)&((la>lb)|((la==lb)&(oa<ob))))));
        return {choose(win,na,nb),choose(win,ha,hb),choose(win,la,lb),choose(win,oa,ob)};
    }
    struct Cell {
        V cell,shape;
    };
    static Cell locate(Region& r) {
        V index=r.gid()>>5,part=span_rank(r,index)*2,table=r.arg(1);
        V shape=r.arg(2).addr(table.load(part));
        return {index-table.load(part+1).u32(),shape};
    }
    template<int Phase=0> static Cell init(Region& r) {
        if constexpr(Phase==0) r.init({TY_GI64,TY_GI64,TY_GI64},2);
        else r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI32,TY_GF16},Phase==1?4:2);
        return locate(r);
    }
    static void compose(Region& r) {
        auto [cell,shape]=init(r);
        V lane=r.lane(),slab=r.arg(2);
        V inner=(shape.load(4)>>32).u32(),cols=shape.load(5).u32();
        V row=cell/cols,col=cell%cols;
        V left=slab.addr(shape.load(0)>>3),right=slab.addr(shape.load(1)>>3);
        V result=slab.addr(shape.load(2)>>3);
        V sign=r.u64(1)<<63;
        const Record zero{r.u64(UINT64_MAX),r.u64(0),r.u64(0),r.u32(UINT32_MAX)};
        auto out=r.loop(std::array{r.u32(0),zero[0],zero[1],zero[2],zero[3]},
            [&](auto x){return x[0]<inner;},[&](auto x) {
                V k=x[0]+lane;
                auto pair=r.where(k<inner,zero,[&]{
                    V l=(row*inner+k)*4,ri=(k*cols+col)*4;
                    V a=left.load(l),b=right.load(ri),lo=a+b;
                    V hi=left.load(l+1)+right.load(ri+1)+(lo<a).u64();
                    V count=left.load(l+2)+right.load(ri+2);
                    V i=left.load(l+3).u32()&65535,j=right.load(ri+3).u32()&65535;
                    V valid=(i!=65535)&(j!=65535);
                    V tie=((i*128+j)<<16)|k;
                    return Record{choose(valid,count,zero[0]),hi^sign,lo,choose(valid,tie,zero[3])};
                });
                auto y=best(pair,{x[1],x[2],x[3],x[4]});
                return std::array{x[0]+32,y[0],y[1],y[2],y[3]};
            });
        Record v{out[1],out[2],out[3],out[4]};
        for(unsigned d=16;d;d>>=1) {
            Record other;
            for(unsigned i=0;i<4;++i) other[i]=move(v[i],lane^d);
            v=best(v,other);
        }
        r.when(lane==0,[&]{
            V valid=v[3]!=UINT32_MAX;
            V index=cell*4,order=v[3]>>16;
            V rank=choose((cols==1)&valid,r.u32(0),order);
            V info=choose(valid,(v[3]<<16)|rank,65535);
            result.store(index,choose(valid,v[2],0));
            result.store(index+1,choose(valid,v[1]^sign,0));
            result.store(index+2,choose(valid,v[0],0));
            result.store(index+3,info.u64());
            r.when(cols>1,[&]{slab.as(TY_GI32).store((shape.load(3)>>2)+cell.u64(),order);});
        });
    }
    // Each cell reads the immutable pair orders and writes only its
    // own row rank. Rank never depends on a sibling's new rank.
    // The earliest differing boundary ends the shorter of two tokens.
    // Their last common start identifies the longer token's preference
    // bit. Equal start sets differ at the terminal overhang itself.
    // The empty suffix at an incoming port has a single reachable exit.
    static V earlier(V x,V digits,V j,V y,V others,V k) {
        V diff=x^y,first=diff&(0-diff);
        V common=x&(first-1);
        for(unsigned s=1;s<64;s*=2) common=common|(common>>s);
        V start=common^(common>>1);
        V shorter=choose(diff==0,j<k,(x&first)!=0);
        V numeric=(choose(shorter,others,digits)&start)!=0;
        return shorter==numeric;
    }
    template<int Phase,bool Word=false> static void ordinal(Region& r) {
        auto [cell,shape]=init<Phase>(r);
        V lane=r.lane(),cols=shape.load(5).u32(),slab=r.arg(2);
        r.when(cols>1,[&]{
            V base=cell-cell%cols,own,words,digits;
            V order=slab.as(TY_GI32).addr(shape.load(3)>>2);
            if constexpr(Word) {
                words=slab.addr(shape.load(3)>>3);
                V present=(words.load(cell*2)!=0)|(cell/cols==(shape.load(4)>>32).u32()+cell%cols);
                own=choose(present,cell%cols,65535);
                digits=words.load(cell*2+1);
            } else own=order.load(cell);
            // One tensor column per cell requiring ordinal competition.
            // Each residue class j mod 16 has at most eight competitors.
            V rank,column,pitch;
            if constexpr(Phase!=0) {
                V part=span_rank(r,r.gid()>>5);
                column=(r.arg(1).load(2*part+1)>>32)+cell.u64();
                pitch=r.arg(3).load(0).u64();
            }
            if constexpr(Phase==2) rank=r.arg(4).load(column+pitch*15).convert(TY_I16).u32();
            else {
                V terms=r.loop(std::array{r.u32(0),r.u32(0)},[&](auto x){return x[0]<cols;},
                    [&](auto x){
                        V j=x[0]+lane;
                        V wins;
                        if constexpr(Word) {
                            V k=base+min(j,cols-1),m=words.load(2*k);
                            wins=(j<cols)&(j!=own)&(m!=0)&
                                earlier(m,words.load(2*k+1),j,words.load(2*cell),digits,own);
                        } else {
                            V p=r.where(j<cols,r.u32(65535),[&]{return order.load(base+j);});
                            wins=p<own;
                        }
                        if constexpr(Phase==0) {
                            V less=unite(choose(wins,1<<lane,0));
                            return std::array{x[0]+32,x[1]+pop(less)};
                        } else return std::array{x[0]+32,x[1]+wins.u32()};
                    })[1];
                if constexpr(Phase==1) {
                    V pair=terms+shuffle(terms,lane^16);
                    r.when(lane<16,[&]{r.arg(4).store(column+pitch*lane.u64(),pair.u16().convert(TY_F16));});
                    return;
                } else rank=terms;
            }
            r.when((lane==0)&(own!=65535),[&]{
                V v=slab.as(TY_GI16).addr(shape.load(2)>>1);
                v.store(cell*16+12,rank.u16());
            });
        });
    }
};
} // namespace cca::air
