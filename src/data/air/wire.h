#pragma once
#include "rows.h"

namespace cca::air {
// A mask rank identifies the packed digits following all the masks.
// A parent edge gives the six-bit coordinate at its enclosing level.
// The index contains only present edges, independent of the universe.
struct Wire {
    static V prefix(V x) {return (x.literal(1)<<(x&63))-1;}
    static V section(Region& r,V sections,V count,V site) {
        auto bounds=r.loop(std::array{r.u64(0),count},[](auto x){return x[0]+1<x[1];},[&](auto x){
            V m=(x[0]+x[1])>>1,take=sections.load(m*3)<=site;
            return std::array{choose(take,m,x[0]),choose(take,x[1],m)};
        });
        return sections.addr(bounds[0]*3);
    }
    static V first(V base,V mask,V bit,V prior,V prev,V start) {
        V from=max(base,start)-base,offset=max(prior,start)-prior;
        V left=(prev&(prefix(offset)^UINT64_MAX));
        return ((mask&(bit-1)&(prefix(from)^UINT64_MAX))==0)&((offset>=64)|(left==0));
    }
    static V mask(Region& r,V j) {
        V s=r.arg(0),n=s.load(1);
        return r.either(n==1,[&]{return std::array{r.arg(4).load(0)};},[&]{
            V at=s.load(2)-8*(n-j);
            return std::array{r.arg(1).addr(at).as(TY_GI64).load(0)};
        })[0];
    }
    static V base(Region& r,V j) {
        return r.loop(std::array{j,r.u64(0),r.u64(6)},[](auto x){return x[0]!=0;},[&](auto x){
            V p=r.arg(4).load(x[0]);
            return std::array{p>>6,x[1]|((p&63)<<x[2]),x[2]+6};
        })[1];
    }
    static V ballot(Region& r,V pair) {
        V lo=unite(choose(r.lane()<16,pair,0)),hi=unite(choose(r.lane()>=16,pair,0));
        return lo.u64()|(hi.u64()<<32);
    }
    template<int Phase> static void leaves(Region& r) {
        r.array<Phase>({TY_GI64,TY_GI8,TY_GI16,TY_GI64,TY_GI64,TY_GI64,TY_GI64,TY_GI64},6);
        V cfg=r.arg(0),row=(r.gid().u64()+cfg.load(4))>>5;
        V j=row+cfg.load(0),m=mask(r,j),pair=Rank32<Phase>(r).pair_begin(m);
        if constexpr(Phase==1) return;
        V x=base(r,j),prior=base(r,max(j,r.u64(1))-1);
        V prev=r.where(row!=0,r.u64(0),[&]{return mask(r,j-1);});
        V rank=r.arg(3).load(j>>5)+r.arg(2).load(j).u64()+1-cfg.load(1);
        V heads=r.u32(0),escapes=r.u32(0),l=2*r.lane().u64();
        for(unsigned h:{0,1}) {
            V k=l+h,bit=r.u64(1)<<k;
            auto result=r.where((m&bit)!=0,std::array{r.u32(0),r.u32(0)},[&]{
                V site=x+k,s=section(r,r.arg(5),cfg.load(3),site);
                V start=site-(((site-s.load(0))%s.load(1))&63);
                V lead=first(x,m,bit,prior,prev,start);
                V v=r.arg(1).load(cfg.load(2)+rank+pair+((m>>l)&h));
                V laneBit=1<<(k.u32()&31);
                return std::array{choose(lead,laneBit,0),choose(v==255,laneBit,0)};
            });
            heads=heads|result[0];escapes=escapes|result[1];
        }
        V a=ballot(r,heads),b=ballot(r,escapes);
        r.when(r.lane()==0,[&]{
            auto y=r.arg(6);
            y.store(5*row,x);y.store(5*row+1,m);y.store(5*row+2,rank);
            y.store(5*row+3,a);y.store(5*row+4,b);
            r.arg(7).store(row,pop(a));
        });
    }
    // A destination interval has length at most 64. At most one
    // following occupied mask can contribute to the same interval.
    static V recenter(V here,V next,V right,V left,V keep) {
        V high=choose(right!=0,next<<((0-right)&63),0);
        return (((here>>right)|high)<<left)&keep;
    }
    template<int Phase> static void words(Region& r) {
        r.array<Phase>({TY_GI64,TY_GI64,TY_GI64,TY_GI64,TY_GI32,TY_GI64,TY_GI64,TY_GI64},5);
        V cfg=r.arg(0),row=(r.gid().u64()+cfg.load(4))>>5;
        V items=r.arg(1),p=items.addr(5*row),starts=p.load(3);
        V rank=Rank32<Phase>(r).pair_begin(starts);
        if constexpr(Phase==1) return;
        V x=p.load(0),m=p.load(1),esc=p.load(4),idx=r.arg(2).load(row)+rank;
        V prev=items.addr(5*(max(row,r.u64(1))-1)),prior=prev.load(0);
        V old=choose(row!=0,prev.load(1),0);
        V next=items.addr(5*min(row+1,cfg.load(0)-1));
        V near=next.load(0)==x+64,other=choose(near,next.load(1),0),extra=choose(near,next.load(4),0);
        V l=r.lane().u64()*2;
        for(unsigned h:{0,1}) {
            V k=l+h,bit=r.u64(1)<<k;
            r.when((starts&bit)!=0,[&]{
                V j=idx+((starts>>l)&h),site=x+k;
                V s=section(r,r.arg(3),cfg.load(1),site);
                V u=site-s.load(0),width=s.load(1),lane=u/width,off=u%width;
                V base=off&~uint64_t(63),origin=site-off,start=origin+base;
                V right=max(start,x)-x,left=max(start,x)-start;
                V keep=choose(width-base>=64,r.u64(UINT64_MAX),prefix(width-base));
                V bits=recenter(m,other,right,left,keep);
                V escapes=recenter(esc,extra,right,left,keep);
                V spec=s.load(2),pivot=spec>>32,group=(spec&0xffffffffu)+(lane&3);
                V tick=r.where(pivot!=UINT32_MAX,r.u32(0),[&]{
                    return r.arg(4).load(5*(pivot+(lane>>2)));
                });
                auto out=r.arg(5);
                out.store(4*j,(group<<32)|tick.u64());out.store(4*j+1,base);
                out.store(4*j+2,bits);out.store(4*j+3,p.load(2)+pop(m&(bit-1)));
                r.arg(6).store(j,pop(escapes));
                r.arg(7).store(j,first(x,m,bit,prior,old,origin).u64());
            });
        }
    }
    template<int Phase> static void stops(Region& r) {
        r.array<Phase>({TY_GI64,TY_GI8,TY_GI64,TY_GI64},2);
        V cfg=r.arg(0),i=r.gid().u64()+cfg.load(4),k=2*i,row=i>>5;
        V bits=r.u32(0);
        for(unsigned t:{0,1}) {
            V v=r.where(k+t<cfg.load(0),r.u32(128),[&]{return r.arg(1).load(k+t).u32();});
            bits=bits|choose(v<128,1<<((k.u32()+t)&31),0);
        }
        V total=Rank32<Phase>(r).sum(pop(bits));
        if constexpr(Phase==1) return;
        V a=ballot(r,bits);
        r.when(r.lane()==31,[&]{r.arg(2).store(row,a);r.arg(3).store(row,total.u64());});
    }
    static V locate(Region& r,V marks,V stops,V count,V n) {
        return r.where(n!=0,r.u64(0),[&]{
            auto b=r.loop(std::array{r.u64(0),count},[](auto x){return x[0]+1<x[1];},[&](auto x){
                V mid=(x[0]+x[1])>>1,use=stops.load(mid)<n;
                return std::array{choose(use,mid,x[0]),choose(use,x[1],mid)};
            })[0];
            V bits=marks.load(b),i=n-stops.load(b)-1,pos=r.u64(0);
            for(unsigned k=32;k;k>>=1) {
                V q=pop(bits&((uint64_t(1)<<k)-1)),right=i>=q;
                bits=choose(right,bits>>k,bits);pos=choose(right,pos+k,pos);
                i=choose(right,i-q,i);
            }
            return b*64+pos+1;
        });
    }
    template<int Phase> static void emit(Region& r) {
        r.array<Phase>({TY_GI64,TY_GI64,TY_GI8,TY_GI8,TY_GI8},1);
        V cfg=r.arg(0),slab=r.arg(1),j=(r.gid().u64()+cfg.load(4))>>5;
        V shape=slab.addr(cfg.load(0));
        auto view=[&](unsigned k){return slab.addr(shape.load(k));};
        V src=view(0),e=src.addr(j*4),m=e.load(2);
        V first=Rank32<Phase>(r).pair_begin(m);
        if constexpr(Phase==1) return;
        V escaped=view(1),marks=view(2),stops=view(3),tracks=view(4);
        V lo=locate(r,marks,stops,cfg.load(3),escaped.load(j));
        V hi=locate(r,marks,stops,cfg.load(3),escaped.load(j+1));
        V rank=e.load(3),key=e.load(0),n=pop(m);
        V pos=tiles::wire_address(j,rank,lo),next=tiles::wire_address(j+1,rank+n,hi);
        V tail=(j+1==cfg.load(1))|(src.load(min(j+1,cfg.load(1)-1)*4)!=key);
        V dst=r.arg(4).addr(pos),head=dst.as(TY_GI64);
        V data=dst.addr(r.u64(tiles::word_header_bytes));
        V lane=r.lane().u64(),l=lane*2;
        r.when(lane==0,[&]{
            head.store(r.u64(0),choose(tail,r.u64(0),cfg.load(2)+next));
            head.store(r.u64(1),e.load(1));head.store(r.u64(2),m);
            head.store(r.u64(3),(key&0xffffffffu)|((hi-lo)<<32));
            V t=tracks.load(j+1),off=4*(t-1),a=view(5);
            r.when(t!=tracks.load(j),[&]{
                a.store(off,pos);a.store(off+2,j);a.store(off+3,lo);
            });
            r.when(tail,[&]{a.store(off+1,pos);});
        });
        for(unsigned h:{0,1}) r.when(((m>>(l+h))&1)!=0,[&]{
            V u=first+((m>>l)&h);
            data.store(u,r.arg(2).load(rank+u));
        });
        r.loop(std::array{lane},[&](auto a){return a[0]<hi-lo;},[&](auto a){
            data.store(n+a[0],r.arg(3).load(lo+a[0]));
            return std::array{a[0]+32};
        });
    }
};
} // namespace cca::air
