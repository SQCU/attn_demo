#pragma once
#include "rows.h"
#include "tile_bits.h"

namespace cca::air {
struct Lzw {
    // A sub-block has <=255 bytes and a phrase has <4096 positions.
    // Two radix-64 limbs fit an exact 16-input prefix on the ANE.
    template<int Phase> static V prefix(Rank32<Phase>& a,V x) {
        V lo=a.sum(x&63,0,2),hi=a.sum(x>>6,1,2);
        return lo+(hi<<6);
    }
    template<int Phase> static void codes(Region& r) {
        Rank32<Phase> a(r,sizeof(tiles::CodeWindow)/8,true);
        V slab=a.slab,row=a.row,lane=a.lane;
        V block=slab.load(row+3),n=min(block,r.u64(32)).u32();
        V sizes=slab.load(row);
        V len=r.where(lane<n,r.u32(0),[&]{
            return slab.as(TY_GI8).load(sizes+lane.u64()).u32();
        });
        V ends=prefix(a,len);
        if constexpr(Phase==1) return;
        V bytes=shuffle(ends,r.u32(31)),offset=slab.load(row+1);
        V src=r.arg(Phase?5:3).addr(offset),link=slab.as(TY_GI32).addr(slab.load(row+2)>>2);
        V form=slab.load(row+4),index=slab.load(row+5),limit=slab.load(row+6);
        V minimum=(form>>32).u32(),clear=1<<(minimum-1),cap=limit.u32();
        V carry=(limit>>32).u32(),filled=slab.load(row+7).u32(),extent=bytes*8+filled;
        // Select a physical byte using the cumulative sub-block endpoints.
        // All 32 lengths remain in the lanes throughout the whole packet.
        auto octet=[&](V k) {
            V at=min(k,bytes-1),j=r.u32(0);
            for(unsigned step=16;step;step>>=1) {
                V b=j+step;
                j=choose(shuffle(ends,b-1)<=at,b,j);
            }
            return choose(k<bytes,src.load(at+j).u32(),0);
        };
        auto bits=[&](V pos) {
            V shift=max(pos,filled)-filled,start=shift>>3;
            V u=octet(start)|(octet(start+1)<<8)|(octet(start+2)<<16);
            return choose(pos<filled,(carry>>(pos&31))|(u<<((filled-pos)&31)),u>>(shift&7));
        };
        // Inside one fixed width all candidates are independent. Commit
        // through the first reset, end, width transition or bad reference.
        auto result=r.loop(std::array{r.u32(0),form.u32(),index.u32(),(index>>32).u32(),r.u32(0)},
            [&](auto s){return (s[0]+s[1]<=extent)&(s[3]<cap)&(s[4]==0);},
            [&](auto s) {
                V pos=s[0],width=s[1],epoch=s[2],head=s[3];
                V step=max(tiles::width_change(width,clear),r.u32(2));
                V bound=choose(width<12,step-epoch,32);
                V length=min(min(min(bound,r.u32(32)),(extent-pos)/width),cap-head);
                V symbol=bits(pos+lane*width)&((1<<width)-1);
                V stop=((symbol>=clear)&(symbol<clear+2))|(symbol>=clear+2+epoch+lane);
                V mask=unite(choose(stop&(lane<length),1<<lane,0));
                V take=min(length,pop((mask&(0-mask))-1));
                V found=mask!=0,reset=found&(shuffle(symbol,take&31)==clear);
                r.when(lane<take,[&]{
                    V parent=tiles::code_link(head,epoch,symbol,clear);
                    link.store(head+lane,choose(symbol<clear,symbol,parent));
                });
                V next=epoch+take;
                V grow=(width<12)&(next>=step);
                return std::array{pos+(take+found.u32())*width,choose(reset,minimum,width+grow.u32()),
                                  choose(reset,r.u32(0),next),head+take,(found&(reset==0)).u32()};
            });
        V pos=result[0],width=result[1],epoch=result[2],head=result[3];
        V chunk=bits(pos),remaining=choose((result[4]!=0)|(head>=cap),r.u64(0),block-n.u64());
        r.when(lane==0,[&]{
            slab.store(row,sizes+n.u64());
            slab.store(row+1,offset+(bytes+n).u64());
            slab.store(row+3,remaining);
            slab.store(row+4,width.u64()|(minimum.u64()<<32));
            slab.store(row+5,epoch.u64()|(head.u64()<<32));
            slab.store(row+6,cap.u64()|(chunk.u64()<<32));
            slab.store(row+7,(extent-pos).u64());
        });
    }

    // Fully parallel binary-lifting phrase expansion (no lane==0 recurrence).
    // Dispatched via Vectors::map (Arrays ABI) across Vector and AIR routes.
    // shape[0]=mode (0..7), shape[1]=count (or num_hints), shape[2]=extent (or used), shape[3]=alpha.
    static void phrases(Region& r) {
        r.array<0>({TY_GI64,TY_GI32,TY_GI32,TY_GI32,TY_GI32,TY_GI32,TY_GI32,TY_GI32},1);
        V cfg=r.arg(0),mode=cfg.load(0).u32(),n=cfg.load(1),extra=cfg.load(2);
        V alpha=cfg.load(3).u32(),i=r.gid().u64()+cfg.load(4);
        V inf=r.u32(UINT32_MAX),zero=r.u32(0),one=r.u32(1);
        r.when(i<n,[&]{
            r.when(mode==zero,[&]{
                V ref=r.arg(1).load(i),lit=ref<256;
                r.arg(2).store(i,choose(lit,inf,ref-256));
                r.arg(3).store(i,choose(lit,zero,one));
                r.arg(4).store(i,choose(lit,ref,zero));
            });
            r.when(mode==one,[&]{
                V p=r.arg(1).load(i),active=p!=inf,q=choose(active,p,zero).u64();
                r.arg(2).store(i,r.where(active,inf,[&]{return r.arg(1).load(q);}));
                r.arg(4).store(i,r.arg(3).load(i)+r.where(active,zero,[&]{return r.arg(3).load(q);}));
                r.arg(6).store(i,r.where(active,r.arg(5).load(i),[&]{return r.arg(5).load(q);}));
            });
            r.when(mode==r.u32(2),[&]{
                V ref=r.arg(1).load(i);
                V col=r.either(ref<256,[&]{return std::array{ref};},[&]{
                    V prev=(ref-256).u64();
                    V at=choose(prev+1==i,prev,prev+1);
                    return std::array{r.arg(2).load(at)};
                })[0];
                r.arg(3).store(i,col);
            });
            r.when(mode==r.u32(3),[&]{
                V ref=r.arg(1).load(i),col=r.arg(2).load(i),nonlit=ref>=256;
                V prev=choose(nonlit,ref-256,zero);
                V same=nonlit&(col==r.where(nonlit,inf,[&]{return r.arg(2).load(prev.u64());}));
                r.arg(3).store(i,choose(same,prev,inf));
                r.arg(4).store(i,one);
                r.arg(5).store(i,i.u32());
                r.arg(6).store(i,((same==0)&(col!=alpha)).u32());
                r.arg(7).store(i,(col==alpha).u32());
            });
            r.when(mode==r.u32(4),[&]{
                V p=r.arg(1).load(i),active=p!=inf,q=choose(active,p,zero).u64();
                r.arg(2).store(i,r.where(active,inf,[&]{return r.arg(1).load(q);}));
                r.arg(4).store(i,r.arg(3).load(i)+r.where(active,zero,[&]{return r.arg(3).load(q);}));
                r.arg(6).store(i,r.where(active,r.arg(5).load(i),[&]{return r.arg(5).load(q);}));
            });
            r.when(mode==r.u32(5),[&]{
                V p=r.arg(1).load(i),active=p!=inf,q=choose(active,p,zero).u64();
                r.arg(3).store(i,r.arg(2).load(i)+r.where(active,zero,[&]{return r.arg(2).load(q);}));
                r.arg(5).store(i,r.arg(4).load(i)+r.where(active,zero,[&]{return r.arg(4).load(q);}));
            });
            r.when(mode==r.u32(6),[&]{
                V len=r.arg(2).load(i)+one,col=r.arg(3).load(i),tail=r.arg(4).load(i);
                V e=r.arg(5).load(i),er=r.arg(1).load(e.u64());
                V parent=choose(er<256,e,er-256);
                V term=tail|(len<<12)|(col<<24);
                V ref=r.arg(1).load(i),base=choose(ref<256,i.u32(),ref-256);
                V cur=r.where((len>32)&((len&one)==zero),base,[&]{
                    V less=len&(len-one),goal=choose(less==zero,len>>1,less);
                    V steps=len-goal,at=i.u32();
                    for(unsigned b=0;b<12;++b)
                        at=r.where((steps&(1u<<b))!=zero,at,[&]{return r.arg(6).load(n*uint64_t(b)+at.u64());});
                    return at;
                });
                V w=i*4;
                r.arg(7).store(w,zero);
                r.arg(7).store(w+1,parent);
                r.arg(7).store(w+2,term);
                r.arg(7).store(w+3,cur);
            });
            r.when(mode==r.u32(7),[&]{
                V target=i<<tiles::IndexedShape::shift;
                auto b=r.loop(std::array{r.u64(0),extra},[](auto x){return x[0]<x[1];},[&](auto x){
                    V mid=(x[0]+x[1])>>1;
                    V take=r.arg(1).load(mid*4).u64()<=target;
                    return std::array{choose(take,mid+1,x[0]),choose(take,x[1],mid)};
                });
                r.arg(2).store(i,b[0].u32());
            });
        });
    }
};
} // namespace cca::air
