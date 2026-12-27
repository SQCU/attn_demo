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

    // A code of ordinal i either contains a byte or names j < i.
    // The traversal reads one link per decoded colour, with no frame
    // plane. Repeated dictionary references share the same input links.
    template<int Phase> static void phrases(Region& r) {
        Rank32<Phase> a(r,0);
        V p=a.slab.addr(a.row),s=a.slab,j=(r.gid()>>5).u64()-a.origin;
        V i=(j<<5)+a.lane.u64(),active=i<p.load(7).u32().u64();
        V links=s.as(TY_GI32).addr(p.load(0)>>2);
        V v=r.where(active,r.u32(0),[&]{return links.load(i);});
        auto h=r.loop(std::array{v,active.u32()},[](auto q){return q[0]>=256;},
            [&](auto q){return std::array{links.load(q[0]-256),q[1]+1};});
        V extent=prefix(a,h[1]);
        if constexpr(Phase==1) return;
        V total=shuffle(extent,r.u32(31));
        r.when(a.lane==0,[&]{s.store((p.load(3)>>3)+j,total.u64());});
        r.when(active,[&]{
            V w=(p.load(2)>>3)+2*i;
            s.as(TY_GI8).store(p.load(1)+i,h[0].u8());
            s.store(w,extent.u64());
            s.store(w+1,h[1].u64()<<12);
        });
    }

    template<int Phase> static void runs(Region& r) {
        Rank32<Phase> a(r,0);
        V p=a.slab.addr(a.row),s=a.slab,j=(r.gid()>>5).u64()-a.origin;
        V i=(j<<5)+a.lane.u64(),limit=p.load(7),extent=(limit>>32).u32();
        V valid=i<limit.u32().u64(),alpha=s.as(TY_GI32).load(2*a.row+16),zero=r.u32(0);
        V base=s.load((p.load(3)>>3)+j).u32();
        V w=(p.load(2)>>3)+2*i;
        V end=base+r.where(valid,zero,[&]{return s.load(w).u32();});
        V length=r.where(valid,zero,[&]{return s.load(w+1).u32()>>12;});
        V origin=end-length,live=valid&(origin<extent),kept=min(end,extent);
        V first=s.as(TY_GI8).addr(p.load(1)),link=s.as(TY_GI32).addr(p.load(0)>>2);
        V less=length&(length-1);
        V goal=choose((length>32)&((length&1)==0),choose(less==0,length>>1,less),length-1);
        V unknown=r.u32(256);
        auto state=r.loop(std::array{choose(live,length,0),i.u32(),unknown,i.u32(),i.u32(),zero,unknown,zero,zero},
            [&](auto q){return q[0]!=0;},[&](auto q) {
                V t=q[0],k=q[1],ref=link.load(k);
                V c=r.where(ref>=256,ref,[&]{return first.load(ref-255).u32();});
                V col=choose(t==length,c,q[6]);
                V suffix=t+q[5]==length;
                V back=choose(suffix&(c!=col),k,q[3]);
                V jump=choose(t==goal,k,q[4]);
                V tail=q[5]+(suffix&(c==col)).u32();
                V skipped=q[7]+((c==alpha)&(t<=kept-origin)).u32();
                V count=q[8]+((c!=q[2])&(c!=alpha)).u32();
                return std::array{t-1,ref-256,c,back,jump,tail,col,skipped,count};
            });
        V rank=prefix(a,state[8]);
        if constexpr(Phase==1) return;
        V total=shuffle(rank,r.u32(31));
        V skipped=intrinsic("air.simd_sum.u.i32",TY_I32,state[7]);
        r.when(a.lane==0,[&]{s.store((p.load(5)>>3)+j,total.u64()|(skipped.u64()<<32));});
        r.when(live,[&]{
            s.store(w,end.u64()|(state[3].u64()<<32));
            V term=state[5]|(length<<12)|(state[6]<<24);
            s.store(w+1,term.u64()|(state[4].u64()<<32));
            V u=s.as(TY_GI32);
            u.store((p.load(4)>>2)+i+1,rank);
            constexpr unsigned shift=tiles::IndexedShape::shift;
            auto initial=(origin+((1u<<shift)-1))>>shift;
            r.loop(std::array{initial},[&](auto q){return (q[0]<<shift)<kept;},[&](auto q){
                u.store((p.load(6)>>2)+q[0].u64(),i.u32());
                return std::array{q[0]+1};
            });
            r.when(kept==extent,[&]{u.store(2*a.row+17,i.u32()+1);});
        });
    }
};
} // namespace cca::air
