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

    // Single O(codes) recurrence per frame over immutable code links:
    // no dictionary buffer and no O(pixels) root-walking passes.
    // The last letter of phrase i referencing prev is first[prev+1]
    // (or first[prev] for the KwKwK case prev+1 == i).
    static void phrases(Region& r) {
        Rank32<0> a(r,sizeof(tiles::PhraseTable)/8);
        V s=a.slab,row=a.row;
        r.when(a.lane==0,[&]{
            V p=s.addr(row),u=s.as(TY_GI32);
            V links=u.addr(p.load(0)>>2);
            V first=s.as(TY_GI8).addr(p.load(1));
            V holds=s.as(TY_GI16).addr(p.load(2)>>1);
            V words=s.addr(p.load(3)>>3);
            V starts=u.addr(p.load(4)>>2);
            V hints=u.addr(p.load(5)>>2);
            V limit=p.load(6),count=limit.u32(),extent=(limit>>32).u32();
            V alpha=p.load(7).u32(),zero=r.u32(0),one=r.u32(1);
            constexpr unsigned shift=tiles::IndexedShape::shift;
            starts.store(zero,zero);
            auto st=r.loop(std::array{zero,zero,zero,zero,zero},
                [&](auto q){return (q[0]<count)&(q[1]<extent);},
                [&](auto q) {
                    V i=q[0],decoded=q[1],hint=q[2],skipped=q[3],active=q[4];
                    V ref=links.load(i);
                    auto entry=r.either(ref<256,[&]{
                        return std::array{one,one,i,i,ref,ref,
                                          (ref!=alpha).u32(),(ref==alpha).u32()};
                    },[&]{
                        V prev=ref-256,pw=prev.u64()*2;
                        V pterm=words.load(pw+1).u32();
                        V plen=(pterm>>12)&4095,ptail=pterm&4095,plast=pterm>>24;
                        V phead=first.load(prev).u32();
                        V col=r.where(prev+1==i,phead,[&]{return first.load(prev+1).u32();});
                        V len=plen+1,same=col==plast;
                        V tail=choose(same,ptail+1,one);
                        V parent=choose(same,(words.load(pw)>>32).u32(),prev);
                        V pruns=starts.load(prev+1)-starts.load(prev);
                        V run_count=pruns+((same==0)&(col!=alpha)).u32();
                        V hcount=holds.load(prev).u32()+(col==alpha).u32();
                        V jump=r.where((len>32)&((len&1)==0),prev,[&]{
                            V less=len&(len-1),goal=choose(less==0,len>>1,less);
                            return r.loop(std::array{prev},[&](auto j){
                                return ((words.load(j[0].u64()*2+1).u32()>>12)&4095)>goal;
                            },[&](auto j){
                                return std::array{(words.load(j[0].u64()*2+1)>>32).u32()};
                            })[0];
                        });
                        return std::array{len,tail,parent,jump,col,phead,run_count,hcount};
                    });
                    V len=entry[0],tail=entry[1],parent=entry[2],jump=entry[3];
                    V col=entry[4],head=entry[5],run_count=entry[6],hcount=entry[7];
                    V end=decoded+len,term=tail|(len<<12)|(col<<24),w=i.u64()*2;
                    first.store(i,head.u8());
                    holds.store(i,hcount.u16());
                    words.store(w,end.u64()|(parent.u64()<<32));
                    words.store(w+1,term.u64()|(jump.u64()<<32));
                    V next_active=active+run_count;
                    starts.store(i+1,next_active);
                    V next_skipped=skipped+hcount;
                    V cap=min(end,extent);
                    V next_hint=r.loop(std::array{hint},[&](auto h){return (h[0]<<shift)<cap;},
                        [&](auto h){hints.store(h[0],i);return std::array{h[0]+1};})[0];
                    next_skipped=r.where(end>extent,next_skipped,[&]{
                        return r.loop(std::array{end,next_skipped},[&](auto t){return t[0]>extent;},[&](auto t){
                            V pos=t[0]-1-decoded;
                            auto sel=r.loop(std::array{term,parent,jump},
                                [&](auto b){return pos<((b[0]>>12)&4095)-(b[0]&4095);},
                                [&](auto b){
                                    V jw=b[2].u64()*2,jt=words.load(jw+1).u32();
                                    V jsize=(jt>>12)&4095,cut=((b[0]>>12)&4095)-(b[0]&4095);
                                    V take=(pos<jsize)&(jsize<cut);
                                    V next=choose(take,b[2],b[1]).u64()*2;
                                    return std::array{words.load(next+1).u32(),
                                                      (words.load(next)>>32).u32(),
                                                      (words.load(next+1)>>32).u32()};
                                });
                            return std::array{t[0]-1,t[1]-((sel[0]>>24)==alpha).u32()};
                        })[1];
                    });
                    return std::array{i+1,end,next_hint,next_skipped,next_active};
                });
            V ok=st[1]>=extent;
            V used=choose(ok,st[0],zero);
            r.when(ok,[&]{hints.store(st[2],used);});
            u.store(2*row+15,used);
            s.store(row+8,st[4].u64()|(st[3].u64()<<32));
        });
    }
};
} // namespace cca::air
