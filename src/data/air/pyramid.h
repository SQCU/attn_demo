#pragma once
#include "product.h"
#include "rows.h"
#include "tile_bits.h"

namespace cca::air {
// The input and compact output overlap. Both 32-lane ballots are
// complete before either half can store. A later word only reads
// bytes to the right of the current word's last possible destination.
template<int Phase> void compact(Region& r) {
    Rank32<Phase> rank(r,sizeof(tiles::OctetRow)/8);
    V slab=rank.slab,a=rank.row;
    V data=slab.as(TY_GI8).addr(slab.load(a)),n=slab.load(a+1),words=slab.load(a+2)>>3;
    V lane=r.lane(),bit=1<<lane,below=bit-1,zero=r.u64(0);
    V first=slab.load(a+4);
    auto result=r.loop(std::array{zero,zero},[&](auto x){return x[0]<n;},[&](auto x) {
        V i=x[0]+lane.u64(),j=x[1];
        auto get=[&](V k){return r.where(k<n,r.u32(0).u8(),[&]{return data.load(k);});};
        V p=get(i),q=get(i+32);
        V word=x[0]>>6,mask,lo,hi;
        if constexpr(Phase==2) {
            mask=slab.load(words+word);
            lo=mask.u32();hi=(mask>>32).u32();
        } else {
            lo=unite(choose(p!=0,bit,0));hi=unite(choose(q!=0,bit,0));
            mask=lo.u64()|(hi.u64()<<32);
            r.when(lane==0,[&]{
                slab.store(words+word,mask);
                if constexpr(Phase==1) rank.send(first+(word>>4),word&15,pop(mask));
            });
            if constexpr(Phase==1) return std::array{x[0]+64,j};
        }
        V total;
        if constexpr(Phase==2) {
            V block=x[0]>>10,k=(x[0]>>6)&15;
            V stop=x[1]+rank.read(first+block,k).u64();
            j=stop-pop(mask);
            total=choose((k==15)|(x[0]+64>=n),stop,x[1]);
        }
        V next=j+pop(lo).u64();
        r.when((lo&bit)!=0,[&]{data.store(j+pop(lo&below).u64(),p);});
        r.when((hi&bit)!=0,[&]{data.store(next+pop(hi&below).u64(),q);});
        if constexpr(Phase==0) total=next+pop(hi).u64();
        return std::array{x[0]+64,total};
    });
    if constexpr(Phase!=1) r.when(lane==0,[&]{slab.store(a+3,result[1]);});
}
// One warp per (ordered input span, support depth). A live lane names
// one partial word. Lane zero retains the preceding open word. Distinct
// words are independent and an empty lane contributes no destination.
template<int Phase> void collapse(Region& r) {
    Rank32<Phase> rank(r,sizeof(tiles::MaskColumn)/8,true);
    V pool=rank.slab.as(TY_GI8),row=rank.slab.addr(rank.row);
    V raw=r.arg(Phase==0?3:5).addr(row.load(0));
    V n=row.load(1),origin=row.load(2),shape=row.load(3);
    V shift=shape&255,form=(shape>>8)&255,channel=shape>>16;
    V dst=pool.addr(row.load(4)).as(TY_GI64),lane=r.lane(),bit=1<<lane;
    auto is=[&](tiles::ClaimSource k){return form==unsigned(k);};
    V two=is(tiles::ClaimSource::Pairs)|is(tiles::ClaimSource::Channel)|
          (is(tiles::ClaimSource::Words)&((origin&63)!=0));
    V zero=r.u64(0),one=r.u64(1),src=raw.as(TY_GI64);
    V length=choose(two,n*2,n);
    auto highest=[](V mask){
        for(unsigned d=1;d<32;d*=2) mask=mask|(mask>>d);
        return (pop(mask)-1)&31;
    };
    auto state=r.loop(std::array{zero,zero,zero,zero,zero},[&](auto x){return x[0]<length;},
        [&](auto x){
            auto [base,tail,carry,size,first]=x;
            V at=base+lane.u64()-1,i=choose(two,at>>1,at);
            auto pair=r.where((lane!=0)&(at<length),std::array{tail,choose(lane==0,carry,0)},[&] {
                auto entry=r.either(is(tiles::ClaimSource::Channel),[&]{
                    V p=src.load(i*3+2);
                    V data=pool.addr(p).as(TY_GI16).load(channel).u64();
                    return std::array{origin+src.load(i*3+1),data};
                },[&]{
                    return r.either(is(tiles::ClaimSource::Pairs),[&]{
                        return std::array{src.load(2*i),src.load(2*i+1)};
                    },[&]{
                        V v=src.load(choose(is(tiles::ClaimSource::Measured),3*i,i));
                        V point=is(tiles::ClaimSource::Ordinals);
                        return std::array{choose(point,v,origin+64*i),choose(point,one,v)};
                    });
                });
                auto [site,data]=entry;
                V k=site&63,second=two&((at&1)!=0);
                V key=(site>>6)+second.u64();
                V bits=choose(second,choose(k!=0,data>>((64-k)&63),0),data<<k);
                V child=key>>((shift-6)&63);
                V parent=choose(bits!=0,one<<(child&63),0);
                return std::array{choose(shift!=0,child>>6,key),choose(shift!=0,parent,bits)};
            });
            auto [key,bits]=pair;
            V live=bits!=0,previous=unite(choose(live,bit,0))&(bit-1);
            V head=live&((previous==0)|(Paths::move(key,highest(previous))!=key));
            V heads=unite(choose(head,bit,0)),id;
            if constexpr(Phase==0) id=pop(heads&(bit|(bit-1)));
            else {
                // The tail is itself a head in the next ballot. For rank
                // preparation its nonemptiness and key suffice.
                id=rank.sum_at(head.u32(),rank.origin+row.load(8)+2*(base/31));
                if constexpr(Phase==1) {
                    V key0=Paths::move(key,highest(heads));
                    return std::array{base+31,key0,choose(heads!=0,one,0),size,first};
                }
            }
            for(unsigned d=1;d<32;d*=2) {
                V next=(lane+d)&31;
                V same=(lane+d<32)&(shuffle(id,next)==id);
                bits=bits|choose(same,Paths::move(bits,next),0);
            }
            V last=highest(heads),end=base+31>=length;
            V put=head&(end|(lane!=last));
            V pos=size+(id-1).u64();
            r.when(put,[&]{dst.store(pos,bits);});
            V amount=pop(unite(choose(put,bit,0))).u64();
            V start=Paths::move(key,pop((heads&(0-heads))-1)&31);
            V next=Paths::move(bits,last);
            return std::array{base+31,Paths::move(key,last),choose(heads!=0,next,0),
                              size+amount,choose((size==0)&(heads!=0),start,first)};
        });
    if constexpr(Phase==1) return;
    r.when(lane==0,[&]{
        row.store(r.u32(5),state[4]);row.store(r.u32(6),state[1]);row.store(r.u32(7),state[3]);
    });
}
} // namespace cca::air
