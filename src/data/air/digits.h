#pragma once
#include "rows.h"
#include "tile_bits.h"

namespace cca::air {
// Select the n-th stop bit from an occupied register.
inline V stop_bit(V mask,V n) {
    V pos=mask.literal(0);
    for(unsigned shift=16;shift;shift>>=1) {
        V left=pop(mask&((1u<<shift)-1)),take=n>=left;
        n=choose(take,n-left,n);
        mask=choose(take,mask>>shift,mask);
        pos=choose(take,pos+shift,pos);
    }
    return pos;
}
// Each lane owns two ranked positions. A single pair of inclusive
// columns locates their spill streams, including holes at either end.
template<int Phase> std::array<V,2> read_digits(Region& r,Rank32<Phase>& scan,V w,V mask) {
    V count=pop(mask),extra=r.where(mask!=0,r.u32(0),[&]{return w.as(TY_GI32).load(7);}),lane=scan.lane;
    V bytes=w.addr(r.u64(tiles::word_header_bytes)),tail=bytes.addr(count);
    std::array<V,2> digit,hit,bit;
    V escapes=r.u32(0);
    for(unsigned j=0;j<2;++j) {
        V pos=lane*2+j;
        bit[j]=r.u64(1)<<pos.u64();
        hit[j]=(mask&bit[j])!=0;
        V rank=pop(mask&(bit[j]-1));
        digit[j]=r.where(hit[j],r.u32(0),[&]{return bytes.load(rank).u32();});
        escapes=escapes|(choose(hit[j]&(digit[j]==255),r.u32(1u<<j),0));
    }
    V begins=scan.sum(pop(escapes))-pop(escapes);
    if constexpr(Phase==1) return {};
    V zero=r.u32(0);
    // All escape origins are selected together. Each pass consumes
    // another 32 tail bytes, independent of individual escape lengths.
    auto origin=r.loop(std::array{zero,zero,zero,zero},[&](auto p){return p[0]<extra;},[&](auto p){
        V pos=p[0]+lane;
        V byte=tail.load(min(pos,extra-1)).u32();
        V ends=unite(choose((pos<extra)&(byte<128),1<<lane,0));
        V end=p[1]+pop(ends);
        auto start=[&](V i,V old) {
            V k=i-p[1]-1;
            return choose((i>p[1])&(i<=end),p[0]+stop_bit(ends,k)+1,old);
        };
        return std::array{p[0]+32,end,start(begins,p[2]),start(begins+(escapes&1),p[3])};
    });
    std::array<V,2> value;
    for(unsigned j=0;j<2;++j) {
        V z=r.where((escapes&(1u<<j))!=0,digit[j],[&]{
            auto x=r.loop(std::array{origin[2+j],zero,zero,r.u32(1)},[&](auto p){
                return (p[3]!=0)&(p[0]<extra)&(p[2]<32);
            },[&](auto p){
                V b=tail.load(p[0]).u32();
                return std::array{p[0]+1,p[1]|((b&127)<<p[2]),p[2]+7,b>>7};
            });
            return x[1]+255;
        });
        value[j]=choose(hit[j],tiles::signed_unzigzag(z+1),0);
    }
    return value;
}
inline V live_bits(Region& r,V pair) {
    V m=pair<<((r.lane()&15)*2);
    return unite(choose(r.lane()<16,m,0)).u64()|(unite(choose(r.lane()>=16,m,0)).u64()<<32);
}
template<unsigned MaxShift=28> inline V spill_count(V zz) {
    V n=(zz>=256).u32();
    for(unsigned k=7;k<=MaxShift;k+=7) n=n+(zz>=((uint64_t(1)<<k)+256u)).u32();
    return n;
}
inline void spill(Region& r,V bytes,V at,V carry) {
    auto state=r.loop(std::array{at,carry},[](auto x){return x[1]>=128;},[&](auto x){
        bytes.store(x[0],(x[1]|128).u8());
        return std::array{x[0]+1,x[1]>>7};
    });
    bytes.store(state[0],state[1].u8());
}
} // namespace cca::air
