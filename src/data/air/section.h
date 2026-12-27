#pragma once
#include "rows.h"
#include "tile_bits.h"

namespace cca::air {
struct Section {
    Region& r;
    V size,extent,prior,flags,width,plane,raw,base,words,dst;
    explicit Section(Region& r):r(r),size(r.arg(0).load(0)),extent(r.arg(0).load(1)),
        prior(r.arg(0).load(2)),flags(r.arg(0).load(3)),width((flags>>8)&255),
        plane(flags>>16),raw(r.arg(1)),base(r.arg(2)),words(r.arg(3)),dst(r.arg(4)) {}
    V flag(unsigned k) const {return (flags&k)!=0;}
    V read(V i) {
        auto zero=r.u64(0);
        return r.either(flag(tiles::ByteField),[&]{
            V a=r.where(i<extent,zero,[&]{return raw.load(i).u64();});
            V b=r.where(i<prior,zero,[&]{return base.load(i).u64();});
            return std::array{a^b};
        },[&]{
            return std::array{r.where(i<extent,zero,[&]{return raw.as(TY_GI64).load(i);})};
        })[0];
    }
    V code(V i) {
        V v=read(i);
        V z=tiles::unsigned_zigzag(v);
        V all=choose(flag(tiles::Zigzag),z-(flag(tiles::OmitZero)&(v!=0)).u64(),v);
        V one=choose(plane==tiles::SignBit,v>>63,(tiles::absolute_value(v)>>(plane&63))&1);
        return choose(plane==tiles::AllBits,all,one);
    }
    template<int Phase=0> static void init(Region& r,int reads) {
        r.array<Phase>({TY_GI64,TY_GI8,TY_GI8,TY_GI64,TY_GI8,TY_GI8},reads);
    }
    template<int Phase> static void presence(Region& r) {
        init<Phase>(r,3);
        Section s(r);
        Rank32<Phase> rank(r);
        V start=r.arg(0).load(4),row=(start+r.gid().u64())>>5;
        V i=row*64+r.lane().u64(),bit=1<<r.lane();
        V column=(r.gid()>>5).u64()*4;
        if constexpr(Phase==2) {
            r.when(r.lane()==0,[&]{
                V mask=r.u64(0);
                for(unsigned j=0;j<4;++j) {
                    V lo=rank.read(column+j,r.u32(7));
                    V hi=rank.read(column+j,r.u32(15))-lo;
                    mask=mask|((lo|(hi<<8)).u64()<<(16*j));
                }
                s.words.store(row*3,mask);
            });
            return;
        }
        V a=s.read(i),b=s.read(i+32);
        if constexpr(Phase==1) {
            V x=column+(r.lane()>>4).u64(),y=r.lane()&15;
            V weight=1<<(r.lane()&7);
            rank.send(x,y,choose(a!=0,weight,0));
            rank.send(x+2,y,choose(b!=0,weight,0));
        } else {
            V lo=unite(choose(a!=0,bit,0)),hi=unite(choose(b!=0,bit,0));
            r.when(r.lane()==0,[&]{s.words.store(row*3,lo.u64()|(hi.u64()<<32));});
        }
        V z=choose(s.flag(tiles::Zigzag),max(tiles::unsigned_zigzag(a),tiles::unsigned_zigzag(b)),max(a,b));
        V peak=choose(s.flag(tiles::ByteField),r.u64(0),z);
        auto largest=[](V x){return intrinsic("air.simd_max.u.i32",TY_I32,x);};
        V top=largest((peak>>32).u32());
        V low=largest(choose((peak>>32).u32()==top,peak.u32(),0));
        r.when(r.lane()==0,[&]{
            s.words.store(row*3+1,low.u64()|(top.u64()<<32));
        });
    }
    template<int Phase> static void pack(Region& r) {
        init<Phase>(r,4);
        Section s(r);
        V row=(r.arg(0).load(4)+r.gid().u64())>>5,mask=s.words.load(row*3);
        V first=Rank32<Phase>(r).pair_begin(mask);
        if constexpr(Phase==1) return;
        V shift=2*r.lane().u64(),index=s.words.load(row*3+1)+first;
        V hits=mask&(r.u64(3)<<shift);
        r.loop(std::array{hits,index},[&](auto x){return x[0]!=0;},[&](auto x){
            V bit=x[0]&(0-x[0]),i=row*64+pop(bit-1),rank=x[1];
            V start=rank*s.width;
            // First field owns the entire byte, including the last
            // partial one. next is the next nonempty word's index.
            r.when((start&7)==0,[&]{
                V byte=start>>3;
                r.when(s.width>=8,[&]{
                    V v=s.code(i);
                    r.loop(std::array{r.u64(0)},[&](auto x){return x[0]<(s.width>>3);},[&](auto x){
                        s.dst.store(byte+x[0],(v>>(x[0]*8)).u8());
                        return std::array{x[0]+1};
                    });
                });
                r.when(s.width<8,[&]{
                    V clip=(r.u64(1)<<(s.width&63))-1;
                    auto result=r.loop(std::array{row,mask&(0-bit),r.u64(0),r.u64(0)},
                        [&](auto x){return (x[1]!=0)&(x[2]<8);},[&](auto x) {
                            auto [j,remaining,shift,word]=x;
                            V k=pop((remaining&(0-remaining))-1);
                            V v=s.code(j*64+k);
                            V more=remaining&(remaining-1);
                            V jump=(more==0)&(shift+s.width<8);
                            auto step=r.where(jump,std::array{j,more},[&] {
                                V h=s.words.load(j*3+2);
                                V next=r.where(h*64<s.size,r.u64(0),[&]{return s.words.load(h*3);});
                                return std::array{h,next};
                            });
                            return std::array{step[0],step[1],shift+s.width,word|((v&clip)<<shift)};
                        });
                    s.dst.store(byte,result[3].u8());
                });
            });
            return std::array{x[0]&(x[0]-1),x[1]+1};
        });
    }
    template<int Phase> static void unpack(Region& r) {
        init<Phase>(r,3);
        Section s(r);
        V i=r.gid().u64()+r.arg(0).load(4),bit=min(i,s.size-1)*s.width,at=bit>>3;
        auto x=r.loop(std::array{r.u64(0),r.u64(0)},[&](auto a){return a[0]<s.width;},
            [&](auto a){
                V octet=s.raw.load(at+(a[0]>>3)).u64();
                return std::array{a[0]+8,a[1]|(octet<<a[0])};
            });
        V mask=choose(s.width==64,r.u64(UINT64_MAX),(r.u64(1)<<(s.width&63))-1);
        V v=(x[1]>>(bit&7))&mask,z=v+s.flag(tiles::OmitZero).u64();
        // Signed codes contribute a half and a parity term. Their
        // eight pair sums fit a column exactly, even at 8 * 256.
        V result;
        if constexpr(!Phase) result=choose(s.flag(tiles::Zigzag),tiles::signed_unzigzag(z),v);
        else {
            Rank32<Phase> rank(r);
            V col=(r.gid()>>3).u64(),at=(r.lane()&7)*2;
            if constexpr(Phase==1) {
                rank.send(col,at,(z>>1)&255);
                rank.send(col,at+1,z&1);
                return;
            } else {
                V prior=r.where(at!=0,r.u32(0),[&]{return rank.read(col,at-1);});
                V low=rank.read(col,at+1)-prior;
                V mag=((z>>1)&(UINT64_MAX-255))+low.u64();
                result=choose((z&1)!=0,0-mag,mag);
            }
        }
        r.when(i<s.size,[&]{s.words.store(i,result);});
    }
};
} // namespace cca::air
