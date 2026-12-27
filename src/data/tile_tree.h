// Dense output is optional. In this reader the only auxiliary index
// on the wire is a 16-bit local rank per present mask, plus one full
// rank per 32 masks. The scatter has one independent 64-byte row.
#pragma once
#include "tile_arrays.h"

namespace cca::tiles {
struct ByteTrees {
    Bytes wire,prior;
    std::span<Byte> output;
    ByteRoot* roots;
    Size size=0,words=0,rows=0,bytes=0;
    Slot16* local=nullptr;
    Size* block=nullptr;
    void add(Size n,Size start,Size count,Size values,Slot64 mask,Size shift,bool x) {
        roots[size++]={words,rows,n,start,count,values,mask,shift,2*bytes+Size(x)};
        words+=count;
        rows+=ceil_div(n,64);
        bytes+=n;
    }
    const ByteRoot& owner(Size i,Slot64 ByteRoot::*axis) const {
        return *(std::upper_bound(roots,roots+size,i,[axis](Size k,const auto& t){
            return k<t.*axis;
        })-1);
    }
    Slot64 word(const ByteRoot& t,Size j) const {
        if(!t.shift) return t.head;
        Slot64 x;
        std::memcpy(&x,wire.data()+t.wire+8*j,8);
        if constexpr(std::endian::native==std::endian::big) x=__builtin_bswap64(x);
        return x;
    }
    Size rank(Size i) const {return block[i>>5]+local[i];}
    void read(Size row) const {
        const auto& t=owner(row,&ByteRoot::row);
        const Size base=(row-t.row)*64,at=(t.target>>1)+base;
        const auto origin=rank(t.word);
        Size j=0;
        auto mask=word(t,j);
        for(auto shift=t.shift;shift && mask;shift-=6) {
            const auto k=(base>>shift)&63;
            if(!(mask&Register::lane(k))) {mask=0;break;}
            j=first_child(rank(t.word+j),origin)+Register::rank(mask,k);
            mask=word(t,j);
        }
        auto out=output.subspan(at,std::min<Size>(64,t.extent-base));
        if(mask) {
            const Size value=t.values+first_child(rank(t.word+j),origin)-t.count;
            scatter_octets(out,wire.subspan(value,std::popcount(mask)),mask);
        } else std::memset(out.data(),0,out.size());
        if((t.target&1) && at<prior.size())
            for(Size k=0;k<std::min(out.size(),prior.size()-at);++k) out[k]^=prior[at+k];
    }
    Vectors ports(Worker& w,bool reading) const {
        Vectors v{};
        v.args.shape[0]=size;v.args.shape[1]=words;v.args.shape[2]=prior.size();
        v.set(w,0,roots,size,TILE_I64,true);
        v.input(w,1,wire.data(),wire.size());
        v.set(w,2,local,words,TILE_I16,reading);
        v.set(w,3,block,ceil_div(words,32),TILE_I64,reading);
        if(reading) {
            v.input(w,4,prior.data(),prior.size());
            v.output(w,5,output.data(),output.size());
        }
        return v;
    }
    void emit(Worker& w) const {
        auto v=ports(w,true);
        v.threads=rows*32;
        v.map(w,{Kernel::TreeRead,bytes,bytes+wire.size()+2*words+std::min(bytes,prior.size()),
                 bytes*2+rows*8},{rows,0,0,1,128},
                 [op=*this](Worker&,Size i){op.read(i);},[](Worker&){});
    }
    void run(Worker& w) {
        if(!size) return;
        const auto groups=ceil_div(words,32);
        local=w.output.array<Slot16>(words);
        block=w.output.array<Size>(groups+1);
        auto v=ports(w,false);
        v.threads=groups*32;
        v.map(w,{Kernel::TreeRank,words,10*words+8*groups,words*2},
               {groups,0,0,1,328},[op=*this](Worker&,Size j) {
                 const auto stop=std::min(op.words,(j+1)*32);
                 Size i=j*32,total=0;
                 auto* t=&op.owner(i,&ByteRoot::word);
                 for(;i<stop;++i) {
                     if(i>=t->word+t->count) ++t;
                     op.local[i]=Slot16(total);
                     total+=std::popcount(op.word(*t,i-t->word));
                 }
                 op.block[j]=total;
               },[op=*this,groups](Worker& q) {
                 ranks(q,groups,op.block,[op](Worker& r,Size){op.emit(r);});
               });
    }
};
} // namespace cca::tiles
