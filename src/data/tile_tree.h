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
    Slot64 raw(Size j) const {
        Slot64 x;std::memcpy(&x,wire.data()+8*j,8);return x;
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
        if(local) v.set(w,2,local,words,TILE_I16,reading);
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
    // One survey covers both the incoming support frontier and the
    // rank index used by a dense consumer. A failed word j contributes
    // ~j to the reduction, with earlier failures absorbing later ones.
    template<class Done>
    void index(Worker& w,Slot64 tail,bool nonempty,bool positions,Done done) {
        const auto groups=ceil_div(words,32);
        if(positions) local=w.output.array<Slot16>(words);
        block=w.output.array<Size>(groups+1);
        auto v=ports(w,false);
        v.args.shape[2]=Size(nonempty)+2*Size(positions);v.args.shape[3]=tail;
        v.threads=groups*32;
        v.map(w,{Kernel::TreeRank,words,(positions?10:8)*words+8*groups,words*2},
              {groups,0,0,1,328},[op=*this,nonempty,tail](Worker&,Size j) {
                const auto stop=std::min(op.words,(j+1)*32);
                Size i=j*32,total=0;
                auto* t=op.size?&op.owner(i,&ByteRoot::word):nullptr;
                for(;i<stop;++i) {
                    if(t && i>=t->word+t->count) ++t;
                    const auto mask=t?op.word(*t,i-t->word):op.raw(i);
                    if((nonempty && !mask) || (i+1==op.words && (mask&~tail))) {total=~i;break;}
                    if(op.local) op.local[i]=Slot16(total);
                    total+=std::popcount(mask);
                }
                op.block[j]=total;
              },[op=*this,groups,done](Worker& q) {
                ranks(q,groups,op.block,[op,done](Worker& r,Size total){done(r,op,total);},!op.size);
              });
    }
    void run(Worker& w) {
        if(size) index(w,UINT64_MAX,false,true,[](Worker& q,const ByteTrees& op,Size){op.emit(q);});
    }
    // Internal edges can also name (parent mask, child bit) directly.
    // In that case the position in the sparse mask stream is the base.
    template<class Done>
    void expand(Worker& w,const Slot64* bases,Slot64* sites,Size total,Size shift,Done done) const {
        Vectors v{};
        v.args.shape[0]=shift;v.args.shape[1]=bases==nullptr;
        v.threads=words*32;
        if(bases) v.set(w,0,bases,words,TILE_I64,true);
        v.input(w,1,wire.data(),wire.size());
        v.set(w,2,local,words,TILE_I16,true);
        v.set(w,3,block,ceil_div(words,32),TILE_I64,true);
        v.set(w,4,sites,total,TILE_I64,false);
        v.map(w,{Kernel::TreeSites,total,18*words+8*total,3*total},
              {words,0,0,1,18+8*ceil_div(total,words)},
              [op=*this,bases,sites,shift](Worker&,Size i) {
                const auto start=op.rank(i);
                auto bits=op.raw(i);
                Register{{bits}}.each([&](unsigned,unsigned k,unsigned n) {
                    sites[start+n]=(bases?bases[i]:i*64)+(Slot64(k)<<shift);
                });
              },done);
    }
    static Size survey(Bytes words,Slot64 tail,bool nonempty,Size shift,
                       const Slot64* bases,std::vector<Slot64>& dst) {
        auto& team=Team::local();
        Team::Scratch lifetime(team);
        auto& w=team.resume();
        ByteTrees input{words,{},{},nullptr};
        input.words=words.size()/8;
        Size count=0;
        input.index(w,tail,nonempty,bases!=nullptr,
            [bases,shift,&dst,&count](Worker& r,const ByteTrees& op,Size n){
                count=n;
                if(bases && n && !(n>>63)) {
                    const auto before=dst.size();
                    dst.resize(before+n);
                    op.expand(r,bases,dst.data()+before,n,shift,[](Worker&){});
                }
            });
        team.finish();
        return count;
    }
};
} // namespace cca::tiles
