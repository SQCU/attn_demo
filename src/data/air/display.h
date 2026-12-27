#pragma once
#include "digits.h"

namespace cca::air {
template<int Phase> void accumulate(Region& r) {
    Rank32<Phase> scan(r,sizeof(tiles::DisplayDelta)/8,true);
    V s=scan.slab,q=s.as(TY_GI32),desc=s.addr(scan.row);
    V w=r.arg(Phase?5:3).addr(desc.load(0));
    V cell=desc.load(1)>>3,mask=w.as(TY_GI64).load(2);
    V before=s.load(cell),prior=desc.load(2)>>2,dest=s.load(cell+1)>>2;
    auto delta=read_digits(r,scan,w,mask);
    if constexpr(Phase==1) return;
    std::array<V,2> value,bit;
    V zero=r.u32(0),here=zero,lane=scan.lane;
    for(unsigned j=0;j<2;++j) {
        bit[j]=r.u64(1)<<(lane.u64()*2+j);
        V old=r.where((before&bit[j])!=0,zero,[&]{
            return q.load(prior+pop(before&(bit[j]-1)));
        });
        value[j]=old+delta[j];
        here=here|choose(value[j]!=0,r.u32(1u<<j),0);
    }
    V active=live_bits(r,here);
    r.when(lane==0,[&]{s.store(cell,active);});
    for(unsigned j=0;j<2;++j) r.when(value[j]!=0,[&]{
        q.store(dest+pop(active&(bit[j]-1)),value[j]);
    });
}

// Components are 32-bit residues. Balanced radix-256 digits permit
// addition with carry by reconstruction in the integer epilogue.
// A column has four groups of three terms in [-128,127]. Its largest
// possible prefix magnitude is 1536, including for damaged input.
template<int Phase> void pixels(Region& r) {
    r.array<Phase>({TY_GI64,TY_GI64,TY_GI32},2);
    using Row=std::array<V,4>;
    V cfg=r.arg(0),s=r.arg(1),p=s.as(TY_GI32),out=r.arg(2);
    V width=cfg.load(0),height=cfg.load(1),depth=cfg.load(2),layers=cfg.load(3)>>3;
    V i=cfg.load(4)+r.gid().u64(),count=width*((height+1)>>1);
    V pos=min(i,count-1),x=pos%width,y=(pos/width)*2;
    auto read=[&](V layer,V site) {
        Row v;
        V bit=r.u64(1)<<(site&63);
        for(unsigned c=0;c<4;++c) {
            V page=s.load((s.load(layer+2+c)>>3)+(site>>12));
            v[c]=r.where(page!=0,r.u32(0),[&]{
                V at=(page>>3)+4*((site>>6)&63);
                V mask=s.load(at);
                return r.where((mask&bit)!=0,r.u32(0),[&]{
                    return p.load((s.load(at+1)>>2)+pop(mask&(bit-1)));
                });
            });
        }
        return tiles::opponent(v);
    };
    Rank32<Phase> scan(r);
    V zero=r.u32(0);
    std::array<V,9> result;
    if constexpr(Phase!=2) {
        auto root=read(layers,r.u64(0));
        for(unsigned c=0;c<4;++c) root[c]=root[c]+((tiles::neutral_bgra>>(8*c))&255);
        result=r.loop(std::array{r.u64(1),root[0],root[1],root[2],root[3],zero,zero,zero,zero},
            [&](auto b){return b[0]<=depth;},[&](auto b){
                V d=b[0],layer=layers+6*d,u=x>>(depth-d),v=y>>(depth-d);
                V k=u>>1,t=v>>1,w=s.load(layer),prior=s.load(layer-6),pitch=w-prior;
                V under=s.load(layer-5)*pitch+t*w,east=k<pitch,south=2*t+1<s.load(layer+1);
                const Row vacant{zero,zero,zero,zero};
                auto h=r.where(east,vacant,[&]{return read(layer,t*pitch+k);});
                auto low=r.where(south,vacant,[&]{return read(layer,under+k);});
                auto cross=r.where(east&south,vacant,[&]{return read(layer,under+prior+k);});
                b[0]=d+1;
                for(unsigned c=0;c<4;++c) {
                    V a=b[c+1]+tiles::haar_side(h[c],u.u32()&1);
                    V value=low[c]+tiles::haar_side(cross[c],u.u32()&1);
                    b[c+1]=choose(d==depth,a,a+tiles::haar_side(value,v.u32()&1));
                    b[c+5]=value;
                }
                return b;
            });
    }
    V top=zero,bottom=zero;
    auto clip=[&](V x){return choose((x>>31)!=0,0,min(x,r.u32(255)));};
    for(unsigned c=0;c<4;++c) {
        V a,b;
        V column=4*r.gid().u64()+c;
        if constexpr(!Phase) {
            V vertical=result[5+c];
            b=result[1+c]-tiles::half_floor(vertical);
            a=b+vertical;
        } else if constexpr(Phase==1) {
            V delta=result[5+c];
            std::array parts{result[1+c],0-tiles::half_floor(delta),delta};
            for(unsigned j=0;j<4;++j) for(unsigned k=0;k<3;++k) {
                V digit=(((parts[k]+0x80808080u)>>(8*j))&255)-128;
                scan.send(column,r.u32(j*3+k),digit);
            }
        } else {
            a=b=zero;
            V prev=zero;
            for(unsigned j=0;j<4;++j) {
                V second=scan.read(column,r.u32(j*3+1)).u16().i32();
                V third=scan.read(column,r.u32(j*3+2)).u16().i32();
                b=b+((second-prev)<<(8*j));
                a=a+((third-prev)<<(8*j));
                prev=third;
            }
        }
        if constexpr(Phase!=1) {
            top=top|(clip(a)<<(8*c));
            bottom=bottom|(clip(b)<<(8*c));
        }
    }
    if constexpr(Phase!=1) {
        V base=y*width+x;
        r.when(i<count,[&]{out.store(base,top);});
        r.when((i<count)&(y+1<height),[&]{out.store(base+width,bottom);});
    }
}
} // namespace cca::air
