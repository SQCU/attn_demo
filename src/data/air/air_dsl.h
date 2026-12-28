#pragma once
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <utility>
#include <vector>
#include "mesh.h"
#include "tile_bits.h"

namespace cca::air {
// The Mesh emitter owns AIR types, SSA, metadata, bitstream and the
// executable archive. These operations construct its instruction records
// at build time. The executable contains just the resulting archive.

struct V {
    air_fn_t* f;
    air_val_t v;
    V literal(uint64_t n) const {return {f,fn_const64(f,v.ty,n,0)};}
    V cast(int op,int t) const {return v.ty==t?*this:V{f,fn_cast(f,op,t,v)};}
    V u32() const {return cast(v.ty==TY_I64?0:1,TY_I32);}
    V u64() const {return cast(1,TY_I64);}
    V u16() const {return cast(0,TY_I16);}
    V u8() const {return cast(0,TY_I8);}
    V i64() const {return cast(2,TY_I64);}
    V i32() const {return cast(v.ty==TY_I64?0:2,TY_I32);}
    V ashr(unsigned n) const {return {f,fn_binop(f,9,v,literal(n).v)};}
    V as(int t) const {return cast(11,t);}
    int elem_type() const {
        return v.ty==TY_GI64?TY_I64:(v.ty==TY_GI32||v.ty==TY_P3I32)?TY_I32:
               (v.ty==TY_GI16||v.ty==TY_P3I16)?TY_I16:v.ty==TY_GF16?TY_F16:TY_I8;
    }
    V addr(V offset) const {
        return {f,fn_gep(f,elem_type(),v,offset.u64().v)};
    }
    V load(V index) const {
        return {f,fn_load(f,elem_type(),addr(index).v,1)};
    }
    V load(unsigned index) const {return load({f,fn_i32(f,index)});}
    void store(V index,V x) const {fn_store(f,addr(index).v,x.v,1);}
    void store(unsigned index,V x) const {store({f,fn_i32(f,index)},x);}
    V convert(int type) const {
        return v.ty==type?*this:V{f,fn_cast(f,type==TY_F16?6:4,type,v)};
    }
};
#define CCC_BINARY(op,fun,code) \
    inline V operator op(V a,V b) {return {a.f,fun(a.f,code,a.v,b.v)};} \
    inline V operator op(V a,uint64_t b) {return a op a.literal(b);} \
    inline V operator op(uint64_t a,V b) {return b.literal(a) op b;}
CCC_BINARY(+,fn_binop,0)
CCC_BINARY(-,fn_binop,1)
CCC_BINARY(*,fn_binop,2)
CCC_BINARY(/,fn_binop,3)
CCC_BINARY(%,fn_binop,5)
CCC_BINARY(<<,fn_binop,7)
CCC_BINARY(>>,fn_binop,8)
CCC_BINARY(&,fn_binop,10)
CCC_BINARY(|,fn_binop,11)
CCC_BINARY(^,fn_binop,12)
CCC_BINARY(==,fn_cmp,32)
CCC_BINARY(!=,fn_cmp,33)
CCC_BINARY(>,fn_cmp,34)
CCC_BINARY(>=,fn_cmp,35)
CCC_BINARY(<,fn_cmp,36)
CCC_BINARY(<=,fn_cmp,37)
#undef CCC_BINARY

inline V choose(V cond,V a,V b) {return {a.f,fn_select(a.f,cond.v,a.v,b.v)};}
inline V choose(V cond,V a,uint64_t b) {return choose(cond,a,a.literal(b));}
inline V choose(V cond,uint64_t a,V b) {return choose(cond,b.literal(a),b);}
inline V min(V a,V b) {return choose(a<b,a,b);}
inline V max(V a,V b) {return choose(a>b,a,b);}
template<class... A> V intrinsic(const char* name,int type,V x,A... tail) {
    const int types[]={x.v.ty,tail.v.ty...};
    const air_val_t args[]={x.v,tail.v...};
    const auto i=fn_add_intr(x.f,name,type,std::size(types),types);
    return {x.f,fn_call(x.f,i,args,std::size(args))};
}
inline V pop(V a) {
    return a.v.ty==TY_I64?intrinsic("air.popcount.i64",TY_I64,a):
                           intrinsic("air.popcount.i32",TY_I32,a);
}
inline V simd_sum(V v) {return intrinsic("air.simd_sum.u.i32",TY_I32,v);}
inline V simd_max(V v) {return intrinsic("air.simd_max.u.i32",TY_I32,v);}
inline V ctz64(V v) {return intrinsic("air.ctz.i64",TY_I64,v,V{v.f,fn_i1(v.f,0)});}
inline V exclusive(V v) {return intrinsic("air.simd_prefix_exclusive_sum.u.i32",TY_I32,v);}
inline V unite(V v) {return intrinsic("air.simd_or.u.i32",TY_I32,v);}
inline V shuffle(V v,V lane) {return intrinsic("air.simd_shuffle.u.i32",TY_I32,v,lane.u16());}
inline V atomic_add_u32(V ptr_gi32,V delta) {return {ptr_gi32.f,emit_atomic_add_u32(ptr_gi32.f,ptr_gi32.v,delta.v,0,2)};}
inline V atomic_or_u32(V ptr_gi32,V mask) {return {ptr_gi32.f,emit_atomic_or_u32(ptr_gi32.f,ptr_gi32.v,mask.v,0,2)};}
inline V below(V i) {return (1<<i)-1;}

struct Region {
    air_fn_t& f=*ccctok_air_open();
    int block=0,arguments=0;
    Region()=default;
    Region(const Region&)=delete;
    ~Region(){ccctok_air_close(&f);}
    V arg(unsigned i) {return {&f,fn_arg(&f,i)};}
    V u32(uint32_t x) {return {&f,fn_i32(&f,int32_t(x))};}
    V u64(uint64_t x) {return {&f,fn_const64(&f,TY_I64,x,0)};}
    V gid(){return arg(arguments);}
    V lane(){return gid()&31;}
    void init(std::initializer_list<int> args,int reads,int tg_threads=128) {
        arguments=int(args.size());
        fn_init(&f,arguments,reads,args.begin(),tg_threads,0);
    }
    V tg_sram_u32(const char* name) {
        auto g=fn_add_global(&f,name,TY_SM4160,TY_P3SM4160,3,5);
        auto p8=fn_gep2(&f,TY_SM4160,TY_P3I8,g,fn_i32(&f,0),fn_i32(&f,0));
        return {&f,fn_cast(&f,11,TY_P3I32,p8)};
    }
    // Projected array maps keep all input and result slots invariant.
    // The last slot binds the shared 16-channel input or output plane.
    template<int Phase> void array(std::initializer_list<int> args,int reads) {
        if constexpr(!Phase) init(args,reads);
        else {
            std::array<int,9> ports;
            ports.fill(TY_GI8);
            unsigned j=0;
            for(int arg:args) ports[j++]=arg;
            ports.back()=TY_GF16;
            arguments=ports.size();
            fn_init(&f,arguments,reads,ports.data(),128,0);
        }
    }
    int next() {return fn_new_block(&f);}
    void enter(int b) {block=b;fn_enter_block(&f,b);}
    void branch(int b) {fn_br(&f,b);}
    void split(V c,int yes,int no) {fn_cond_br(&f,c.v,yes,no);}
    V phi(int a,V x) {return {&f,fn_phi2(&f,a,x.v)};}
    void settle(V phi,int b,V y) {fn_phi_patch_second(&f,phi.v,b,y.v);}
    template<class F> void when(V cond,F run) {
        auto yes=next(),end=next();
        split(cond,yes,end);
        enter(yes);run();branch(end);
        enter(end);
    }
    template<size_t N,class F>
    std::array<V,N> where(V cond,std::array<V,N> otherwise,F run) {
        auto skip=block,yes=next(),end=next();
        split(cond,yes,end);
        enter(yes);
        auto y=run();
        int exit=block;
        branch(end);
        enter(end);
        for(unsigned i=0;i<N;++i) {
            otherwise[i]=phi(skip,otherwise[i]);
            settle(otherwise[i],exit,y[i]);
        }
        return otherwise;
    }
    template<class F> V where(V cond,V otherwise,F run) {
        return where(cond,std::array{otherwise},[&]{return std::array{run()};})[0];
    }
    template<class T,class F> auto either(V cond,T on_true,F on_false) {
        auto yes=next(),no=next(),end=next();
        split(cond,yes,no);
        enter(yes);
        auto a=on_true();
        int left=block;
        branch(end);
        enter(no);
        auto b=on_false();
        int right=block;
        branch(end);
        enter(end);
        for(unsigned i=0;i<a.size();++i) {
            a[i]=phi(left,a[i]);
            settle(a[i],right,b[i]);
        }
        return a;
    }
    template<size_t N,class Cond,class Body>
    std::array<V,N> loop(std::array<V,N> initial,Cond cond,Body body) {
        auto from=block,head=next(),work=next(),end=next();
        branch(head);enter(head);
        std::array<V,N> x;
        for(unsigned i=0;i<N;++i) x[i]=phi(from,initial[i]);
        split(cond(x),work,end);
        enter(work);
        auto y=body(x);
        for(unsigned i=0;i<N;++i) settle(x[i],block,y[i]);
        branch(head);
        enter(end);
        return x;
    }
};

inline V shuffle64(V x,V lane) {
    return x.v.ty==TY_I32?shuffle(x,lane):
           shuffle(x.u32(),lane).u64()|(shuffle((x>>32).u32(),lane).u64()<<32);
}
inline V latest(V events) {
    for(unsigned d=1;d<64;d*=2) events=events|(events>>d);
    return events^(events>>1);
}
inline V span_rank(Region& r,V index,V row) {
    V i=(row>>6)*2;
    V ends=index.load(i+1);
    return index.load(i)+pop(ends&((r.u64(1)<<(row&63).u64())-1));
}
inline V span_rank(Region& r,V row) {return span_rank(r,r.arg(0),row);}
inline V packed_row(Region& r,V row,unsigned words) {
    return r.arg(1).load(span_rank(r,row))+row.u64()*words;
}

struct Module {
    const char* name;
    void (*lower)(Region&);
};

// The same inclusive integer sum in registers or in two adjacent
// 16-channel columns. Each local sum must be at most 2048. Column
// groups can share a surface with other operations and page sets.
template<int Phase> struct Rank32 {
    Region& r;
    V lane,row,slab,base,plane,pitch,origin;
    explicit Rank32(Region& r):r(r),lane(r.lane()) {
        if constexpr(Phase) {
            pitch=r.arg(0).load(5);plane=r.arg(8);origin=r.u64(0);
            base=(lane&15).u64()*pitch+(lane>>4).u64();
        }
    }
    Rank32(Region& r,unsigned stride,bool external=false,int tg_threads=128):r(r) {
        if constexpr(Phase==0) {
            if(external) r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI8},2,tg_threads);
            else r.init({TY_GI64,TY_GI64,TY_GI64},2,tg_threads);
        } else {
            if(external) r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI32,TY_GF16,TY_GI8},2,tg_threads);
            else r.init({TY_GI64,TY_GI64,TY_GI64,TY_GI32,TY_GF16},2,tg_threads);
        }
        lane=r.lane();
        V i=r.gid()>>5;
        slab=r.arg(2);
        if constexpr(Phase==0) {
            if(stride) row=packed_row(r,i,stride);
            else {
                V p=span_rank(r,i)*2;
                row=r.arg(1).load(p);
                origin=r.arg(1).load(p+1);
            }
        } else {
            V p=span_rank(r,i)*2;
            row=r.arg(1).load(p)+i.u64()*stride;
            origin=r.arg(1).load(p+1);
            pitch=r.arg(3).load(0).u64();plane=r.arg(4);
            base=(lane&15).u64()*pitch+(lane>>4).u64();
        }
    }
    V column(V index,V channel) const {
        return origin+index.u64()+pitch*channel.u64();
    }
    void send(V index,V channel,V value) const {
        plane.store(column(index,channel),value.u16().convert(TY_F16));
    }
    V read(V index,V channel) const {
        return plane.load(column(index,channel)).convert(TY_I16).u32();
    }
    // One column per bin per 512 sites. Every slot holds the number
    // of hits in one 32-lane ballot. The inclusive sum is at most 512.
    template<unsigned Bins> void ballot(V bin,V item,V count) const {
        send(bin+(item.u64()>>9)*Bins,(item>>5)&15,count);
    }
    template<unsigned Bins> V included(V bin,V item) const {
        return read(bin+(item.u64()>>9)*Bins,(item>>5)&15);
    }
    template<unsigned Bins> V before(V bin,V item) const {
        return r.where((item&511)!=0,r.u32(0),[&]{return included<Bins>(bin,item-32);});
    }
    template<unsigned Bins> V advance(V bin,V item) const {
        return choose((item&511)==480,included<Bins>(bin,item),0);
    }
    // Lane j owns (2j,2j+1). A single prefix on the population
    // of the pair gives both byte ranks by a one-bit correction.
    V pair_begin(V mask) {
        V shift=lane.u64()*2;
        if constexpr(!Phase) return pop(mask&((r.u64(1)<<shift)-1));
        V count=pop((mask>>shift)&3).u32();
        return (sum(count)-count).u64();
    }
    V sum(V x,unsigned field=0,unsigned fields=1) {
        return sum_at(x,(r.gid()>>5).u64()*(2*fields)+2*field);
    }
    V sum_at(V x,V offset) {
        if constexpr(Phase==0) return exclusive(x)+x;
        else {
            V j=base+offset;
            if constexpr(Phase==1) {
                plane.store(j,x.u16().convert(TY_F16));
                return x;
            } else {
                V local=plane.load(j).convert(TY_I16).u32();
                return local+choose(lane>=16,shuffle(local,r.u32(15)),0);
            }
        }
    }
};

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
