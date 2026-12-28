// The Mesh emitter owns AIR types, SSA, metadata, bitstream and the
// executable archive. These operations construct its instruction records
// at build time. The executable contains just the resulting archive.
#pragma once
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <utility>
#include <vector>
#include "mesh.h"

namespace cca::air {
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
    V addr(V offset) const {
        int t=v.ty==TY_GI64?TY_I64:v.ty==TY_GI32?TY_I32:v.ty==TY_GI16?TY_I16:
              v.ty==TY_GF16?TY_F16:TY_I8;
        return {f,fn_gep(f,t,v,offset.u64().v)};
    }
    V load(V index) const {
        int t=v.ty==TY_GI64?TY_I64:v.ty==TY_GI32?TY_I32:v.ty==TY_GI16?TY_I16:
              v.ty==TY_GF16?TY_F16:TY_I8;
        return {f,fn_load(f,t,addr(index).v,1)};
    }
    V load(unsigned index) const {return load({f,fn_i32(f,index)});}
    void store(V index,V x) const {fn_store(f,addr(index).v,x.v,1);}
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
    void init(std::initializer_list<int> args,int reads) {
        arguments=int(args.size());
        fn_init(&f,arguments,reads,args.begin(),128,0);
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
} // namespace cca::air
