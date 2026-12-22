// One decoder for a window of CCC IDs and their inherited closure addresses.
#pragma once
#include "ccc_grid.h"
#include "ccc_training.h"
#include <cmath>

namespace training {
struct Batch {
    int count,length;
    Array packed;
    Batch(std::span<const ccc::Word> w,int n,int t)
        :count(n),length(t),packed(w.data(),{n,int(ccc::stride(t))},mx::uint16) {}
    Array column(int start) const {
        return mx::astype(mx::slice(packed,{0,start},{count,start+length}),mx::int32);
    }
    Array inputs() const {return column(0);}
    Array targets() const {return mx::reshape(column(1),{-1});}
    Array scopes() const {return column(length+1);}
};

// Forward and activation adjoint use 16-feature block NVFP4 scales.
// Keep the weight derivative on BF16 GEMM so no quantizer groups tokens.
// The fixed gain protects small derivatives before the FP4 cast.
inline Fn product(float gain) {
    return mx::custom_vjp([](const Arrays& in) {
        return Arrays{mx::qqmm(in[0],in[1],{},16,4,"nvfp4")};
    },[gain](const Arrays& in,const Arrays& dy,const Arrays&) {
        auto d=mx::contiguous(dy[0]);
        auto dx=mx::qqmm(d*gain,mx::contiguous(mx::transpose(in[1])),{},16,4,"nvfp4");
        return Arrays{bf(dx/gain),bf(mx::matmul(mx::transpose(d),in[0]))};
    });
}
inline Array rms(const Array& x) {
    return mx::fast::rms_norm(x,std::nullopt,1e-6f);
}
inline Array linear(const Array& x,const Array& w) {
    return mx::matmul(x,mx::transpose(w));
}

enum class Partition {shared,out,in};
struct Matrix {
    int rows,cols;
    Partition partition;
};
struct Decoder {
    const Grid& grid;
    const Layout d;
    const Fn gemm;
    std::vector<Matrix> shapes;
    Decoder(const Grid& g,Layout model):grid(g),d(model),gemm(product(d.gain)) {
        int h=d.width,ff=d.ff,shards=grid.shards();
        auto append=[&](int rows,int cols,Partition part=Partition::shared) {
            shapes.push_back({rows,cols,part});
        };
        append(d.vocabulary,h);
        for (int i=0;i<2;++i) {
            append(d.rows,d.embedding);
            append(2*h,d.embedding);
        }
        for (int i=0;i<d.depth;++i) {
            append(3*h/shards,h,Partition::out);
            append(h,h/shards,Partition::in);
            append(2*ff/shards,h,Partition::out);
            append(h,ff/shards,Partition::in);
        }
        append(d.vocabulary,h);
    }
    size_t parameters() const {
        size_t n=0;
        for (auto w:shapes)
            n+=size_t(w.rows)*w.cols*(w.partition==Partition::shared?1:grid.shards());
        return n;
    }
    Array unit(const Array& x,size_t i) const {
        auto a=fp(x);
        auto sum=mx::sum(mx::square(a),-1,true);
        if (shapes[i].partition==Partition::in) sum=reduce(sum,grid.features);
        return bf(a*mx::rsqrt(sum+1e-24f));
    }
    Arrays initialize() const {
        Arrays p;
        for (size_t i=0;i<shapes.size();++i) {
            auto [m,n,part]=shapes[i];
            uint64_t key=d.seed+i*grid.shards()+(part==Partition::shared?0:grid.column());
            auto a=mx::random::normal({m,n},mx::bfloat16,0.f,1.f,mx::random::key(key));
            p.push_back(unit(a,i));
            mx::eval(p.back());
        }
        return p;
    }

    Array embed(const Batch& batch,const Arrays& p) const {
        auto ids=batch.inputs();
        auto x=mx::take(p[0],mx::reshape(ids,{-1}),0);
        const int b=batch.count,t=batch.length;
        auto lag=[&](int n) {
            return mx::concatenate({mx::ones({b,n},mx::int32)*d.vocabulary,
                                    mx::slice(ids,{0,0},{b,t-n})},1);
        };
        auto serial=(ids+lag(1)*127+lag(2)*7879)%d.rows;
        auto closure=(ids+batch.scopes()*8191)%d.rows;
        auto retrieve=[&](const Array& addresses,int start) {
            auto e=mx::take(p[start],mx::reshape(addresses,{-1}),0);
            auto kv=mx::split(linear(e,p[start+1]),2,-1);
            auto a=mx::sum(fp(rms(x))*fp(rms(kv[0])),-1,true)/std::sqrt(float(d.width));
            return bf(mx::sigmoid(a))*kv[1];
        };
        return x+retrieve(serial,1)+retrieve(closure,3);
    }
    Array core(const Batch& batch,const Arrays& p,Arrays* cache) const {
        int b=batch.count,t=batch.length,h=d.width,n=h/(grid.shards()*d.dim);
        // Local rematerialization. Keep both collective boundaries
        // outside the checkpoint, including their duals in the VJP.
        Fn attention=[this,b,t,h,n,cache](const Arrays& in) {
            auto projected=gemm({rms(in[0]),in[1]})[0];
            auto qkv=mx::split(projected,3,-1);
            auto heads=[&](const Array& a) {
                return mx::transpose(mx::reshape(a,{b,t,n,d.dim}),{0,2,1,3});
            };
            auto rotary=[&](const Array& a) {
                return mx::fast::rope(heads(a),d.dim,false,d.base,1.f,0);
            };
            auto q=rotary(qkv[0]),k=rotary(qkv[1]),v=heads(qkv[2]);
            if (cache) {
                k=mx::contiguous(k);
                v=mx::contiguous(v);
                cache->push_back(k);
                cache->push_back(v);
            }
            auto a=mx::fast::scaled_dot_product_attention(
                q,k,v,1.f/std::sqrt(float(d.dim)),-1,"causal",{}, {},true);
            auto joined=mx::reshape(mx::transpose(a,{0,2,1,3}),{b*t,h/grid.shards()});
            return gemm({joined,in[2]});
        };
        Fn feed=[this](const Arrays& in) {
            auto expand=gemm({rms(in[0]),in[1]})[0];
            auto parts=mx::split(expand,2,-1);
            auto hidden=mx::sigmoid(parts[0])*parts[0]*parts[1];
            return gemm({hidden,in[2]});
        };
        if (!cache) {
            attention=mx::checkpoint(attention);
            feed=mx::checkpoint(feed);
        }
        auto x=embed(batch,p);
        for (int l=0;l<d.depth;++l) {
            int i=5+4*l;
            x=x+grid.combine(attention({grid.split(x),p[i],p[i+1]})[0]);
            x=x+grid.combine(feed({grid.split(x),p[i+2],p[i+3]})[0]);
        }
        return x;
    }
    Arrays prefill(const Batch& batch,const Arrays& p) const {
        Arrays cache;
        auto x=core(batch,p,&cache);
        auto last=mx::take(mx::reshape(x,{batch.count,batch.length,d.width}),batch.length-1,1);
        cache.push_back(linear(rms(last),p.back()));
        return cache;
    }
    auto backward(const Batch& batch,const Arrays& p) const {
        Fn f=[&](const Arrays& inputs) {
            auto x=rms(core(batch,inputs,nullptr));
            auto logits=fp(linear(x,inputs.back()));
            return Arrays{mx::mean(mx::fast::cross_entropy(logits,batch.targets()))};
        };
        return mx::vjp(f,p,{Array(1.f)});
    }
    // Weight shards are distinct, shared tables count once. Add these
    // statistics across feature columns, then average the three rows.
    bool count(size_t i) const {
        return grid.column()==0 || shapes[i].partition!=Partition::shared;
    }
    Array power(const Arrays& g) const {
        auto v=Array(0.f);
        for (size_t i=0;i<g.size();++i)
            // Keep the same reduction graph on the relay columns too.
            v=v+mx::sum(mx::square(fp(g[i])))*float(count(i));
        return v;
    }
    Arrays average(const Arrays& g) const {
        Arrays a;
        for (size_t i=0;i<g.size();++i) {
            // Independent embedding scatter-adds can accumulate in
            // different orders. Reduce each shared table across its
            // complete set of owners to commit one identical update.
            auto& team=shapes[i].partition==Partition::shared?grid.all:grid.replicas;
            a.push_back(reduce(g[i],team)/float(team.size()));
        }
        return a;
    }
    Arrays update(const Arrays& p,const Arrays& mean,float lr) const {
        Arrays next;
        for (size_t i=0;i<p.size();++i)
            next.push_back(unit(fp(p[i])-lr*mean[i],i));
        return next;
    }
};
} // namespace training
