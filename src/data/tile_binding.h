#pragma once
#include "tile_order.h"

namespace cca::tiles {
// A freshly decoded support has one write per increasing site. Inherited
// support may contain the same address in several disclosures. Stable
// grouping gives the last occurrence ownership, including all XOR terms.
// Only references move in the ordering pass. Neither its scratch nor its
// scheduling depends on the possibly enormous declared address space.
struct Bindings {
    std::span<const Slot64> sites;
    std::span<const int64_t> values;
    Byte* out;
    Size lo,extent;
    bool wide,differential;
    std::atomic<bool>* valid=nullptr;
    void place(Worker& w,const BindingEntry* entries) const {
        const auto n=sites.size();
        if(valid && (entries?entries[n-1].target:sites.back()-lo)>=extent) valid->store(false);
        Vectors v{};
        const Size mode=Size(wide)+2*Size(differential)+4*Size(entries!=nullptr);
        v.threads=n;
        v.args.shape[0]=lo;v.args.shape[1]=extent;
        v.args.shape[2]=n;v.args.shape[3]=mode;
        if(entries) v.set(w,0,entries,n,TILE_I64,true);
        else v.set(w,0,sites.data(),n,TILE_I64,true);
        v.set(w,1,values.data(),n,TILE_I64,true);
        if(wide) v.set(w,2,reinterpret_cast<int64_t*>(out),extent,TILE_I64,false);
        else v.output(w,2,out,extent);
        const Size bytes=(entries?24:16)+(wide?8:differential?2:1);
        const Size grain=hardware().l1/(4*bytes);
        v.map(w,{Kernel::Restore,n,n*bytes,n*(entries?5:2)},
            {ceil_div(n,grain),0,0,1,grain*bytes},
            [a=*this,entries,n,grain](Worker&,Size j) {
                const Size stop=std::min((j+1)*grain,n);
                for(Size i=j*grain;i<stop;++i) {
                    const auto k=entries?entries[i].target:a.sites[i]-a.lo;
                    if(k>=a.extent || (entries && i+1<n && entries[i+1].target==k)) continue;
                    const auto value=a.values[entries?entries[i].source:i];
                    if(a.wide) reinterpret_cast<int64_t*>(a.out)[k]=value;
                    else if(a.differential) {
                        auto x=Byte(value);
                        if(entries) for(auto p=i;p && entries[p-1].target==k;)
                            x^=Byte(a.values[entries[--p].source]);
                        a.out[k]^=x;
                    } else a.out[k]=Byte(value);
                }
            },[](Worker&){});
    }
    void apply(Worker& w,bool distinct) const {
        const auto n=sites.size();
        if(!n) return;
        if(!extent) {if(valid) valid->store(false);return;}
        if(distinct || n==1) {place(w,nullptr);return;}
        auto* index=w.output.array<BindingEntry>(n);
        Vectors v{};
        v.threads=n;
        v.args.shape[0]=lo;v.args.shape[1]=extent;
        v.set(w,0,sites.data(),n,TILE_I64,true);
        v.set(w,1,index,n,TILE_I64,false);
        const Size grain=hardware().l1/(4*24);
        v.map(w,{Kernel::IndexBindings,n,24*n,n*2},
            {ceil_div(n,grain),0,0,1,grain*24},[a=*this,n,index,grain](Worker&,Size j){
                const auto end=std::min(n,(j+1)*grain);
                for(auto i=j*grain;i<end;++i) index[i]={std::min<Slot64>(a.sites[i]-a.lo,a.extent),i};
            },[a=*this,n,index](Worker& q) {
                Order::by_key(q,q.output,index,n,std::bit_width(a.extent),
                    [a](Worker& r,BindingEntry* sorted){a.place(r,sorted);});
            });
    }
};

// An action is a slice of an already ordered significance run and a
// value slice. A new sign replaces the accumulated value. A refinement
// changes the magnitude with the sign in force at that point. The
// receiver owns the output interval through the whole composition.
struct Refinements {
    std::span<const Slot64> sites;
    std::span<const int64_t> values;
    std::span<const Refinement> steps;
    std::span<int64_t> out;
    void run(Worker& w) const {
        if(steps.empty() || out.empty()) return;
        Vectors v{};
        v.threads=align(out.size(),32);
        v.args.shape[0]=out.size();
        v.args.shape[1]=steps.size();
        v.set(w,0,sites.data(),sites.size(),TILE_I64,true);
        v.set(w,1,values.data(),values.size(),TILE_I64,true);
        v.set(w,2,steps.data(),steps.size(),TILE_I64,true);
        v.set(w,3,out.data(),out.size(),TILE_I64,false);
        const auto grain=std::bit_floor(hardware().l1/(sizeof(int64_t)*4));
        v.row_threads=grain;
        v.repeats=steps.size();
        Size n=0;
        for(auto step:steps) n+=step.count;
        v.map(w,{Kernel::Refine,n,16*n+out.size_bytes()+steps.size_bytes(),n*8},
            {ceil_div(out.size(),grain),0,0,1,grain*sizeof(int64_t)},
            [a=*this,grain](Worker&,Size j) {
                const auto lo=j*grain,hi=std::min(lo+grain,a.out.size());
                for(auto step:a.steps) {
                    const auto* first=a.sites.data()+step.sites;
                    const auto* end=first+step.count;
                    if(*first>=hi || end[-1]<lo) continue;
                    const auto mag=Slot64(1)<<(step.code>>1);
                    for(auto* p=std::lower_bound(first,end,lo);p<end && *p<hi;++p) {
                        auto& x=a.out[*p];
                        const auto bit=a.values[step.values+Size(p-first)]!=0;
                        if(step.code&1) x=int64_t(bit?-mag:mag);
                        else if(bit) x=int64_t(Slot64(x)+(x<0?-mag:mag));
                    }
                }
            },[](Worker&){});
    }
};
} // namespace cca::tiles
