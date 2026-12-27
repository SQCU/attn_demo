#pragma once
#include "tile_order.h"

namespace cca::tiles {
// A support plane is sorted. Inherited supports concatenate such planes.
// Keep just the assignments in the requested window and use the same
// stable digit order as the spatial records. Storage follows occupied
// addresses even when the enclosing extent is much larger.
struct Bindings {
    std::span<const Slot64> sites;
    std::span<const int64_t> values;
    Byte* out;
    Size lo,extent;
    bool wide,differential;
    std::atomic<bool>* valid=nullptr;

    // For a sorted interval, the only information its successor can
    // need is the last key and XOR of that key's suffix. Concatenation
    // is associative. All lower keys in the left interval are closed.
    void project(Worker& w,BindingEntry* entries,Size n,BindingEntry* parent,
                 unsigned step,To<BindingEntry*> done) const {
        Vectors v{};
        const bool fold=entries && differential;
        const Size mode=Size(wide)+2*Size(differential)+4*Size(entries!=nullptr)+step+
                        32*Size(parent!=nullptr);
        v.threads=align(n,32);
        v.args.shape[0]=lo;v.args.shape[1]=extent;
        v.args.shape[2]=n;v.args.shape[3]=mode;
        if(entries) v.set(w,0,entries,n,TILE_I64,step!=BindingPrefix);
        else {
            v.set(w,0,sites.data(),n,TILE_I64,true);
            v.set(w,1,values.data(),n,TILE_I64,true);
        }
        if(parent) v.set(w,3,parent,ceil_div(n,32),TILE_I64,step!=BindingFold);
        if(!step) {
            if(wide) v.set(w,2,reinterpret_cast<int64_t*>(out),extent,TILE_I64,false);
            else v.output(w,2,out,extent);
        }
        const Size bytes=16+(step==BindingFold?1:step?8:wide?8:differential?2:1);
        const Size grain=std::bit_floor(hardware().l1/(4*bytes));
        v.row_threads=grain;
        v.repeats=fold;
        v.map(w,{Kernel::Restore,n,n*bytes,n*(fold?16:entries?5:2)},
            {ceil_div(n,grain),0,0,1,grain*bytes},
            [a=*this,entries,n,grain,fold,step,parent](Worker&,Size j) {
                const Size stop=std::min((j+1)*grain,n);
                for(Size start=j*grain;start<stop;start+=32) {
                    const Size block=start/32,end=std::min(stop,start+32);
                    BindingEntry last=step!=BindingFold && block && parent?
                        parent[block-1]:BindingEntry{};
                    for(Size i=start;i<end;++i) {
                        const auto k=entries?entries[i].target:a.sites[i]-a.lo;
                        auto value=entries?entries[i].value:Slot64(a.values[i]);
                        if(fold) value=Byte(value)^(last.target==k?last.value:0);
                        last={k,value};
                        if(step==BindingPrefix) entries[i].value=value;
                        if(step || k>=a.extent || (entries && i+1<n && entries[i+1].target==k)) continue;
                        if(a.wide) reinterpret_cast<int64_t*>(a.out)[k]=int64_t(value);
                        else if(a.differential) a.out[k]^=Byte(value);
                        else a.out[k]=Byte(value);
                    }
                    if(step==BindingFold) parent[block]=last;
                }
            },[done,entries](Worker& q){done(q,entries);});
    }
    void restore(Worker& w,BindingEntry* p,Size n,unsigned step,To<BindingEntry*> done) const {
        const auto groups=ceil_div(n,32);
        if(groups==1 || !differential || !p) {
            project(w,p,n,nullptr,step,done);
            return;
        }
        auto* tail=w.output.array<BindingEntry>(groups);
        project(w,p,n,tail,BindingFold,To<BindingEntry*>::bind(w,[=,a=*this](Worker& q,BindingEntry*){
            a.restore(q,tail,groups,BindingPrefix,To<BindingEntry*>::bind(q,[=](Worker& r,BindingEntry*){
                a.project(r,p,n,tail,step,done);
            }));
        }));
    }
    void place(Worker& w,BindingEntry* p,Size n) const {
        restore(w,p,n,0,To<BindingEntry*>{nullptr,[](void*,Worker&,BindingEntry*){}});
    }
    template<class Ready>
    void window(Worker& w,Size* ranks,BindingEntry* entries,Ready ready) const {
        const auto n=sites.size();
        Vectors v{};
        v.threads=align(n,32);
        v.args.shape[0]=lo;v.args.shape[1]=extent;
        v.args.shape[2]=n;v.args.shape[3]=Size(entries!=nullptr);
        v.set(w,0,sites.data(),n,TILE_I64,true);
        v.set(w,1,ranks,ceil_div(n,32),TILE_I64,entries!=nullptr);
        if(entries) {
            v.set(w,2,values.data(),n,TILE_I64,true);
            v.set(w,3,entries,ranks[ceil_div(n,32)],TILE_I64,false);
        }
        const Size grain=hardware().l1/128;
        v.row_threads=grain;
        v.map(w,{Kernel::IndexBindings,n,(entries?32:8)*n,n*4},
            {ceil_div(n,grain),0,0,1,grain*32},[a=*this,n,entries,ranks,grain](Worker&,Size j){
                const auto end=std::min(n,(j+1)*grain);
                for(auto first=j*grain;first<end;first+=32) {
                    auto& base=ranks[first>>5];
                    Size k=entries?base:0;
                    for(auto i=first;i<std::min(end,first+32);++i) {
                        auto at=a.sites[i]-a.lo;
                        if(at>=a.extent) continue;
                        if(entries) entries[k]={at,Slot64(a.values[i])};
                        ++k;
                    }
                    if(!entries) base=k;
                }
            },ready);
    }
    void apply(Worker& w,bool distinct) const {
        const auto n=sites.size();
        if(!n) return;
        if(!extent) {if(valid) valid->store(false);return;}
        if(distinct || n==1) {
            if(valid && sites.back()-lo>=extent) valid->store(false);
            place(w,nullptr,n);
            return;
        }
        const Size groups=ceil_div(n,32);
        auto* bases=w.output.array<Size>(groups+1);
        window(w,bases,nullptr,[a=*this,bases,groups,n](Worker& q) {
            ranks(q,groups,bases,[=](Worker& r,Size count) {
                if(a.valid && count!=n) a.valid->store(false);
                if(!count) return;
                auto* p=r.output.array<BindingEntry>(count);
                a.window(r,bases,p,[=](Worker& t){
                    Order::by_key(t,t.output,p,count,std::bit_width(a.extent-1),
                        [a,count](Worker& u,BindingEntry* sorted){a.place(u,sorted,count);});
                });
            });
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
