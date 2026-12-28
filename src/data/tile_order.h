#pragma once
#include "tile_arrays.h"

namespace cca::tiles {
// Stable ordering on the low 'bits' of the first unsigned field. An
// item's destination is the sum of populations of earlier digits,
// earlier runs of this digit, and earlier peers in its own run.
// Row size affects neither address identity nor stability.
struct Order {
    Byte *source,*dest;
    DigitRun* runs;
    Size *bases,count,n,grain;
    Slot32 words,bits;
    To<Byte*> done;

    template<bool Place> static void move(const Pages& slab,mesh_tile x,mesh_tile) {
        const auto& r=*row<DigitRun>(slab,x,0);
        const Byte* input=slab.data()+r.source;
        const auto stride=4*r.words;
        auto read=[&](Size i) {
            Slot64 v=0;
            std::memcpy(&v,input+i*stride,r.wide?8:4);
            return (v>>r.shift)&31;
        };
        auto* bases=reinterpret_cast<Size*>(slab.data()+r.prefix);
        Size offset[DigitRun::radix]{};
        if(!Place || r.rows==1) {
            for(Size i=0;i<r.count;++i) ++offset[read(i)];
            Size total=0;
            for(Size j=0;j<DigitRun::radix;++j) {
                if constexpr(Place) {
                    auto old=std::exchange(offset[j],total);
                    total+=old;
                } else bases[r.rows*j+r.ordinal]=offset[j];
            }
        } else {
            for(Size j=0;j<DigitRun::radix;++j) offset[j]=bases[r.rows*j+r.ordinal];
        }
        if constexpr(Place) {
            auto* output=slab.data()+r.destination;
            for(Size i=0;i<r.count;++i) {
                Size k=offset[read(i)]++;
                copy_bytes(output+k*stride,input+i*stride,stride);
            }
        }
    }
    void pass(Worker& w,Slot32 shift) {
        auto& s=w.team->pages();
        const Size full_cols=32*ceil_div(grain,512);
        const Size tail=count-(n-1)*grain;
        const Size columns=(n-1)*full_cols+32*ceil_div(tail,512);
        auto fill=[this,&s,shift,full_cols](Size j) {
            const auto start=j*grain;
            runs[j]={byte_offset(s,source+start*words*4),byte_offset(s,dest),
                     bases?byte_offset(s,bases):0,n,j,words,Slot32(std::min(grain,count-start)),shift,Slot32(bits>32),j*full_cols};
        };
        auto issue=[this,shift,columns](Worker& lane) {
            auto& pages=lane.team->pages();
            const auto x=borrow(pages,runs,n,sizeof(DigitRun)/8,8,TILE_I64);
            auto place=[this,x,shift,columns](Worker& q,Size) {
                const auto traffic=8*words*count+sizeof(DigitRun)*n+8*DigitRun::radix*(n>1?n:0);
                RowPool::offer(q,Kernel::Permute,move<true>,x,count,traffic,12*count,
                    [this,shift](Worker& r) {
                        const Slot32 next=shift+DigitRun::depth;
                        if(next>=bits) {done(r,dest);return;}
                        std::swap(source,dest);
                        pass(r,next);
                    },nullptr,columns);
            };
            if(n==1) {place(lane,count);return;}
            const Size cells=DigitRun::radix*n;
            RowPool::offer(lane,Kernel::Census,move<false>,x,count,4*count+8*cells,6*count,
                [this,cells,place](Worker& q){ranks(q,cells,bases,place);},nullptr,columns);
        };
        if(n==1) {fill(0);issue(w);return;}
        const Grid grid{n,0,0,std::max<Size>(1,ceil_div(n,std::max<Size>(1,w.team->size())*4)),sizeof(DigitRun)};
        map_tiles(w,grid,[fill](Worker&,Size j){fill(j);},issue);
    }
    template<class T,class Done>
    static void by_key(Worker& w,Arena& home,T* input,Size count,Slot32 bits,Done done,Arena* alternate=nullptr) {
        if(count<2 || !bits) {done(w,input);return;}
        const auto width=std::max<Size>(32,std::bit_floor(hardware().l1/4/sizeof(T)));
        const auto groups=ceil_div(count,width);
        auto end=To<Byte*>::bind(w,[done](Worker& q,Byte* x){done(q,reinterpret_cast<T*>(x));});
        auto* a=home.make<Order>(reinterpret_cast<Byte*>(input),
            reinterpret_cast<Byte*>((alternate?*alternate:home).array<T>(count)),home.array<DigitRun>(groups),
            groups==1?nullptr:home.array<Size>(groups*DigitRun::radix+1),
            count,groups,width,Slot32(sizeof(T)/4),bits,end);
        a->pass(w,0);
    }
};
} // namespace cca::tiles
