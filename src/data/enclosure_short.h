// The small local Fourier butterflies used by short releases. The time
// lattice supplies phase, normalized carrier, signed bin order, band cuts
// and window offsets. No transform here chooses addresses or releases.
#pragma once
#include "enclosure_windows.h"

namespace enclosure {
struct ShortWindow {
    struct Z {
        double r,i;
        Z operator+(Z b) const {return {r+b.r,i+b.i};}
        Z operator-(Z b) const {return {r-b.r,i-b.i};}
        Z operator*(double x) const {return {r*x,i*x};}
    };
    struct Lane {double* data; U step;};
    std::array<Z,4> phase,carrier;
    std::array<Lane,4> bins{};
    U n,windows,width,base;
    double unit;
    ShortWindow(std::span<const double> mod,std::span<const double> ref,
                size_t items,U count,U first)
        : n(mod.size()/2),windows(count),base(first) {
        if (n<1 || n>4 || n*2!=mod.size() || ref.size()!=mod.size() ||
            !count || items%count || (items/count)%n || !items || ref[0]==0)
            throw invalid_argument("invalid short-window operands");
        width=items/windows/n;
        if (width>UINT64_MAX/8) throw invalid_argument("strip outside address space");
        unit=1/std::sqrt(double(n));
        for (U i=0;i<n;++i) {
            phase[i]={mod[2*i],mod[2*i+1]};
            carrier[i]={ref[2*i],ref[2*i+1]};
        }
    }
    void bind(std::span<double> data,const Index& indices) {
        U size=indices.size();
        if (!size || size>n) throw invalid_argument("incorrect band width");
        U step=2*width*size;
        if (data.size()%step || data.size()/step<windows || data.size()/step-windows<base)
            throw invalid_argument("missing short frequency band");
        for (U i=0;i<size;++i) {
            auto j=indices[i];
            if (j>=n || bins[j].data) throw invalid_argument("duplicate or invalid signed bin");
            bins[j]={data.data()+base*step+2*i*width,step};
        }
    }
    template<unsigned N,bool Inverse>
    void transform(double* data) const {
        for (U b=0;b<windows;++b) {
            std::array<double*,N> row;
            for (unsigned j=0;j<N;++j) row[j]=bins[j].data+b*bins[j].step;
            for (U k=0;k<width;++k) {
                std::array<Z,N> x,y;
                double pivot=0;
                if constexpr (Inverse) {
                    for (unsigned j=0;j<N;++j) x[j]={row[j][2*k],row[j][2*k+1]};
                    pivot=x[0].r;
                    x[0].r=0;
                } else {
                    for (unsigned j=0;j<N;++j) x[j]=phase[j]*data[j*width+k];
                }
                if constexpr (N==1) y=x;
                if constexpr (N==2) {
                    y[0]=x[0]+x[1];
                    y[1]=x[0]-x[1];
                }
                if constexpr (N==3) {
                    constexpr double h=(Inverse ? 1 : -1)*0.86602540378443864676;
                    auto a=x[1]+x[2],d=x[1]-x[2];
                    auto mean=x[0]-a*0.5;
                    Z q={-h*d.i,h*d.r};
                    y[0]=x[0]+a;
                    y[1]=mean+q;
                    y[2]=mean-q;
                }
                if constexpr (N==4) {
                    auto a=x[0]+x[2],b=x[1]+x[3],c=x[0]-x[2],d=x[1]-x[3];
                    Z q=Inverse ? Z{-d.i,d.r} : Z{d.i,-d.r};
                    y[0]=a+b;
                    y[2]=a-b;
                    y[1]=c+q;
                    y[3]=c-q;
                }
                for (auto& z:y) z=z*unit;
                if constexpr (Inverse) {
                    for (unsigned j=0;j<N;++j)
                        data[j*width+k]=(y[j].r*phase[j].r-y[j].i*phase[j].i)+pivot;
                } else {
                    pivot=y[0].r/carrier[0].r;
                    for (unsigned j=0;j<N;++j) {
                        auto z=y[j]-carrier[j]*pivot;
                        row[j][2*k]=j ? z.r : pivot;
                        row[j][2*k+1]=z.i;
                    }
                }
            }
            data+=N*width;
        }
    }
    void apply(double* data,bool inverse) const {
        for (U j=0;j<n;++j) if (!bins[j].data) throw invalid_argument("unbound short frequency");
        auto run=[&]<unsigned N>() {
            if (inverse) transform<N,true>(data);
            else transform<N,false>(data);
        };
        switch (n) {
            case 1:return run.template operator()<1>();
            case 2:return run.template operator()<2>();
            case 3:return run.template operator()<3>();
            case 4:return run.template operator()<4>();
        }
    }
};
} // namespace enclosure
