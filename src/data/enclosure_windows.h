// A balanced Haar fold needs no concatenation and no second coefficient
// field. Keep each smooth value at the left child and each newly committed
// detail at the right child. The logical Mallat row is a small permutation.
// Public site numbers always come from Frontier, even on a ragged last FFT.
#pragma once
#include "enclosure_order.h"
#include <cmath>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace enclosure {
struct WindowBand {
    U count,low,high,channels,pitch;
    double unit;
    Index physical;

    WindowBand(U n,U lo,U hi,U width,U c,double half)
        : count(n),low(lo),high(hi),channels(c),unit(half),physical(n) {
        if (!n || lo>=hi || !c || !width || width%c || width>UINT64_MAX/2/(hi-lo)/n)
            throw invalid_argument("invalid temporal strip");
        pitch=(hi-lo)*width*2;
        for (U span=1;span<n;span*=2) {
            const U smooth=(n-1)/(2*span)+1;
            for (U i=span,j=smooth;i<n;i+=2*span) physical[j++]=i;
        }
    }
    void extent(size_t n) const {
        if (n!=pitch*count) throw invalid_argument("temporal band size");
    }
    static void pair(double* __restrict a,double* __restrict b,U n,double unit) {
        for (U j=0;j<n;++j) {
            double u=a[j],v=b[j];
            a[j]=(u+v)*unit;
            b[j]=(u-v)*unit;
        }
    }
    void rotate(std::span<double> data,bool inverse) const {
        extent(data.size());
        auto level=[&](U span) {
            U i=0;
            for (;i+2*span<=count;i+=2*span)
                pair(data.data()+i*pitch,data.data()+(i+span)*pitch,pitch,unit);
            if (i+span>=count) return;
            // The only partial pair at this level. Each subtree is
            // weighted by the square root of its actual leaf fraction.
            double left=std::sqrt(double(span)/double(count-i));
            double right=std::sqrt(double(count-i-span)/double(count-i));
            double* a=data.data()+i*pitch;
            double* b=a+span*pitch;
            for (U j=0;j<pitch;++j) {
                double u=a[j],v=b[j];
                a[j]=left*u+right*v;
                b[j]=right*u-left*v;
            }
        };
        if (inverse) for (U k=std::bit_floor(count-1);k;k>>=1) level(k);
        else for (U k=1;k<count;k*=2) level(k);
    }

    struct Layout {
        const WindowBand& band;
        const Frontier::Strip& strip;
        U components,part;
        double scale;
        double* data;

        // Each last-axis group is contiguous except for the 2 x C
        // transpose from interleaved complex FFT to public lane order.
        double* locate(const Index& x) const {
            U cell=0;
            for (U a=2;a<x.size();++a)
                cell=cell*(strip.stop[a]-strip.start[a])+x[a]-strip.start[a];
            const U row=band.physical[x[0]]*band.pitch;
            return data+row+(x[1]-band.low)*(band.pitch/(band.high-band.low))
                       +cell*(2*band.channels);
        }
    };
    struct Gather {
        const Frontier::Strip& strip;
        const Layout& geometry;
        List& values;

        void leaf(const Index& x,U site,U width) {
            auto p=geometry.locate(x);
            const double s=geometry.scale;
            const U c=geometry.band.channels;
            auto add=[&](U pos,I v) {
                if (v) values.emplace_back(pos,v);
            };
#if defined(__aarch64__)
            if (geometry.components==2 && c==2) {
                for (U k=0;k<width;k+=4,p+=4) {
                    const auto z=vld2q_f64(p);
                    const auto a=vcvtnq_s64_f64(vmulq_n_f64(z.val[0],s));
                    const auto b=vcvtnq_s64_f64(vmulq_n_f64(z.val[1],s));
                    if (!(vmaxvq_u32(vreinterpretq_u32_s64(vorrq_s64(a,b))))) continue;
                    add(site+k,a[0]); add(site+k+1,a[1]);
                    add(site+k+2,b[0]); add(site+k+3,b[1]);
                }
                return;
            }
#endif
            for (U k=0;k<width;k+=geometry.components*c,p+=2*c)
                for (U q=0;q<geometry.components;++q)
                    for (U j=0;j<c;++j)
                        add(site+k+q*c+j,I(std::nearbyint(s*p[2*j+q+geometry.part])));
        }
    };
    struct Scatter : Frontier::Occupied {
        const Frontier::Strip& strip;
        const Layout& geometry;
        void leaf(const Index& x,U first,U width) {
            auto p=geometry.locate(x);
            const U c=geometry.band.channels;
            const U components=geometry.components;
            const double unit=1./geometry.scale;
            source.visit([&](const auto& rows) {
                do {
                    auto e=rows[cursor++];
                    U k=e.site-first;
                    U offset;
                    if (components==2 && c==2) offset=(k&~U(3))|((k&1)<<1)|((k&2)>>1);
                    else if (components==1) offset=2*k+geometry.part;
                    else offset=2*(k/(2*c)*c+k%c)+(k/c)%2;
                    p[offset]=e.value*unit;
                } while (cursor<rows.size() && rows[cursor].site-first<width);
            });
        }
    };

    void transfer(const Frontier& f,const Index& origin,const Index& shape,
                  std::span<double> data,Collector* to,const Relation* from,
                  unsigned part,double scale) const {
        extent(data.size());
        if (origin.size()!=f.end.size() || shape.size()!=origin.size() || shape.size()<2 ||
            bool(to)==bool(from) || f.lanes%channels)
            throw invalid_argument("invalid window strip");
        const U components=f.lanes/channels;
        U cells=pitch/(high-low)/2/channels;
        for (size_t j=2;j<shape.size();++j) {
            if (!shape[j] || cells%shape[j]) throw invalid_argument("spatial strip shape");
            cells/=shape[j];
        }
        if (cells!=1 || !components || components>2 || part>2-components ||
            origin[0]>=count || shape[0]>count-origin[0] ||
            origin[1]<low || origin[1]>=high || shape[1]>high-origin[1] || !(scale>0))
            throw invalid_argument("temporal coordinate outside strip");
        Frontier::Strip strip(origin,shape,f.lanes,
            shape[0]*shape[1]*(pitch/(high-low)/2)*components);
        Layout geometry{*this,strip,components,part,scale,data.data()};
        if (to) {
            Gather gather{strip,geometry,to->entries};
            f.run(gather);
        } else {
            Scatter scatter{{from->entries},strip,geometry};
            f.run(scatter);
        }
    }
};
} // namespace enclosure
