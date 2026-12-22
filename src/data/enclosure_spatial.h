// Native lowering of the two finite_axes spatial butterflies. Fold y
// before x. Every row is stored at its final logical y address. The two
// transient x rows shrink toward one sample and never contain a frame.
#pragma once
#include "enclosure_windows.h"

namespace enclosure {
struct Spatial {
    U height,width,lanes,pitch;
    double unit;
    Index row,lengths;
    std::vector<double> scratch;

    Spatial(U h,U w,U c,U size,double scale):height(h),width(w),lanes(c),unit(scale) {
        if (!h || !w || !c || size%c || size/c%w || size/c/w%h || w>UINT64_MAX/2/c)
            throw invalid_argument("invalid spatial strip");
        pitch=w*c;
        auto logical=fold_order(h);
        row.resize(h);
        for (U i=0;i<h;++i) row[logical[i]]=i*pitch;
        for (U n=w;n>1;n-=n/2) lengths.push_back(n);
        scratch.resize(2*pitch);
    }

    template<bool Inverse,class Width>
    void horizontal(double* line,Width c) {
        if (lengths.empty()) return;
        auto* a=scratch.data();
        auto* b=a+pitch;
        std::copy_n(line,Inverse ? U(c) : pitch,a);
        for (size_t d=0;d<lengths.size();++d) {
            U n=lengths[Inverse ? lengths.size()-1-d : d];
            U pairs=n/2,smooth=n-pairs;
            auto* detail=line+smooth*c;
            for (U i=0;i<pairs;++i) {
                for (U k=0;k<c;++k) {
                    U j=i*c+k,q=i*(2*c)+k;
                    if constexpr (Inverse) {
                        b[q]=(a[j]+detail[j])*unit;
                        b[q+c]=(a[j]-detail[j])*unit;
                    } else {
                        b[j]=(a[q]+a[q+c])*unit;
                        detail[j]=(a[q]-a[q+c])*unit;
                    }
                }
            }
            if (n&1)
                std::copy_n(a+(Inverse ? pairs : n-1)*c,c,b+(Inverse ? n-1 : pairs)*c);
            std::swap(a,b);
        }
        std::copy_n(a,Inverse ? pitch : U(c),line);
    }

    template<bool Inverse,bool Wide=false>
    void apply(uint8_t* bytes,std::span<double> values) {
        for (size_t frame=0;frame<values.size();frame+=height*pitch) {
            auto* x=values.data()+frame;
            constexpr U pixel_bytes=Wide?2:1;
            auto* pixels=bytes+pixel_bytes*frame;
            auto fold=[&](U step) {
                for (U i=0;i+step<height;i+=step*2)
                    WindowBand::pair(x+row[i],x+row[i+step],pitch,unit);
            };
            if constexpr (!Inverse) {
                for (U i=0;i<height;++i) {
                    auto* p=pixels+i*pitch*pixel_bytes;
                    auto* dst=x+row[i];
                    for (U j=0;j<pitch;++j) {
                        if constexpr (Wide) dst[j]=int(256*p[2*j]+p[2*j+1])-32768;
                        else dst[j]=int(p[j])-128;
                    }
                }
                for (U step=1;step<height;step*=2) fold(step);
            }
            auto across=[&](auto c) {
                for (U i=0;i<height;++i) horizontal<Inverse>(x+i*pitch,c);
            };
            if (lanes==3) across(std::integral_constant<unsigned,3>{});
            else if (lanes==1) across(std::integral_constant<unsigned,1>{});
            else across(lanes);
            if constexpr (Inverse) {
                for (U step=std::bit_floor(height-1);step;step>>=1) fold(step);
                for (U i=0;i<height;++i) {
                    auto* p=pixels+i*pitch*pixel_bytes;
                    auto* src=x+row[i];
                    for (U j=0;j<pitch;++j) {
                        if constexpr (Wide) {
                            auto value=uint16_t(std::clamp(std::nearbyint(src[j]+32768.),0.,65535.));
                            p[2*j]=value>>8;
                            p[2*j+1]=value&255;
                        } else p[j]=uint8_t(std::clamp(std::nearbyint(src[j]+128.),0.,255.));
                    }
                }
            }
        }
    }
};
} // namespace enclosure
