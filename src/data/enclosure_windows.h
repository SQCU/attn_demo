// A balanced Haar fold needs no concatenation and no second coefficient
// field. Keep each smooth value at the left child and each newly committed
// detail at the right child. The logical Mallat row is a small permutation.
// Public site numbers always come from Frontier, even on a ragged last FFT.
#pragma once
#include "enclosure_order.h"
#include <bit>
#include <cmath>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace enclosure {
// The declared PCM lanes are interleaved. The local FFT consumes contiguous
// complex vectors. Project directly between them with the SAME supplied
// modulation as finite_axes, including the last incomplete window.
template<unsigned Width>
inline int32_t sample(const uint8_t* p) {
    if constexpr (Width==1) return int(*p)-128;
    uint32_t x=0;
    for (unsigned j=0;j<Width;++j) x|=uint32_t(p[j])<<(8*j);
    return int32_t(x<<(32-8*Width))>>(32-8*Width);
}

// A binary32 sample has the same amplitude chart as normalized s32.
// The signed fixed-point projection supplies a spectral predictor. Its
// omitted precision is carried by the declared dependent XOR product.
inline int32_t fixed_amplitude(uint32_t bits) {
    if ((bits&0x7f800000u)==0x7f800000u) return 0;
    const double x=double(std::bit_cast<float>(bits))*0x1p31;
    return int32_t(std::clamp(std::nearbyint(x),-0x1p31,0x1p31-1));
}
inline uint32_t float_amplitude(I value) {
    auto n=std::clamp<I>(value,INT32_MIN,INT32_MAX);
    return std::bit_cast<uint32_t>(float(double(n)*0x1p-31));
}

template<unsigned Width,bool Inverse,bool Float=false>
inline void modulate_pcm(uint8_t* raw,U channels,U windows,
                         const double* phase,U n,double* band) {
    auto apply=[&](auto c) {
        for (U w=0;w<windows;++w) {
            for (U lane=0;lane<c;++lane) {
                auto x=raw+(w*n*c+lane)*Width;
                auto z=band+2*(w*c+lane)*n;
                for (U i=0;i<n;++i) {
                    auto p=x+i*c*Width;
                    if constexpr (!Inverse) {
                        const auto v=sample<Width>(p);
                        const double a=Float?fixed_amplitude(uint32_t(v)):v;
                        z[2*i]=a*phase[2*i];
                        z[2*i+1]=a*phase[2*i+1];
                    } else {
                        const auto y=std::nearbyint(z[2*i]*phase[2*i]-z[2*i+1]*phase[2*i+1]);
                        const I v=y>=-0x1p63 && y<0x1p63 ? I(y) : INT64_MIN;
                        U bits=Float?float_amplitude(v):U(v)+(Width==1 ? 128 : 0);
                        for (unsigned j=0;j<Width;++j) p[j]=uint8_t(bits>>(8*j));
                    }
                }
            }
        }
    };
    if (channels==2) apply(std::integral_constant<unsigned,2>{});
    else if (channels==1) apply(std::integral_constant<unsigned,1>{});
    else apply(channels);
}

inline void pcm_window(uint8_t* raw,U bytes,U channels,U bits,
                       std::span<const double> phase,std::span<double> band,bool inverse,bool binary32=false) {
    const U n=phase.size()/2;
    if (bits%8 || !bits || bits>32 || !channels || !n || phase.size()%2 ||
        bytes%(bits/8) || band.size()%2 || band.size()/2!=bytes/(bits/8) ||
        band.size()%phase.size() || (band.size()/phase.size())%channels)
        throw invalid_argument("incomplete PCM window");
    auto apply=[&]<unsigned width,bool floating=false>() {
        const auto count=band.size()/phase.size()/channels;
        if (inverse) modulate_pcm<width,true,floating>(raw,channels,count,phase.data(),n,band.data());
        else modulate_pcm<width,false,floating>(raw,channels,count,phase.data(),n,band.data());
    };
    if (binary32 && bits==32) return apply.template operator()<4,true>();
    switch (bits) {
        case 8: return apply.template operator()<1>();
        case 16: return apply.template operator()<2>();
        case 24: return apply.template operator()<3>();
        case 32: return apply.template operator()<4>();
    }
}

// Logical Mallat row -> left/right child storage. Spatial folds carry
// unpaired leaves. Window folds additionally weight the partial pair.
inline Index fold_order(U count) {
    Index at(count);
    for (U span=1;span<count;span*=2) {
        const U smooth=(count-1)/(2*span)+1;
        for (U i=span,j=smooth;i<count;i+=2*span) at[j++]=i;
    }
    return at;
}

struct WindowBand {
    U count,low,high,channels,pitch;
    double unit;
    Index physical,bins;

    WindowBand(U n,U lo,U hi,U width,U c,double half,Index permutation)
        : count(n),low(lo),high(hi),channels(c),unit(half),bins(std::move(permutation)) {
        if (!n || lo>=hi || !c || !width || width%c || width>UINT64_MAX/2/(hi-lo)/n)
            throw invalid_argument("invalid temporal strip");
        pitch=(hi-lo)*width*2;
        physical=fold_order(n);
        if (!bins.empty() && (lo || width!=c || bins.size()!=hi ||
                              *std::max_element(bins.begin(),bins.end())>=hi))
            throw invalid_argument("invalid local Fourier layout");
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
            const double s=geometry.scale;
            const auto& band=geometry.band;
            const U c=band.channels;
            auto add=[&](U pos,I v) {
                if (v) values.emplace_back(pos,v);
            };
            // An uncut FFT can stay in [window, lane, natural bin]
            // storage. The window fold commutes with this permutation.
            if (!band.bins.empty()) {
                auto z=geometry.data+band.physical[x[0]]*band.pitch;
                const U stride=2*band.high;
#if defined(__aarch64__)
                if (c==2) {
                    for (U k=0;k<width;k+=4) {
                        auto p=z+2*band.bins[x[1]+k/4];
                        const auto a=vcvtnq_s64_f64(vmulq_n_f64(vld1q_f64(p),s));
                        const auto b=vcvtnq_s64_f64(vmulq_n_f64(vld1q_f64(p+stride),s));
                        // Append four actual entries together when the
                        // signed narrowing is exact and every lane owes
                        // a value. A partial quartet takes the sparse path.
                        auto l=vmovn_s64(a),r=vmovn_s64(b);
                        auto fits=vandq_u64(vceqq_s64(a,vmovl_s32(l)),vceqq_s64(b,vmovl_s32(r)));
                        auto witnesses=vandq_u32(vreinterpretq_u32_u64(fits),
                                                vreinterpretq_u32_s32(vcombine_s32(l,r)));
                        if (vminvq_u32(witnesses) && site+k<=UINT32_MAX-3 && values.compact()) {
                            auto& rows=values.narrow();
                            size_t at=rows.size();
                            rows.resize(at+4);
                            const uint32x4_t delta={0,1,2,3};
                            const auto lanes=vzip_s32(l,r);
                            uint32x4x2_t pairs{vaddq_u32(vdupq_n_u32(uint32_t(site+k)),delta),
                                vreinterpretq_u32_s32(vcombine_s32(lanes.val[0],lanes.val[1]))};
                            vst2q_u32(reinterpret_cast<uint32_t*>(rows.data()+at),pairs);
                            continue;
                        }
                        add(site+k,a[0]); add(site+k+1,b[0]);
                        add(site+k+2,a[1]); add(site+k+3,b[1]);
                    }
                    return;
                }
#endif
                for (U k=0,i=x[1];k<width;k+=2*c,++i)
                    for (U q=0;q<2;++q)
                        for (U j=0;j<c;++j)
                            add(site+k+q*c+j,I(std::nearbyint(s*z[j*stride+2*band.bins[i]+q])));
                return;
            }
            auto p=geometry.locate(x);
#if defined(__aarch64__)
            if (geometry.components==2 && c==3) {
                for (U k=0;k<width;k+=6,p+=6) {
                    const auto z=vld2q_f64(p);
                    const auto a=vcvtnq_s64_f64(vmulq_n_f64(z.val[0],s));
                    const auto b=vcvtnq_s64_f64(vmulq_n_f64(z.val[1],s));
                    const auto d=vcvtnq_s64_f64(vmulq_n_f64(vld1q_f64(p+4),s));
                    if (!vmaxvq_u32(vreinterpretq_u32_s64(vorrq_s64(vorrq_s64(a,b),d)))) continue;
                    add(site+k,a[0]); add(site+k+1,a[1]); add(site+k+2,d[0]);
                    add(site+k+3,b[0]); add(site+k+4,b[1]); add(site+k+5,d[1]);
                }
                return;
            }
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
            const auto& band=geometry.band;
            const U c=band.channels;
            const U components=geometry.components;
            const double unit=1./geometry.scale;
            if (!band.bins.empty()) {
                auto z=geometry.data+band.physical[x[0]]*band.pitch;
                source.visit([&](const auto& rows) {
                    auto place=[&](auto lanes) {
                        do {
                            auto e=rows[cursor++];
                            U k=e.site-first;
                            U bin=band.bins[x[1]+k/(2*lanes)];
                            z[2*(bin+band.high*(k%lanes))+(k/lanes)%2]=e.value*unit;
                        } while (cursor<rows.size() && rows[cursor].site-first<width);
                    };
                    if (c==2) place(std::integral_constant<unsigned,2>{});
                    else if (c==1) place(std::integral_constant<unsigned,1>{});
                    else place(c);
                });
                return;
            }
            auto p=geometry.locate(x);
            source.visit([&](const auto& rows) {
                do {
                    auto e=rows[cursor++];
                    U k=e.site-first;
                    U offset;
                    if (components==2 && c==2) offset=(k&~U(3))|((k&1)<<1)|((k&2)>>1);
                    else if (components==1) offset=2*k+geometry.part;
                    else if (c==3) {
                        constexpr unsigned at[]={0,2,4,1,3,5};
                        offset=k-(k%6)+at[k%6];
                    }
                    else if (c==1) offset=k;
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
        if (!bins.empty() && (components!=2 || shape.size()!=2))
            throw invalid_argument("incomplete local Fourier product");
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
