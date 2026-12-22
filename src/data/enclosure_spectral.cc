// Native acquisition for the declared byte publications. Match finite_axes
// phase precision, the orthonormal ATen transform and the existing sparse
// Frontier transfers. No padded temporal bins and no model-side transform.
#include "enclosure_declaration.h"
#include "enclosure_short.h"
#include "enclosure_spatial.h"
#include <ATen/Parallel.h>
#include <ATen/ops/fft_fft.h>
#include <ATen/ops/from_blob.h>
#include <ATen/ops/polar.h>
#include <numbers>
#include <map>

namespace enclosure {
void configure_spectral_workers() {
    // Independent recordings occupy persistent lanes.
    at::set_num_threads(1);
}
namespace {
constexpr double half_root=0x1.6a09e667f3bcdp-1;
constexpr U image_scale=16;
using Strip=std::vector<double>;
struct Scratch {
    Strip spatial,temp,base;
    std::array<Strip,2> data;
};
thread_local Scratch scratch;

U isqrt(U n) {
    U r=U(std::sqrt(double(n)));
    while (r*r>n) --r;
    while (r<UINT32_MAX && (r+1)*(r+1)<=n) ++r;
    return r;
}
struct Transform {
    Strip phase,carrier;
    Index bins;
    Transform(U n,bool moving) {
        Strip angle(n),norm(n,1);
        for (U j=0;j<n;++j) {
            double x=(j+0.5)/n-0.5;
            angle[j]=(-2*std::numbers::pi)*((moving?1.:0.5)*(x*x));
            bins.push_back(j&1 ? n-(j+1)/2 : j/2);
        }
        auto view=[n](Strip& s){return at::from_blob(s.data(),{int64_t(n)},at::kDouble);};
        auto z=at::polar(view(norm),view(angle));
        phase.resize(2*n);
        std::memcpy(phase.data(),z.const_data_ptr(),2*n*sizeof(double));
        if (moving) {
            auto g=at::fft_fft(z,std::nullopt,0,"ortho").contiguous();
            carrier.resize(2*n);
            std::memcpy(carrier.data(),g.const_data_ptr(),2*n*sizeof(double));
        }
    }
};
const Transform& kernel(U n,bool moving) {
    thread_local std::map<std::pair<U,bool>,Transform> table;
    return table.try_emplace({n,moving},n,moving).first->second;
}

struct Band {
    U count,lo,hi;
    Index roots;
};
struct Lattice {
    U span,total,unit,channels;
    std::vector<Band> bands;
    explicit Lattice(U length,U c)
      :span(std::min<U>({length,256,U(1)<<((std::bit_width(length-1)+1)/2)})),
       total(1+(length-1)/span),unit(U(1)<<std::bit_width(isqrt(2*span*total))),channels(c) {
        U tail=length%span;
        if (tail) bands.push_back({total,0,tail});
        bands.push_back({length/span,tail,span});
    }
    template<class F> void groups(F consume) const {
        consume(0,bands.back().count,span);
        if (bands.size()==2) consume(bands.back().count,1,bands.front().hi);
    }
    void declare(std::vector<Product>& dst,const Axes& space,U radius) {
        const bool motion=!space.empty();
        for (auto& b:bands) {
            auto add=[&](U first,U lo,U stop,Headers components) {
                auto time=Axis::folded("time",b.count);
                time.first=first;
                auto bin=Axis::centered(span);
                bin.first=lo;
                bin.stop=stop;
                Axes axes{std::move(time),std::move(bin)};
                axes.insert(axes.end(),space.begin(),space.end());
                b.roots.push_back(dst.size());
                dst.push_back({motion?"M":"A",std::move(axes),channels,
                               std::move(components),radius,radius,1});
            };
            U lo=b.lo;
            if (motion && !lo) {
                if (b.count>1) add(1,0,1,{"real"});
                add(0,0,1,{"imag"});
                ++lo;
            }
            if (lo<b.hi) add(0,lo,b.hi,{"real","imag"});
        }
    }
};

struct Capture {
    Parsed& doc;
    std::vector<Collector> collectors;
    explicit Capture(Parsed& d):doc(d),collectors(d.chart.sections.size()) {}
    void finish() {
        for (U j=0;j<collectors.size();++j) doc.body[j]=collectors[j].finish();
    }
    void appearance(const double* ptr,U stride,U y,U h,U w,U c,double divisor) {
        // Read directly from the pivot. Only retained integer entries
        // enter the relation, even when the input strip is dense.
        struct Pivot {
            const Frontier::Strip& strip;
            const double* data;
            U stride;
            double divisor;
            List& out;
            void leaf(const Index& x,U first,U width) {
                U off=strip.offset(x);
                for (U i=0;i<width;++i) {
                    auto v=I(std::nearbyint((data[(off+i)*stride]/divisor)*image_scale));
                    if (v) out.push_back({first+i,v});
                }
            }
        };
        Frontier::Strip strip({y,0},{h,w},c,h*w*c);
        for (auto j:doc.chart.slots[0]) {
            const auto& f=doc.chart.sections[j].frontier;
            if (f.end[0]<=y || f.origin[0]>=y+h) continue;
            Pivot pivot{strip,ptr,stride,divisor,collectors[j].entries};
            f.run(pivot);
        }
    }
    void collect(const Band& b,const WindowBand& band,Strip& data,U scale,
                 U y=0,U h=0,U width=0) {
        band.rotate(data,false);
        for (U root:b.roots) {
            const auto& p=doc.chart.roots[root];
            Index first,size;
            for (U i=0;i<2;++i) {
                first.push_back(p.axes[i].first);
                size.push_back(p.axes[i].last()-first.back());
            }
            if (h) {
                first.insert(first.end(),{y,0});
                size.insert(size.end(),{h,width});
            }
            for (U j:doc.chart.slots[root]) {
                const auto& f=doc.chart.sections[j].frontier;
                if (h && (f.end[2]<=y || f.origin[2]>=y+h)) continue;
                band.transfer(f,first,size,data,&collectors[j],nullptr,p.components[0]=="imag",scale);
            }
        }
    }
};

void audio(Capture& out,const Lattice& time,View samples,U bits) {
    const U c=time.channels;
    const bool planar=time.bands.size()==1;
    for (size_t j=0;j<time.bands.size();++j) {
        auto& b=time.bands[j];
        scratch.data[j].resize(2*b.count*c*(b.hi-b.lo));
    }
    time.groups([&](U start,U count,U n) {
        auto& plan=kernel(n,false);
        U width=bits/8;
        U size=count*c*n;
        auto input=samples.substr(start*time.span*c*width,size*width);
        auto& x=scratch.temp;
        x.resize(2*size);
        pcm_window((uint8_t*)input.data(),input.size(),c,bits,plan.phase,x,false);
        auto src=at::from_blob(x.data(),{int64_t(count),int64_t(c),int64_t(n)},at::kComplexDouble);
        auto z=at::fft_fft(src,std::nullopt,-1,"ortho").contiguous();
        const auto* p=static_cast<const double*>(z.const_data_ptr());
        if (planar) {
            std::memcpy(scratch.data[0].data(),p,x.size()*sizeof(double));
            return;
        }
        for (U j=0;j<time.bands.size();++j) {
            auto& b=time.bands[j];
            if (b.hi>n) continue;
            double* dest=scratch.data[j].data()+2*(b.hi-b.lo)*start*c;
            for (U r=0;r<count;++r)
                for (U k=b.lo;k<b.hi;++k)
                    for (U lane=0;lane<c;++lane) {
                        U i=2*((r*c+lane)*n+plan.bins[k]);
                        *dest++=p[i];*dest++=p[i+1];
                    }
        }
    });
    for (U j=0;j<time.bands.size();++j) {
        auto& b=time.bands[j];
        WindowBand band(b.count,b.lo,b.hi,c,c,half_root,planar?kernel(b.hi,false).bins:Index{});
        out.collect(b,band,scratch.data[j],time.unit);
    }
}

void moving_strip(Capture& out,const Lattice& time,U y,U h,U w,U scale,bool motion_only) {
    const U c=time.channels,width=h*w*c;
    for (size_t j=0;j<time.bands.size();++j) {
        const auto& b=time.bands[j];
        scratch.data[j].resize(2*b.count*(b.hi-b.lo)*width);
    }
    time.groups([&](U start,U count,U n) {
        const auto& g=kernel(n,true);
        double* samples=scratch.base.data()+start*time.span*width;
        if (time.span<=4) {
            ShortWindow tx(g.phase,g.carrier,width*n*count,count,start);
            for (size_t j=0;j<time.bands.size();++j) {
                const auto& b=time.bands[j];
                if (b.hi<=n) tx.bind(scratch.data[j],Index(g.bins.begin()+b.lo,g.bins.begin()+b.hi));
            }
            tx.apply(samples,false);
            return;
        }
        // The same local modulation for a longer observed release.
        auto& x=scratch.temp;
        x.resize(2*width*count*n);
        for (U u=0;u<count*n;++u) for (U lane=0;lane<width;++lane) {
            auto i=u*width+lane;
            x[2*i]=samples[i]*g.phase[2*(u%n)];
            x[2*i+1]=samples[i]*g.phase[2*(u%n)+1];
        }
        auto src=at::from_blob(x.data(),{int64_t(count),int64_t(n),int64_t(width)},at::kComplexDouble);
        auto z=at::fft_fft(src,std::nullopt,1,"ortho").contiguous();
        const auto* p=static_cast<const double*>(z.const_data_ptr());
        for (U j=0;j<time.bands.size();++j) {
            auto& b=time.bands[j];
            if (b.hi>n) continue;
            double* dest=scratch.data[j].data()+2*(b.hi-b.lo)*start*width;
            for (U r=0;r<count;++r) for (U k=b.lo;k<b.hi;++k) {
                U m=g.bins[k];
                for (U lane=0;lane<width;++lane) {
                    auto i=2*((r*n+m)*width+lane);
                    auto pivot=p[2*(r*n*width+lane)]/g.carrier[0];
                    *dest++=k ? p[i]-g.carrier[2*m]*pivot : pivot;
                    *dest++=p[i+1]-g.carrier[2*m+1]*pivot;
                }
            }
        }
    });
    for (size_t j=0;j<time.bands.size();++j) {
        auto& b=time.bands[j];
        WindowBand band(b.count,b.lo,b.hi,width,c,half_root,{});
        auto& data=scratch.data[j];
        out.collect(b,band,data,scale,y,h,w);
        if (!motion_only && !b.lo)
            out.appearance(data.data(),2,y,h,w,c,std::sqrt(double(time.total)));
    }
}
} // namespace

Parsed wave_publication(View src) {
    if (src.substr(0,4)!="RIFF" || src.substr(8,4)!="WAVE") throw invalid_argument("expected WAVE");
    size_t fmt=0,end=0;
    for (size_t i=12;i+8<=src.size();) {
        auto tag=src.substr(i,4);
        U n=word(src,i+4,4);
        if (tag=="fmt ") {fmt=i;end=i+8+n;}
        if (tag=="data" && fmt) {
            auto v=src.substr(fmt+8,end-fmt-8);
            auto code=word(v,0,2),c=word(v,2,2),hz=word(v,4,4),stride=word(v,12,2),bits=word(v,14,2);
            auto samples=src.substr(i+8,n);
            constexpr View pcm("\x01\0\0\0\0\0\x10\0\x80\0\0\xaa\0\x38\x9b\x71",16);
            if ((code!=1 && !(code==65534 && v.substr(24,16)==pcm)) ||
                !stride || !c || !bits || bits>32 || bits%8 || stride!=c*(bits/8) ||
                samples.size()%stride || (samples.size()!=n && n!=UINT32_MAX))
                throw invalid_argument("invalid integer PCM declaration");
            Headers fields{Bytes(src.substr(4,4)),Bytes(src.substr(12,fmt-12)),Bytes(v),
                Bytes(src.substr(end,i-end)),Bytes(src.substr(i+4,4)),Bytes(src.substr(i+8+samples.size()))};
            U frames=samples.size()/stride;
            Headers layout{le(frames,4),le(c,4),le(bits,4),le(hz,4)};
            if (!frames) return Parsed("wav",std::move(layout),{},std::move(fields));
            Lattice time(frames,c);
            std::vector<Product> roots;
            time.declare(roots,{},(U(1)<<(bits-1))*time.unit*time.unit);
            Parsed doc("wav",std::move(layout),std::move(roots),std::move(fields));
            Capture out(doc);
            audio(out,time,samples,bits);
            out.finish();
            return doc;
        }
        i+=8+n+(n&1);
    }
    throw invalid_argument("missing WAVE data");
}

Parsed video_publication(View src,U w,U h,U frames,U hz,U fps,bool motion_only) {
    constexpr U c=3;
    if (!h || !w || !frames || w>src.size()/h/c/frames) throw invalid_argument("partial RGB24 release");
    auto sound=src.substr(w*h*c*frames);
    if (sound.size()%4 || (frames==1 && !sound.empty())) throw invalid_argument("partial stereo S16");
    const bool still=frames==1;
    const U audio_frames=sound.size()/4;
    Headers layout{le(h,4),le(w,4),le(c,4)};
    Headers fields;
    if (!still) {
        layout.insert(layout.begin(),le(frames,4));
        layout.insert(layout.end(),{le(fps,4),le(1,4),le(audio_frames,4)});
    }
    Axes space{Axis::folded("y",h),Axis::folded("x",w)};
    U radius=128*image_scale*(1+isqrt(w*h));
    std::vector<Product> roots{{"I",space,c,{"real"},radius,radius}};
    Lattice time(frames,c);
    U scale=image_scale*time.unit;
    if (!still) time.declare(roots,space,256*scale*(1+isqrt(time.span*time.total*w*h)));
    std::optional<Lattice> music;
    if (audio_frames) {
        fields={le(2,4),le(16,4),le(hz,4)};
        music.emplace(audio_frames,2);
        music->declare(roots,{},32768*music->unit*music->unit);
    }
    Parsed doc(still?"image":"video",std::move(layout),std::move(roots),std::move(fields));
    Capture out(doc);
    auto& spatial=scratch.spatial;
    U pitch=w*h*c;
    bool constant=still || !std::memcmp(src.data(),src.data()+pitch,(frames-1)*pitch);
    if (!constant || !motion_only) {
        spatial.resize((constant?1:frames)*pitch);
        Spatial transform(h,w,c,spatial.size(),half_root);
        transform.apply<false>((uint8_t*)src.data(),spatial);
        U step=std::max<U>(1,(4<<20)/sizeof(double)/(c*w*frames));
        for (U y=0;y<h;y+=step) {
            U strip=std::min(step,h-y);
            if (constant) out.appearance(spatial.data()+y*w*c,1,y,strip,w,c,1);
            else {
                U width=strip*w*c;
                scratch.base.resize(frames*width);
                for (U t=0;t<frames;++t)
                    std::memcpy(scratch.base.data()+t*width,spatial.data()+t*pitch+y*w*c,width*sizeof(double));
                moving_strip(out,time,y,strip,w,scale,motion_only);
            }
        }
    }
    if (music && !motion_only) audio(out,*music,sound,16);
    out.finish();
    return doc;
}
} // namespace enclosure
