// Native acquisition for the declared byte publications. Match finite_axes
// phase precision, the orthonormal ATen transform and the existing sparse
// Frontier transfers. No padded temporal bins and no model-side transform.
#include "enclosure_declaration.h"
#include "enclosure_short.h"
#include "enclosure_spatial.h"
#include <ATen/Parallel.h>
#include <ATen/ops/fft_fft.h>
#include <ATen/ops/fft_ifft.h>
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
    Strip phase,inverse,carrier;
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
        inverse=phase;
        for (size_t j=1;j<inverse.size();j+=2) inverse[j]=-inverse[j];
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

void transfer_band(const Parsed& doc,const Band& b,const WindowBand& band,Strip& data,U scale,
                   U y,U h,U width,std::vector<Collector>* collectors) {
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
            if (!collectors && doc.body[j]->entries.empty()) continue;
            band.transfer(f,first,size,data,collectors?&(*collectors)[j]:nullptr,
                          collectors?nullptr:doc.body[j].get(),p.components[0]=="imag",scale);
        }
    }
}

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
        transfer_band(doc,b,band,data,scale,y,h,width,&collectors);
    }
};

void audio(Capture& out,const Lattice& time,View samples,U bits,bool binary32=false) {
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
        pcm_window((uint8_t*)input.data(),input.size(),c,bits,plan.phase,x,false,binary32);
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

// Scattering uses the very same Strip, Frontier and Band layouts as
// acquisition. Zeros are initialized only in the numerical inverse's
// workspace. An omitted site is never a token or a coefficient row.
void read_appearance(const Parsed& doc,double* dest,U stride,U y,U h,U w,U c,double multiplier) {
    struct Pivot : Frontier::Occupied {
        const Frontier::Strip& strip;
        double* dest;
        U stride;
        double multiplier;
        void leaf(const Index& x,U first,U width) {
            const U offset=strip.offset(x);
            source.visit([&](const auto& rows) {
                do {
                    auto e=rows[cursor++];
                    dest[(offset+e.site-first)*stride]=e.value*multiplier;
                } while (cursor<rows.size() && rows[cursor].site-first<width);
            });
        }
    };
    Frontier::Strip strip({y,0},{h,w},c,h*w*c);
    for (auto j:doc.chart.slots[0]) {
        const auto& f=doc.chart.sections[j].frontier;
        if (f.end[0]<=y || f.origin[0]>=y+h) continue;
        Pivot pivot{{doc.body[j]->entries},strip,dest,stride,multiplier/image_scale};
        f.run(pivot);
    }
}

void read_bands(const Parsed& doc,const Lattice& time,U scale,U y=0,U h=0,U w=0) {
    const U c=time.channels,width=h?h*w*c:c;
    const bool planar=!h && time.bands.size()==1;
    for (U j=0;j<time.bands.size();++j) {
        const auto& b=time.bands[j];
        auto& data=scratch.data[j];
        data.assign(2*b.count*width*(b.hi-b.lo),0.);
        WindowBand band(b.count,b.lo,b.hi,width,c,half_root,planar?kernel(b.hi,false).bins:Index{});
        transfer_band(doc,b,band,data,scale,y,h,w,nullptr);
        if (h && !b.lo)
            read_appearance(doc,data.data(),2,y,h,w,c,std::sqrt(double(time.total)));
        band.rotate(data,true);
    }
}

// Undo the signed bin permutation. A ragged tail has only the
// frequencies of its actual window. No temporal padding is decoded.
void spectrum(const Lattice& time,const Transform& g,U start,U count,U n,U width,bool pcm) {
    auto& x=scratch.temp;
    x.resize(2*count*n*width);
    for (size_t j=0;j<time.bands.size();++j) {
        const auto& b=time.bands[j];
        if (b.hi>n) continue;
        auto* p=scratch.data[j].data()+2*start*(b.hi-b.lo)*width;
        for (U r=0;r<count;++r) for (U k=b.lo;k<b.hi;++k) {
            U m=g.bins[k];
            for (U lane=0;lane<width;++lane) {
                U off=pcm?(r*width+lane)*n+m:(r*n+m)*width+lane;
                x[2*off]=*p++;
                x[2*off+1]=*p++;
            }
        }
    }
}
Bytes read_audio(const Parsed& doc,const Lattice& time,U bits,U frames,bool binary32=false) {
    const U c=time.channels,width=bits/8;
    Bytes out(frames*c*width,0);
    read_bands(doc,time,time.unit);
    time.groups([&](U start,U count,U n) {
        const auto& g=kernel(n,false);
        bool planar=time.bands.size()==1;
        if (!planar) spectrum(time,g,start,count,n,c,true);
        auto& x=planar?scratch.data[0]:scratch.temp;
        auto src=at::from_blob(x.data(),{int64_t(count),int64_t(c),int64_t(n)},at::kComplexDouble);
        auto z=at::fft_ifft(src,std::nullopt,-1,"ortho").contiguous();
        auto* data=reinterpret_cast<uint8_t*>(out.data())+start*time.span*c*width;
        pcm_window(data,count*n*c*width,c,bits,g.inverse,
                   {static_cast<double*>(z.data_ptr()),x.size()},true,binary32);
    });
    return out;
}
void read_moving_strip(const Parsed& doc,const Lattice& time,U frames,U y,U h,U w) {
    U width=h*w*time.channels;
    read_bands(doc,time,image_scale*time.unit,y,h,w);
    scratch.base.resize(frames*width);
    time.groups([&](U start,U count,U n) {
        const auto& g=kernel(n,true);
        auto* dest=scratch.base.data()+start*time.span*width;
        if (time.span<=4) {
            ShortWindow tx(g.inverse,g.carrier,width*n*count,count,start);
            for (size_t j=0;j<time.bands.size();++j) {
                const auto& b=time.bands[j];
                if (b.hi<=n) tx.bind(scratch.data[j],Index(g.bins.begin()+b.lo,g.bins.begin()+b.hi));
            }
            tx.apply(dest,true);
            return;
        }
        spectrum(time,g,start,count,n,width,false);
        auto& x=scratch.temp;
        for (U r=0;r<count;++r) for (U k=0;k<width;++k) {
            auto i=r*n*width+k;
            dest[i]=x[2*i];
            x[2*i]=0.;
        }
        auto src=at::from_blob(x.data(),{int64_t(count),int64_t(n),int64_t(width)},at::kComplexDouble);
        auto z=at::fft_ifft(src,std::nullopt,1,"ortho").contiguous();
        auto* v=static_cast<const double*>(z.const_data_ptr());
        for (U r=0;r<count;++r) for (U j=n;j-->0;) {
            for (U k=0;k<width;++k) {
                auto i=(r*n+j)*width+k;
                dest[i]=v[2*i]*g.inverse[2*j]-v[2*i+1]*g.inverse[2*j+1]+dest[r*n*width+k];
            }
        }
    });
}

struct VideoPlan {
    Lattice time;
    std::optional<Lattice> music;
    std::vector<Product> roots;
    VideoPlan(U frames,U w,U h,U c,U audio_frames,U channels=2,U bits=16,U image_bits=8):time(frames,c) {
        Axes space{Axis::folded("y",h),Axis::folded("x",w)};
        U radius=(U(1)<<(image_bits-1))*image_scale*(1+isqrt(w*h));
        roots.push_back({"I",space,c,{"real"},radius,radius});
        if (frames>1) time.declare(roots,space,
            256*image_scale*time.unit*(1+isqrt(time.span*time.total*w*h)));
        if (audio_frames) {
            music.emplace(audio_frames,channels);
            music->declare(roots,{},(U(1)<<(bits-1))*music->unit*music->unit);
        }
    }
};
Bytes read_images(const Parsed& doc,U frames,U h,U w,U c,const Lattice& time,bool wide) {
    U pitch=h*w*c;
    bool moving=false;
    for (const auto& band:time.bands) for (auto root:band.roots)
        for (auto j:doc.chart.slots[root]) moving|=!doc.body[j]->entries.empty();
    auto& spatial=scratch.spatial;
    if (!moving) {
        spatial.assign(pitch,0.);
        read_appearance(doc,spatial.data(),1,0,h,w,c,1.);
    } else {
        spatial.resize(pitch*frames);
        U step=std::max<U>(1,(4<<20)/sizeof(double)/(c*w*frames));
        for (U y=0;y<h;y+=step) {
            U strip=std::min(step,h-y),width=strip*w*c;
            read_moving_strip(doc,time,frames,y,strip,w);
            for (U t=0;t<frames;++t)
                std::memcpy(spatial.data()+t*pitch+y*w*c,scratch.base.data()+t*width,width*sizeof(double));
        }
    }
    Bytes result(pitch*frames*(wide?2:1),0);
    Spatial transform(h,w,c,spatial.size(),half_root);
    if (wide) transform.apply<true,true>(reinterpret_cast<uint8_t*>(result.data()),spatial);
    else transform.apply<true>(reinterpret_cast<uint8_t*>(result.data()),spatial);
    if (!moving) for (U t=1;t<frames;++t)
        std::memcpy(result.data()+t*pitch,result.data(),pitch);
    return result;
}
void require_pcm(U channels,U bits,U hz) {
    if (!channels || !bits || bits>32 || bits%8 || !hz) throw invalid_argument("invalid PCM layout");
}
void declare_audio(Lattice& time,U frames,U bits,bool binary32,std::vector<Product>& roots) {
    time.declare(roots,{},(U(1)<<(bits-1))*time.unit*time.unit);
    if (!binary32) return;
    if (bits!=32) throw invalid_argument("binary32 requires four-byte samples");
    Index needs(roots.size());
    std::iota(needs.begin(),needs.end(),0);
    roots.push_back({"precision",{Axis::fixed("sample",frames)},time.channels,{"xor"},
                     INT32_MAX,U(1)<<31,1,0,std::move(needs)});
}
Parsed capture_pcm(View kind,View samples,U c,U bits,U hz,Headers fields) {
    require_pcm(c,bits,hz);
    U stride=c*(bits/8),frames=samples.size()/stride;
    if (frames*stride!=samples.size() || frames>UINT32_MAX) throw invalid_argument("partial or oversized PCM");
    Headers layout{le(frames,4),le(c,4),le(bits,4),le(hz,4)};
    if (!frames) return Parsed(kind,std::move(layout),{},std::move(fields));
    Lattice time(frames,c);
    std::vector<Product> roots;
    const bool binary32=kind=="f32le";
    declare_audio(time,frames,bits,binary32,roots);
    Parsed doc(kind,std::move(layout),std::move(roots),std::move(fields));
    Capture out(doc);
    audio(out,time,samples,bits,binary32);
    if (binary32) {
        // Visit source words once in sample order. No dense residual vector.
        auto& extra=out.collectors.back().entries;
        for (U i=0;i<frames*c;++i) {
            auto x=uint32_t(word(samples,4*i,4));
            auto delta=x^float_amplitude(fixed_amplitude(x));
            if (delta) extra.emplace_back(i,int32_t(delta));
        }
    }
    out.finish();
    return doc;
}
} // namespace

Parsed pcm_publication(View src,U channels,U bits,U hz,bool binary32) {
    if (binary32 && bits!=32) throw invalid_argument("binary32 requires four-byte samples");
    return capture_pcm(binary32?"f32le":"pcm",src,channels,bits,hz,{});
}

Bytes spectral_source(const Parsed& doc) {
    auto num=[&](U j){return word(doc.layout(j),0,4);};
    auto field=[&](U j){return word(doc.metadata(j),0,4);};
    const bool binary32=doc.kind()=="f32le";
    if (binary32 || doc.kind()=="pcm" || doc.kind()=="wav") {
        U frames=num(0),c=num(1),bits=num(2),rate=num(3);
        require_pcm(c,bits,rate);
        Bytes samples;
        std::vector<Product> roots;
        if (frames) {
            Lattice time(frames,c);
            declare_audio(time,frames,bits,binary32,roots);
            if (doc.chart.roots!=roots) throw invalid_argument("inconsistent PCM basis");
            samples=read_audio(doc,time,bits,frames,binary32);
            if (binary32) for (auto [site,value]:doc.body.back()->entries) {
                const U at=site*4;
                const uint32_t mask=uint32_t(value);
                for (unsigned j=0;j<4;++j) samples[at+j]^=char(mask>>(8*j));
            }
        } else if (!doc.chart.roots.empty()) throw invalid_argument("unexpected audio");
        if (binary32 || doc.kind()=="pcm") return samples;
        auto& fmt=doc.metadata(2);
        return "RIFF"+doc.metadata(0)+"WAVE"+doc.metadata(1)+"fmt "+le(fmt.size(),4)+fmt+
               doc.metadata(3)+"data"+doc.metadata(4)+samples+doc.metadata(5);
    }
    bool video=doc.kind()=="video";
    U frames=video?num(0):1,h=num(video),w=num(video+1),c=num(video+2);
    U sound=video?num(6):0,channels=sound?field(0):2,bits=sound?field(1):16;
    if (sound) require_pcm(channels,bits,field(2));
    if (!frames || !h || !w || !c || w>SIZE_MAX/c/h/frames) throw invalid_argument("invalid shapes");
    const bool wide=!video && doc.layout_size==4;
    if (wide && (doc.layout(3)!="u16be" || c!=3 || h*w*c>SIZE_MAX/2))
        throw invalid_argument("invalid high precision layout");
    if (doc.layout_size!=(video?7:wide?4:3)) throw invalid_argument("unexpected image layout");
    VideoPlan plan(frames,w,h,c,sound,channels,bits,wide?16:8);
    if (doc.chart.roots!=plan.roots) throw invalid_argument("inconsistent video basis");
    auto result=read_images(doc,frames,h,w,c,plan.time,wide);
    if (sound) result+=read_audio(doc,*plan.music,bits,sound);
    return result;
}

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
            return capture_pcm("wav",samples,c,bits,hz,std::move(fields));
        }
        i+=8+n+(n&1);
    }
    throw invalid_argument("missing WAVE data");
}

Parsed video_publication(View src,U w,U h,U frames,U hz,U fps,bool motion_only,U image_bits,U denominator) {
    constexpr U c=3;
    const bool wide=image_bits==16;
    if ((wide && frames!=1) || (!wide && image_bits!=8)) throw invalid_argument("image bit depth");
    U scalar=wide?2:1;
    if (!h || !w || !frames || w>src.size()/h/c/frames/scalar) throw invalid_argument("partial RGB release");
    auto sound=src.substr(w*h*c*frames*scalar);
    if (sound.size()%4 || (frames==1 && !sound.empty())) throw invalid_argument("partial stereo S16");
    const bool still=frames==1;
    const U audio_frames=sound.size()/4;
    Headers layout{le(h,4),le(w,4),le(c,4)};
    Headers fields;
    if (!still) {
        layout.insert(layout.begin(),le(frames,4));
        if (!fps || !denominator || fps>UINT32_MAX || denominator>UINT32_MAX) throw invalid_argument("video clock");
        U common=std::gcd(fps,denominator);
        layout.insert(layout.end(),{le(fps/common,4),le(denominator/common,4),le(audio_frames,4)});
    }
    if (wide) layout.emplace_back("u16be");
    VideoPlan plan(frames,w,h,c,audio_frames,2,16,image_bits);
    auto& time=plan.time;
    auto& music=plan.music;
    U scale=image_scale*time.unit;
    if (audio_frames) fields={le(2,4),le(16,4),le(hz,4)};
    Parsed doc(still?"image":"video",std::move(layout),std::move(plan.roots),std::move(fields));
    Capture out(doc);
    auto& spatial=scratch.spatial;
    U pitch=w*h*c;
    bool constant=still || !std::memcmp(src.data(),src.data()+pitch,(frames-1)*pitch);
    if (!constant || !motion_only) {
        spatial.resize((constant?1:frames)*pitch);
        Spatial transform(h,w,c,spatial.size(),half_root);
        if (wide) transform.apply<false,true>((uint8_t*)src.data(),spatial);
        else transform.apply<false>((uint8_t*)src.data(),spatial);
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
