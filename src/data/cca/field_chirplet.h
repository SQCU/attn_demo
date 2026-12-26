// Native finite-product field analysis. The spatial butterflies, fold order
// and rank/unrank of a joint frontier are from 3aa42966 (enclosure_spatial,
// enclosure_windows, enclosure_order). Only the retired transport was removed.
#pragma once
#include "../ccctok.h"
#include <cmath>
#include <complex>
#include <numbers>
#include <stdexcept>
#include <string>

namespace cca::field {
using U=U64;
using Index=std::vector<U>;
using std::invalid_argument;
inline constexpr double unit=std::numbers::sqrt2/2.;

inline Index fold_order(U count) {
    Index at(count);
    for (U span=1;span<count;span*=2) {
        const U smooth=(count-1)/(2*span)+1;
        for (U i=span,j=smooth;i<count;i+=2*span) at[j++]=i;
    }
    return at;
}

struct Frontier {
  Index origin, end, prev, outer, inner;
  U lanes, size;

  Frontier(Index first, Index last, Index previous, U width)
      : origin(std::move(first)), end(std::move(last)), prev(std::move(previous)),
        outer(end.size()), inner(end.size()), lanes(width) {
    if (!width || origin.empty() || origin.size()!=end.size() || prev.size()!=end.size())
      throw invalid_argument("empty or inconsistent product");
    U n=width, k=width;
    for (size_t a=end.size();a-->0;) {
      if (origin[a]>=end[a] || prev[a]<origin[a] || prev[a]>end[a] ||
          end[a]-origin[a]>UINT64_MAX/n)
        throw invalid_argument("invalid finite axis or product exceeds the site alphabet");
      outer[a]=n;
      inner[a]=k;
      n*=end[a]-origin[a];
      k*=prev[a]-origin[a];
    }
    size=n-k;
  }

  bool contains(const Index& x) const {
    if (x.size()!=end.size()) return false;
    bool fresh=false;
    for (size_t a=0;a<x.size();++a) {
      if (x[a]<origin[a] || x[a]>=end[a]) return false;
      fresh |= x[a]>=prev[a];
    }
    return fresh;
  }

  U rank(const Index& x,U lane) const {
    if (!contains(x) || lane>=lanes) throw invalid_argument("address outside frontier");
    U j=lane;
    bool overlap=true;
    for (size_t a=0;a<x.size();++a) {
      j+=(x[a]-origin[a])*outer[a];
      if (overlap) j-=(std::min(x[a],prev[a])-origin[a])*inner[a];
      overlap &= x[a]<prev[a];
    }
    return j;
  }

  template<class Visit> U coordinates(U ordinal,Visit visit) const {
    if (ordinal>=size) throw invalid_argument("site outside frontier");
    bool overlap=true;
    for (size_t a=0;a<end.size();++a) {
      const U stride=outer[a]-inner[a];
      const U n=overlap ? (prev[a]-origin[a])*stride : 0;
      if (ordinal<n) {
        visit(a,origin[a]+ordinal/stride);
        ordinal%=stride;
      } else {
        ordinal-=n;
        visit(a,(overlap ? prev[a] : origin[a])+ordinal/outer[a]);
        ordinal%=outer[a];
        overlap=false;
      }
    }
    return ordinal;
  }

  std::pair<Index,U> address(U ordinal) const {
    Index x(end.size());
    U lane=coordinates(ordinal,[&](size_t i,U a){x[i]=a;});
    return {std::move(x),lane};
  }
};

// The same real, unpadded transform is used for keyframes and the fields
// whose coefficient trajectories supply the temporal analysis.
inline void pair(double* __restrict a,double* __restrict b,U n,double unit) {
    for (U j=0;j<n;++j) {
        double u=a[j],v=b[j];
        a[j]=(u+v)*unit;
        b[j]=(u-v)*unit;
    }
}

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
                    pair(x+row[i],x+row[i+step],pitch,unit);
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
            if (lanes==4) across(std::integral_constant<unsigned,4>{});
            else if (lanes==3) across(std::integral_constant<unsigned,3>{});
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

// A whole released strip is one temporal window. The event clock is public
// data. Never repeat a held frame to fill the space between two timestamps.
using Z=std::complex<double>;
inline I64 signed_bin(U k) {return k&1 ? -I64((k+1)/2) : I64(k/2);}
inline Z atom(U n,U k,U t) {
    const double u=(t+.5)/n-.5;
    const double phase=-2*std::numbers::pi*(u*u+double(signed_bin(k))*t/n);
    return {std::cos(phase)/std::sqrt(double(n)),std::sin(phase)/std::sqrt(double(n))};
}
inline Index folded(U n) {
    Index a{n};
    while (a.back()>1) a.push_back((a.back()+1)/2);
    std::reverse(a.begin(),a.end());
    return a;
}
inline Index centered(U n) {
    Index a;
    for (U width=1;width<n;width=2*width+1) a.push_back(width);
    a.push_back(n);
    return a;
}
struct Shape {
    U h,w,c,n;
    Index ys,xs,fs;
    U depth;
    double image_scale=16.,motion_scale;
    Shape(U height,U width,U lanes,U frames):
        h(height),w(width),c(lanes),n(frames),ys(folded(h)),xs(folded(w)),fs(centered(n)),
        depth(std::max({ys.size(),xs.size(),fs.size()})),
        motion_scale(image_scale*std::bit_ceil(U(std::sqrt(2.*n))+1)) {
        if (!h||!w||!c||!n || w>kMaxExtent/h/c/2) throw invalid_argument("invalid field geometry");
    }
    U row_size() const {return h*w*c;}
    static U end(const Index& a,U d) {return a[std::min<U>(d,a.size()-1)];}
    Frontier shell(U d,bool moving,U k=0) const {
        // For a newly admitted temporal bin the previous spatial box is empty.
        bool old=d && (!moving || k<end(fs,d-1));
        return Frontier({0,0},{end(ys,d),end(xs,d)},
            old ? Index{end(ys,d-1),end(xs,d-1)} : Index{0,0},(1+moving)*c);
    }
    // Width depends on the support and scale alone, never the payload.
    U8 width(bool moving) const {
        double bound=moving ? 256.*motion_scale*std::sqrt(double(n)*w*h)
                            : 128.*image_scale*std::sqrt(double(w)*h);
        return bound+1<32768. ? 16 : bound+1<2147483648. ? 32 : 64;
    }
};
struct Section {
    Index sites;
    std::vector<I64> values;
    void put(U s,double x) {
        const auto q=I64(std::nearbyint(x));
        if (q) {sites.push_back(s);values.push_back(q);}
    }
};
struct Counts {
    U changed=0,active=0,image=0,motion=0,sections=0,static_holds=0;
    double coefficient_error=0;
};
struct Analysis {
    Shape g;
    Spatial spatial;
    // The hot rows contain only one spatial transform per frame. Link just
    // the changes. There is no frames x coefficients mask or padded cube.
    struct Change { double delta; U t,prev; };
    static constexpr U nil=UINT64_MAX;
    Index last;
    std::vector<Change> updates;
    std::vector<double> key,current,previous;
    Counts count;
    U t=0;
    explicit Analysis(const Shape& shape)
        :g(shape),spatial(g.h,g.w,g.c,g.row_size(),unit),last(g.row_size(),nil),
         current(g.row_size()),previous(g.row_size()) {}
    void push(std::span<U8> pixels) {
        if (pixels.size()!=g.row_size() || t>=g.n) throw invalid_argument("field outside release");
        spatial.apply<false>(pixels.data(),current);
        if (!t) key=current;
        else {
            auto before=updates.size();
            for (U j=0;j<current.size();++j) {
                const double diff=current[j]-previous[j];
                if (!diff) continue;
                updates.push_back({diff,t,last[j]});
                last[j]=updates.size()-1;
            }
            count.static_holds+=before==updates.size();
        }
        previous.swap(current);
        ++t;
    }
    template<class Emit> void sections(Emit emit,bool compare_direct=false) {
        if (t!=g.n) throw invalid_argument("incomplete event clock");
        struct Site {U pixel,channel;};
        std::vector<std::vector<Site>> admitted(g.depth);
        std::vector<Site> active;
        for (U j=0;j<last.size();++j) if (last[j]!=nil) {
            const U pixel=j/g.c;
            const Site s{pixel,j%g.c};
            const U y=pixel/g.w,x=pixel%g.w;
            U d=0;
            while (y>=Shape::end(g.ys,d) || x>=Shape::end(g.xs,d)) ++d;
            active.push_back(s);
            admitted[d].push_back(s);
        }
        count.changed=updates.size();
        count.active=active.size();
        Section b;
        Index xy(2);
        std::vector<Z> tail(g.n+1);
        std::vector<Z> channels(g.c);
        auto publish=[&](const Frontier& f,U d,bool motion,U k) {
            if (b.sites.empty()) return;
            ++count.sections;
            (motion?count.motion:count.image)+=b.sites.size();
            emit(f,d,motion,k,b);
            b.sites.clear(); b.values.clear();
        };
        for (U d=0;d<g.depth;++d) {
            const auto image=g.shell(d,false);
            for (U y=0;y<image.end[0];++y) {
                xy[0]=y;
                for (U x=y<image.prev[0]?image.prev[1]:0;x<image.end[1];++x) {
                    xy[1]=x;
                    const U first=(y*g.w+x)*g.c;
                    const U rank=image.rank(xy,0);
                    for (U l=0;l<g.c;++l) b.put(rank+l,g.image_scale*key[first+l]);
                }
            }
            publish(image,d,false,0);
            if (active.empty()) continue;
            for (U k=0;k<Shape::end(g.fs,d);++k) {
                const auto f=g.shell(d,true,k);
                if (!f.size) continue;
                // z_k = sum_r (x_r-x_{r-1}) sum_{t>=r} U_kt.
                // The final coefficient is relative to x_0, not x_{t-1}.
                for (U j=g.n;j-->0;) tail[j]=tail[j+1]+atom(g.n,k,j);
                const auto& candidates=f.prev[0] ? admitted[d] : active;
                U here=nil;
                auto flush=[&] {
                    if (here==nil) return;
                    const U start=f.rank(xy,0);
                    for (U c=0;c<g.c;++c) b.put(start+c,channels[c].real()*g.motion_scale);
                    for (U c=0;c<g.c;++c) b.put(start+g.c+c,channels[c].imag()*g.motion_scale);
                };
                for (auto s:candidates) {
                    U y=s.pixel/g.w,x=s.pixel%g.w;
                    if (y>=f.end[0] || x>=f.end[1]) continue;
                    if (s.pixel!=here) {
                        flush();
                        here=s.pixel;
                        xy[0]=y; xy[1]=x;
                        std::fill(channels.begin(),channels.end(),Z{});
                    }
                    Z z{};
                    const U index=s.pixel*g.c+s.channel;
                    for (U i=last[index];i!=nil;i=updates[i].prev) z+=updates[i].delta*tail[updates[i].t];
                    channels[s.channel]=z;
                    if (compare_direct) {
                        Z sum{};
                        U end=g.n;
                        for (U i=last[index];i!=nil;i=updates[i].prev) {
                            for (U j=updates[i].t;j<end;++j) {
                                double x=0;
                                for (U p=i;p!=nil;p=updates[p].prev) x+=updates[p].delta;
                                sum+=x*atom(g.n,k,j);
                            }
                            end=updates[i].t;
                        }
                        count.coefficient_error=std::max(count.coefficient_error,std::abs(sum-z));
                    }
                }
                flush();
                publish(f,d,true,k);
            }
        }
    }
};

struct Synthesis {
    Shape g;
    Spatial spatial;
    std::vector<double> key,row;
    struct Lane { U site; double value; };
    struct Bin {std::vector<Lane> real,imag;};
    std::vector<Bin> bands;
    Counts count;
    explicit Synthesis(const Shape& shape)
        :g(shape), spatial(g.h,g.w,g.c,g.row_size(),unit),key(g.row_size()),row(g.row_size()),bands(g.n) {}
    void apply(U d,bool moving,U k,std::span<const U64> sites,std::span<const I64> values) {
        auto f=g.shell(d,moving,k);
        ++count.sections;
        (moving?count.motion:count.image)+=sites.size();
        for (size_t j=0;j<sites.size();++j) {
            U a[2];
            U lane=f.coordinates(sites[j],[&](U i,U x){a[i]=x;});
            U at=(a[0]*g.w+a[1])*g.c+lane%g.c;
            if (!moving) key[at]=values[j]/g.image_scale;
            else (lane<g.c?bands[k].real:bands[k].imag).push_back({at,values[j]/g.motion_scale});
        }
    }
    // t=0 is an explicit key. A zeroed motion beam returns this same key at
    // every tick. The other rows are real samples of the inverse chirplet.
    void frame(U t,std::span<U8> output) {
        if (output.size()!=row.size() || t>=g.n) throw invalid_argument("field outside release");
        row=key;
        if (t) for (U k=0;k<g.n;++k) {
            const Z w=atom(g.n,k,t);
            const auto& b=bands[k];
            for (const auto& a:b.real) row[a.site]+=w.real()*a.value;
            for (const auto& a:b.imag) row[a.site]+=w.imag()*a.value;
        }
        spatial.apply<true>(output.data(),row);
    }
};
} // namespace cca::field
