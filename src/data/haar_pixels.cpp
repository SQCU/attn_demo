// Exact integer numerators of retained Haar scaling functions.
// The input is a borrowed bottom-up OpenGL RGBA8 surface. Outside its
// extent the centred signal is zero. The fourth component is energy for
// measuring RGB error after synthesis, never a coefficient.
#include <arm_neon.h>
#include <algorithm>
#include <cstdint>

extern "C" void haar_numerators(const uint8_t *pixels,int w,int h,
    const int *ys,int ny,const int *xs,int nx,int64_t *out){
    for(int j=0;j<ny;++j){
        int stop=std::min(h,ys[j+1]);
        for(int i=0;i<nx;++i,out+=4){
            int last=std::min(w,xs[i+1]);
            int64_t energy=0;
            uint32x4_t sums[3]={};
            int64_t tail[3]={};
            for(int y=ys[j];y<stop;++y){
                const uint8_t *line=pixels+4*(h-1-y)*w;
                int x=xs[i];
                uint32x4_t xy={};
                for(;x+16<=last;x+=16){
                    auto rgba=vld4q_u8(line+x*4);
                    for(int c=0;c<3;++c){
                        auto v=rgba.val[c];
                        sums[c]=vpadalq_u16(sums[c],vpaddlq_u8(v));
                        auto lo=vget_low_u8(v),hi=vget_high_u8(v);
                        xy=vpadalq_u16(xy,vmull_u8(lo,lo));
                        xy=vpadalq_u16(xy,vmull_u8(hi,hi));
                    }
                }
                energy+=vaddlvq_u32(xy);
                for(;x<last;++x)for(int c=0;c<3;++c){
                    int q=line[4*x+c];
                    tail[c]+=q;
                    energy+=q*q;
                }
            }
            for(int c=0;c<3;++c)out[c]=vaddlvq_u32(sums[c])+tail[c];
            out[3]=energy;
        }
    }
}
