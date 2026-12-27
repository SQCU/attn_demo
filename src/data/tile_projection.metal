#include <metal_stdlib>
#include "tile_page.h"
using namespace metal;

struct Measurement { uint start,count,own,mask; };
struct Incidence { long weight; uint offset,mask; };

// Each half SIMD group contracts a rank word. Prefix sums remain in
// registers through emission. No lane may leave before the last shuffle.
struct Directory { atomic_uint head; uint page[CCC_SLOT_PAGES]; };
kernel void sparse_q32(device const short4* input      [[buffer(0)]],
                       device const Incidence* links   [[buffer(1)]],
                       device const Measurement* tasks [[buffer(2)]],
                       device uint* result             [[buffer(3)]],
                       device Directory* output        [[buffer(4)]],
                       device uchar* pages             [[buffer(5)]],
                       uint i [[thread_position_in_grid]],
                       ushort local [[thread_index_in_simdgroup]]) {
    const uint row=i>>4, lane=i&15, bit=1u<<lane;
    const ushort first=local&16u;
    const Measurement m=tasks[row];
    long4 sum=0;
    if(m.mask&(bit<<16)) {
        for(uint j=m.start;j<m.start+m.count;++j) {
            const Incidence f=links[j];
            if(f.mask&bit) {
                uint index=f.offset+popcount(f.mask&(bit-1));
                sum+=long4(input[index])*f.weight;
            }
        }
    }
    int4 v=int4((sum+long(0x80000000u))>>32);
    if(m.mask&bit) v+=int4(input[m.own+popcount(m.mask&(bit-1))]);

    uint size=12;
    uint4 digit,carry,mask,extra,start,pos;
    #pragma unroll
    for(ushort c=0;c<4;++c) {
        const uint zz=(as_type<uint>(v[c])<<1)^as_type<uint>(v[c]>>31);
        const uint z=zz-1u;
        digit[c]=min(z,255u);
        carry[c]=z-255u;
        const uint n=zz>=256u?1u+uint(carry[c]>=128u)+uint(carry[c]>=16384u)
                           +uint(carry[c]>=2097152u)+uint(carry[c]>=268435456u):0u;
        const uint bits=simd_or(zz?(1u<<local):0u);
        mask[c]=(bits>>first)&65535u;
        const uint off=simd_prefix_exclusive_sum(n);
        pos[c]=off-simd_shuffle(off,first);
        extra[c]=simd_shuffle(pos[c]+n,ushort(first+15));
        start[c]=size;
        size+=popcount(mask[c])+extra[c];
    }
    uint address=0xffffffffu;
    if(!lane) {
        if(size>12) {
            uint at=atomic_fetch_add_explicit(&output->head,(size+3u)&~3u,memory_order_relaxed);
            address=output->page[at/CCC_PAGE_STEP]*CCC_PAGE_BYTES+at%CCC_PAGE_STEP;
        }
        result[row]=address;
    }
    address=simd_shuffle(address,first);
    if(address==0xffffffffu) return;
    device uchar* bytes=pages+address;
    if(!lane) {
        *reinterpret_cast<device packed_ushort4*>(bytes)=packed_ushort4(ushort4(mask));
        *reinterpret_cast<device uchar4*>(bytes+8)=uchar4(extra);
    }
    #pragma unroll
    for(ushort c=0;c<4;++c) {
        if(!(mask[c]&bit)) continue;
        uint j=popcount(mask[c]&(bit-1));
        bytes[start[c]+j]=uchar(digit[c]);
        if(digit[c]==255u) {
            device uchar* dst=bytes+start[c]+popcount(mask[c])+pos[c];
            uint t=carry[c];
            while(t>=128u) { *dst++=uchar(t|128u);t>>=7; }
            *dst=uchar(t);
        }
    }
}
