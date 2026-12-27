#include <metal_stdlib>
using namespace metal;

struct Measurement { uint start,count,own,mask; };
struct Incidence { long weight; uint offset,mask; };

// The upper 16 bits of mask name the lane union. The lower 16 bits
// name the pivot's own values. One SIMD group covers two rank intervals.
kernel void sparse_q32(device const short4* input      [[buffer(0)]],
                       device const Incidence* links   [[buffer(1)]],
                       device const Measurement* tasks [[buffer(2)]],
                       device int4* result             [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    uint row=i>>4, bit=1u<<(i&15);
    const Measurement m=tasks[row];
    if(!(m.mask&(bit<<16))) return;
    long4 sum=0;
    for(uint j=m.start;j<m.start+m.count;++j) {
        const Incidence f=links[j];
        if(f.mask&bit) {
            uint index=f.offset+popcount(f.mask&(bit-1));
            sum+=long4(input[index])*f.weight;
        }
    }
    int4 v=int4((sum+long(0x80000000u))>>32);
    if(m.mask&bit) v+=int4(input[m.own+popcount(m.mask&(bit-1))]);
    result[i]=v;
}
