// Adjacent products use the same input and output addressing in each
// kernel. Each SIMD group owns all four planes for its 32 input lanes.
#include <metal_stdlib>
#include "tile_bits.h"
using namespace metal;
using namespace cca::tiles;

struct Tape {
    device const uchar* src;
    device const SpanView* parts;
    device const ulong* index;
    Stripe x;

    uchar get(ulong i) const {
        i=x.reverse?x.length-1-i:i;
        if(!x.cpuBase) return src[i];
        ulong p=index[i>>6];
        while(i>=parts[p].end) ++p;
        return src[(parts[p].address-x.cpuBase)+(i-parts[p].begin)];
    }
};
inline uint extend(device const Arc* trie,uint j,uchar c) {
    uint k=trie[j].child;
    while(k && trie[k].label!=c) k=trie[k].sibling;
    return k;
}

#define TILE_ARGS \
    constant Stripe& stripe [[buffer(0)]], \
    device const uchar* src [[buffer(1)]], \
    device const SpanView* parts [[buffer(2)]], \
    device const ulong* index [[buffer(3)]], \
    device const ushort* roots [[buffer(4)]], \
    device const Arc* trie [[buffer(5)]], \
    device const Selection* selection [[buffer(6)]], \
    device const ulong* offsets [[buffer(7)]], \
    device uchar* dst [[buffer(8)]], \
    device const uint* prefix [[buffer(9)]], \
    device const uchar* pool [[buffer(10)]], \
    uint i [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]

kernel void dictionary_relation(TILE_ARGS) {
    if(ulong(i>>6)*64>=stripe.length) return;
    const Tape input={src,parts,index,stripe};
    const ulong pos=i;
    uchar a=pos<stripe.length?input.get(pos):0;
    uchar b=simd_shuffle_down(a,1);
    if(lane==31 && pos+1<stripe.length) b=input.get(pos+1);
    uint j=pos+1<stripe.length?roots[(uint(a)<<8)|b]:0;
    uint m=1;
    for(uint n=2;j;++n) {
        Arc e=trie[j];
        if(e.id) m=n;
        if(!e.child || pos+n>=stripe.length) break;
        j=extend(trie,j,input.get(pos+n));
    }
    const uint bit=1u<<lane;
    const uint hit=simd_or(m>1?bit:0);
    const uint crossed=simd_or((bit<<1)*Halves::below(m-1));
    const uint changes=simd_or(a!=b && pos+1<stripe.length?bit:0);
    const uint tail=simd_max(max(32u,uint(lane)+m))-32;
    if(!lane) reinterpret_cast<device Coverage*>(dst)[i>>5]=Coverage{{hit,crossed,changes,tail}};
}

kernel void dictionary_select(TILE_ARGS) {
    if(i>=stripe.length) return;
    const auto p=selection[i>>6];
    const uint k=i&63;
    if(!(p.starts&(1ul<<k))) return;
    const Tape input={src,parts,index,stripe};
    const auto next=p.starts&~Register::below(k+1);
    const uint len=(next?uint(ctz(next)):uint(min(64ul,stripe.length-(i&~63u)))+p.overhang)-k;
    const ulong base=offsets[i/stripe.grain]+p.rank+Register::rank(p.starts,k);
    const ulong at=stripe.reverse?stripe.words-1-base:base;
    ushort id=input.get(i);
    if(len>1) {
        uint e=roots[(uint(id)<<8)|input.get(ulong(i)+1)];
        for(uint k=2;k<len;++k) e=extend(trie,e,input.get(ulong(i)+k));
        id=trie[e].id;
    }
    reinterpret_cast<device ushort*>(dst)[at]=id;
}

// Each SIMD group gets an independent rank. Adjacent IDs with the same
// length have consecutive destinations, including a ragged final group.
kernel void dictionary_expand(TILE_ARGS) {
    if((i&~31u)>=stripe.length) return;
    const auto id=i<stripe.length?reinterpret_cast<device const ushort*>(src)[i]:ushort(0);
    const bool present=id<stripe.entries;
    const uint start=present?prefix[id]:0;
    const uint width=i<stripe.length?(present?prefix[id+1]-start:2u):0;
    auto rank=offsets[i>>5]+simd_prefix_exclusive_sum(width);
    for(uint j=0;j<width;++j) dst[rank+j]=present?pool[start+j]:uchar(id>>(8*j));
}
