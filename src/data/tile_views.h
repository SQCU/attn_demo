// Mesh /mesh0-paged compiler specification, sections 2 and 3.
// The binding carries the storage. The descriptor carries only the
// coordinates of the borrowed view. No row has an owning container.
#pragma once
#include "tile.h"

namespace cca::tiles {
constexpr Slot32 local_slab=0,source_slab=1,target_slab=2,surface_slab=3;
constexpr uint16_t read_only=2;

inline mesh_tile strided(Slot32 slab,Size at,Size rows,Size columns,
                         Size major,Size minor,mesh_tile_dtype type,Slot16 flags=0) {
    return {slab,Slot32(at/page_size),at,Slot32(rows),Slot32(columns),
            Slot32(major),Slot32(minor),uint8_t(type),0,flags};
}
inline mesh_tile slice(mesh_tile x,Size i,Size j,Size rows,Size columns) {
    x.byte_off+=i*x.stride_r+j*x.stride_c;
    x.base_page=Slot32(x.byte_off/page_size);
    x.rows=Slot32(rows);x.cols=Slot32(columns);
    return x;
}
inline Size bytes(const mesh_tile& x) {
    return x.rows && x.cols?Size(x.rows-1)*x.stride_r+Size(x.cols)*x.stride_c:0;
}
inline Byte* resolve(const Pages& pages,mesh_tile x) {
    return pages.data()+Size(x.base_page)*page_size+(x.byte_off%page_size);
}
template<class T> inline T* row(const Pages& p,mesh_tile x,Size i) {
    return reinterpret_cast<T*>(resolve(p,x)+i*x.stride_r);
}
inline Size byte_offset(const Pages& p,const void* ptr) {
    return uintptr_t(ptr)-uintptr_t(p.data());
}
inline mesh_tile borrow(const Pages& p,const void* base,Size rows,Size columns,
                        Size element,mesh_tile_dtype type,Slot32 foreign=source_slab) {
    auto offset=byte_offset(p,base);
    bool local=offset<p.reserved();
    return strided(local?local_slab:foreign,local?offset:0,rows,columns,
                   columns*element,element,type,foreign==source_slab?read_only:0);
}

// The issuer already has each operand's endpoint. Advance the rank
// at that endpoint. No second pass over the command's directories.
struct SpanDirectory {
    SpanIndex* data;
    Size words,filled=0,rank=0;
    SpanDirectory(Arena& a,Size length):
        data(a.array<SpanIndex>(ceil_div(length,64))),words(ceil_div(length,64)) {}
    void end(Size k) {
        if(!words) return;
        const auto word=(k-1)>>6;
        while(filled<=word) data[filled++]={rank,0};
        data[word].ends|=Slot64(1)<<((k-1)&63);
        ++rank;
    }
};

// Carve a rectangular result and return the remaining bytes of a disjoint
// prebound slab. Large windows are split on rows by the caller.
struct Pair {mesh_tile result,remainder;};
inline Pair carve(mesh_tile slab,Size n,Size k,Size element,mesh_tile_dtype type) {
    auto begin=align(slab.byte_off,64);
    auto a=strided(slab.slab_idx,begin,n,k,element*k,element,type);
    auto used=align(bytes(a),64)+begin-slab.byte_off;
    if(used>bytes(slab)) exhausted();
    return {a,strided(slab.slab_idx,slab.byte_off+used,bytes(slab)-used,1,1,1,TILE_U8)};
}
// Map rows of x with a borrowed second operand. The sparse relation in
// the first row selects, by rank, the corresponding entries of y.
template<class F,class Done>
inline void map_rows(Worker& w,const Pages& pages,mesh_tile x,mesh_tile y,Grid grid,F f,Done done) {
    map_tiles(w,grid,
        [=,&pages](Worker&,Size i){f(pages,slice(x,i,0,1,x.cols),y);},done);
}
} // namespace cca::tiles
