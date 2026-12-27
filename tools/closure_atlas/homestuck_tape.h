// Storage framing sits outside ccctok and clodtok. A file with suffix
// .u16.zst contains the exact same little-endian actions as a tape slice.
#pragma once
#include "homestuck_counts.h"
#include <zstd.h>
#include <bit>
#include <memory>

namespace hs {
using IDs=std::vector<U16>;
inline void little_endian(IDs& ids) {
    if constexpr(std::endian::native==std::endian::big)
        for(auto& id:ids) id=U16((id>>8)|(id<<8));
}
inline IDs recover(const fs::path& path,U64 stop=UINT64_MAX) {
    std::ifstream in(path,std::ios::binary);
    if (!in) throw std::runtime_error("cannot open "+path.string());
    auto drop=[](ZSTD_DStream* p){ZSTD_freeDStream(p);};
    std::unique_ptr<ZSTD_DStream,decltype(drop)> reader(ZSTD_createDStream(),drop);
    if (!reader) throw std::bad_alloc();
    Buffer chunk(ZSTD_DStreamInSize());
    in.read(reinterpret_cast<char*>(chunk.data()),chunk.size());
    ZSTD_inBuffer input={chunk.data(),size_t(in.gcount()),0};
    const auto bytes=ZSTD_getFrameContentSize(chunk.data(),input.size);
    if (bytes>=ZSTD_CONTENTSIZE_ERROR || bytes%2) throw std::runtime_error("invalid ID framing");
    IDs ids(std::min<U64>(stop,bytes/2));
    ZSTD_outBuffer output={ids.data(),ids.size()*sizeof(U16),0};
    size_t left=1;
    while(left && (output.pos<output.size || output.size==bytes)) {
        if (input.pos==input.size) {
            in.read(reinterpret_cast<char*>(chunk.data()),chunk.size());
            auto n=size_t(in.gcount());
            if (!n) throw std::runtime_error("truncated ID file");
            input={chunk.data(),n,0};
        }
        left=ZSTD_decompressStream(reader.get(),&output,&input);
        if (ZSTD_isError(left)) throw std::runtime_error(ZSTD_getErrorName(left));
    }
    if (output.pos!=output.size) throw std::runtime_error("incomplete ID file");
    little_endian(ids);
    return ids;
}

inline int present(IDs ids,const Vocab& v,std::string_view request) {
    if (request=="wire") {
        auto f=detokenize_ids(ids,v,false);
        std::cout.write(reinterpret_cast<const char*>(f.wire.data()),f.wire.size());
    } else {
        if (request=="scopes") {
            IDTransducer state(&v,false);
            for(auto& id:ids) {
                U16 next=id;
                id=state.current_scope_u16();
                state.push_id(next);
            }
        }
        little_endian(ids);
        std::cout.write(reinterpret_cast<const char*>(ids.data()),ids.size()*sizeof(U16));
    }
    return 0;
}
} // namespace hs
