// Storage framing lies outside ccctok and clodtok. A .u16.zst file is
// exactly the little-endian action stream used by a slice of a U16 tape.
#pragma once
#include "../clodtok.h"
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <zstd.h>

namespace cca::tape {
namespace fs=std::filesystem;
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
    std::vector<U8> chunk(ZSTD_DStreamInSize());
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


struct Cut {U64 stage,wire,ids;};
struct Entry {
    std::string path;
    U64 frames=0,source_bytes=0;
    std::vector<Cut> cuts;

    // A cut is a boundary after both the spatial and temporal parts.
    // A singleton stage still has its closing root in the continuation.
    static size_t prompt(size_t n,double fraction) {
        const auto count=size_t(std::nearbyint(std::clamp(fraction,0.,1.)*n));
        return std::clamp<size_t>(count,1,n>1?n-1:1)-1;
    }
};
struct Library {
    fs::path root;
    std::vector<Entry> rows;
    Vocab book;
    std::vector<U8> book_bytes;
    bool originals;
    explicit Library(const fs::path& dir,const std::string& name="clodtok-768.ccv",
                     const fs::path& roster={}):root(dir),originals(!roster.empty()) {
        if (originals) {
            read_index(roster);
        } else {
            read_dictionary(root/name);
            read_index(root/"fields/motion.tsv");
        }
    }
    void read_dictionary(const fs::path& path) {
        book_bytes.resize(fs::file_size(path));
        std::ifstream b(path,std::ios::binary);
        if (!b.read(reinterpret_cast<char*>(book_bytes.data()),book_bytes.size()) ||
            !book.load_ccv1(book_bytes)) throw std::runtime_error("Missing tape vocabulary");
    }
    void read_index(const fs::path& input) {
        std::ifstream index(input);
        std::string line;
        std::getline(index,line);
        // Resolve column names once. Offset, shape and support are declared
        // by the producer, never inferred from the name or the file size.
        std::istringstream header(line);
        std::vector<std::string> cols;
        for (std::string s;std::getline(header,s,'\t');) cols.push_back(std::move(s));
        const auto col=[&](const char* label) -> size_t {
            auto i=std::find(cols.begin(),cols.end(),label);
            if (i==cols.end()) throw std::runtime_error(std::string("Missing field column ")+label);
            return i-cols.begin();
        };
        const auto path_col=col("path"),ok=col("status"),n=col("frames");
        const auto source=originals ? col("kind") : col("gif_bytes");
        const auto cuts=originals ? cols.size() : col("stage_wire_id_prefixes");
        while (std::getline(index,line)) {
            std::istringstream in(line);
            Entry e;
            std::string s;
            for (size_t i=0;std::getline(in,s,'\t');++i) {
                if (i==ok && s!=(originals?"parsed":"ok")) throw std::runtime_error("Unencoded field "+e.path);
                if (i==path_col) e.path=s;
                if (i==n) e.frames=std::stoull(s);
                if (i==source) {
                    if (!originals) e.source_bytes=std::stoull(s);
                    else if (s!="gif-animated" && s!="gif-still") { e.path.clear();break; }
                }
                if (i==cuts) {
                    std::istringstream tail(s);
                    Cut c;
                    char sep;
                    while (tail>>c.stage>>sep>>c.wire>>sep>>c.ids>>sep) e.cuts.push_back(c);
                }
            }
            if (!e.path.empty()) rows.push_back(std::move(e));
        }
        std::sort(rows.begin(),rows.end(),[](const Entry& a,const Entry& b){return a.path<b.path;});
        if (rows.empty()) throw std::runtime_error("No field records in "+input.string());
    }
    IDs actions(const Entry& e,U64 end=UINT64_MAX) const {
        return recover(root/"fields"/(e.path+".u16.zst"),end);
    }
};

// Stable path partition for these complete documents. A beam and full
// document always refer to the same row. Never split by stage or tick.
struct Source:Library {
    std::vector<size_t> groups[2][3];
    Source(const std::string& dir,const std::string& book_name,U64 modulus,const std::string& roster):
        Library(dir,book_name,roster) {
        if (!modulus) throw std::invalid_argument("Zero holdout modulus");
        for (size_t i=0;i<rows.size();++i) {
            const auto& e=rows[i];
            U64 h=0;
            for (U8 b:e.path) h=splitmix64(h^b);
            auto& g=groups[h%modulus==0];
            g[0].push_back(i);
            g[e.frames==1?1:2].push_back(i);
        }
    }
    const std::vector<size_t>& domain(bool holdout,const std::string& modality) const {
        if (modality.empty()) return groups[holdout][0];
        if (modality=="image") return groups[holdout][1];
        if (modality=="motion") return groups[holdout][2];
        throw std::invalid_argument("Unknown field selection");
    }
};
} // namespace cca::tape
