// Storage framing lies outside ccctok and clodtok. A .u16.zst file is
// exactly the little-endian action stream used by a slice of a U16 tape.
#pragma once
#include "../clodtok.h"
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <map>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <sstream>
#include <zstd.h>

namespace cca::tape {
namespace fs=std::filesystem;
using IDs=std::vector<U16>;
inline void little_endian(std::span<U16> ids) {
    if constexpr(std::endian::native==std::endian::big)
        for(auto& id:ids) id=U16((id>>8)|(id<<8));
}
// Sequentially consume the requested ID interval. A single display
// document can be much longer than a batch. Keep the decompressor at
// the exact last ID requested, including across lookahead boundaries.
class Reader {
    std::ifstream in;
    std::unique_ptr<ZSTD_DStream,decltype(&ZSTD_freeDStream)> z{nullptr,ZSTD_freeDStream};
    std::vector<U8> block;
    ZSTD_inBuffer input{};
    U64 remaining=0;
    void refill() {
        in.read(reinterpret_cast<char*>(block.data()),block.size());
        if (!in.gcount()) throw std::runtime_error("truncated ID file");
        input={block.data(),size_t(in.gcount()),0};
    }
public:
    Reader(const fs::path& path,U64 offset=0,U64 count=UINT64_MAX,bool compressed=true):
        in(path,std::ios::binary) {
        if (!in) throw std::runtime_error("cannot open "+path.string());
        remaining=count;
        if (!compressed) {
            in.seekg(2*offset);
            return;
        }
        z.reset(ZSTD_createDStream());
        if (!z) throw std::bad_alloc();
        block.resize(std::min<uintmax_t>(ZSTD_DStreamInSize(),fs::file_size(path)));
        refill();
        const U64 size=ZSTD_getFrameContentSize(block.data(),input.size);
        if (size>=ZSTD_CONTENTSIZE_ERROR || size%2 || offset ||
            (count!=UINT64_MAX && count!=size/2)) throw std::runtime_error("invalid ID framing");
        remaining=size/2;
    }
    U64 left() const {return remaining;}
    void read(std::span<U16> dst) {
        if (dst.size()>remaining) throw std::runtime_error("ID range outside document");
        if (!z) {
            if (!in.read(reinterpret_cast<char*>(dst.data()),dst.size_bytes()))
                throw std::runtime_error("incomplete ID tape");
        } else {
            ZSTD_outBuffer output{dst.data(),dst.size_bytes(),0};
            size_t more=1;
            while (more && (output.pos<output.size || dst.size()==remaining)) {
                if (input.pos==input.size) refill();
                more=ZSTD_decompressStream(z.get(),&output,&input);
                if (ZSTD_isError(more)) throw std::runtime_error(ZSTD_getErrorName(more));
            }
            if (output.pos!=output.size || (!more && dst.size()!=remaining))
                throw std::runtime_error("incomplete ID file");
        }
        remaining-=dst.size();
        little_endian(dst);
    }
};

inline IDs recover(const fs::path& path,U64 stop=UINT64_MAX) {
    Reader in(path);
    IDs ids(std::min(stop,in.left()));
    in.read(ids);
    return ids;
}

// Feed ID chunks into the ordinary reader until the requested cut.
// The ID list is never held alongside the reconstructed wire.
inline Forest replay(const fs::path& path,const Vocab& book,U64 stop=UINT64_MAX,U64* used=nullptr) {
    Reader input(path);
    U64 n=std::min(input.left(),stop);
    if (used) *used=n;
    IDs scratch(std::min<U64>(n,ZSTD_DStreamOutSize()/sizeof(U16)));
    IDTransducer tx(&book,false);
    while (n) {
        auto part=std::span(scratch).first(std::min<U64>(n,scratch.size()));
        input.read(part);
        tx.push_ids(part);
        n-=part.size();
    }
    return std::move(tx).finish();
}

// Scope runs are index data on disk. The only training-facing quantity
// is the pre-action state at each requested position, never a run length.
class Mapping {
    const U8* base=nullptr;
    size_t length=0;
public:
    Mapping()=default;
    Mapping(const Mapping&)=delete;
    ~Mapping(){if (base) munmap(const_cast<U8*>(base),length);}
    void open(const fs::path& path) {
        length=fs::file_size(path);
        const int fd=::open(path.c_str(),O_RDONLY);
        if (fd<0) throw std::runtime_error("cannot open "+path.string());
        void* p=mmap(nullptr,length,PROT_READ,MAP_PRIVATE,fd,0);
        ::close(fd);
        if (p==MAP_FAILED) throw std::runtime_error("cannot map "+path.string());
        base=static_cast<const U8*>(p);
    }
    std::span<const U8> range(U64 offset,U64 bytes) const {
        if (offset>length || bytes>length-offset) throw std::runtime_error("scope data outside index");
        return {base+offset,size_t(bytes)};
    }
};

struct ScopeCursor {
    std::span<const U8> input;
    U64 left=0;
    U16 value=0;
    void read(std::span<U16> dst) {
        while (!dst.empty()) {
            if (!left) {
                unsigned shift=0;
                for (;;) {
                    if (input.empty() || shift>=63) throw std::runtime_error("invalid scope length");
                    U8 b=input[0];
                    input=input.subspan(1);
                    left|=U64(b&127)<<shift;
                    if (!(b&128)) break;
                    shift+=7;
                }
                if (!left || input.size()<2) throw std::runtime_error("invalid scope run");
                value=input[0]|(U16(input[1])<<8);
                input=input.subspan(2);
            }
            auto n=std::min<U64>(left,dst.size());
            std::fill_n(dst.begin(),n,value);
            left-=n;
            dst=dst.subspan(n);
        }
    }
};

struct Cut {U64 stage,wire,ids;};
struct Entry {
    std::string path,parent,modality,storage;
    bool compressed=false;
    U64 frames=0,source_bytes=0,offset=0,total=0,wire=0;
    std::span<const U8> runs;
    void read_cuts(std::istream& in) {
        Cut c;
        char sep;
        while (in>>c.stage>>sep>>c.wire>>sep>>c.ids>>sep) cuts.push_back(c);
    }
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
    Mapping runs;
    explicit Library(const fs::path& dir,const std::string& name="clodtok-768.ccv",
                     const fs::path& roster={},const fs::path& actions={},const std::string& observation={}):
        root(dir),originals(!roster.empty()) {
        if (originals) {
            read_index(roster);
        } else {
            read_dictionary(root/name);
            if (actions.empty()) read_index(root/"fields/motion.tsv");
            else read_actions(actions,observation);
        }
    }
    void read_dictionary(const fs::path& path) {
        book_bytes.resize(fs::file_size(path));
        std::ifstream b(path,std::ios::binary);
        if (!b.read(reinterpret_cast<char*>(book_bytes.data()),book_bytes.size()) ||
            !book.load_ccv1(book_bytes)) throw std::runtime_error("Missing tape vocabulary");
    }
    // The producer owns this roster. A storage location is in IDs,
    // scope offsets in bytes, and every cut is (stage, byte end, ID end).
    void read_actions(fs::path input,const std::string& observation) {
        std::ifstream index(input);
        runs.open(input.replace_extension(".runs"));
        std::string line;
        std::getline(index,line);
        while (std::getline(index,line)) {
            std::istringstream row(line);
            Entry e;
            for(auto* col:{&e.path,&e.parent,&e.modality}) std::getline(row,*col,'\t');
            std::string view;
            std::getline(row,view,'\t');
            if (!observation.empty() && observation!=view) continue;
            row>>e.source_bytes;
            row.get();
            std::getline(row,e.storage,'\t');
            U64 start,length,changes;
            if (!(row>>e.compressed>>e.offset>>e.total>>e.wire>>start>>length>>changes) || e.total<2)
                throw std::runtime_error("invalid action record "+e.path);
            e.runs=runs.range(start,length);
            e.read_cuts(row);
            if (e.cuts.empty() || e.cuts.back().ids>=e.total)
                throw std::runtime_error("incomplete action record "+e.path);
            rows.push_back(std::move(e));
        }
        if (rows.empty()) throw std::runtime_error("no actions in "+input.string());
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
                    e.read_cuts(tail);
                }
            }
            if (e.path.empty()) continue;
            e.parent=e.path;
            e.modality=e.frames==1?"image":"motion";
            rows.push_back(std::move(e));
        }
        std::sort(rows.begin(),rows.end(),[](const Entry& a,const Entry& b){return a.path<b.path;});
        if (rows.empty()) throw std::runtime_error("No field records in "+input.string());
    }
    IDs actions(const Entry& e,U64 end=UINT64_MAX) const {
        if (e.storage.empty()) return recover(root/"fields"/(e.path+".u16.zst"),end);
        Reader input(root/e.storage,e.offset,e.total,e.compressed);
        IDs data(std::min(end,e.total));
        input.read(data);
        return data;
    }
};

// The whole observation is available for draw(). For training windows a
// cursor advances over the same tape, keeping one target for the next input.
class Window {
    Reader stream;
    ScopeCursor scope;
    U64 position=0,prompt=0;
    U16 carry=0;
public:
    const U64 pairs,source_bytes;
    Window(const Library& owner,const Entry& e,double fraction):
        stream(owner.root/e.storage,e.offset,e.total,e.compressed),scope{e.runs},
        prompt(fraction<0?0:e.cuts[e.prompt(e.cuts.size(),fraction)].ids),
        pairs(e.total-1),source_bytes(e.source_bytes) {
        stream.read({&carry,1});
    }
    void copy(std::span<U16> x,std::span<U16> y,std::span<U16> scopes,std::span<float> mask) {
        const size_t n=x.size();
        if (!n || n!=y.size() || n!=scopes.size() || n!=mask.size() || n>pairs-position)
            throw std::invalid_argument("mismatched window");
        stream.read(y);
        x[0]=carry;
        std::copy_n(y.begin(),n-1,x.begin()+1);
        carry=y.back();
        scope.read(scopes);
        // Position i predicts action i+1. The first reply target counts.
        const size_t skip=prompt>position+1?std::min<U64>(n,prompt-position-1):0;
        std::fill_n(mask.begin(),skip,0.f);
        std::fill(mask.begin()+skip,mask.end(),1.f);
        position+=n;
    }
};

// Assign the original, its field, and all of its other observations
// to the same partition even when their relative names are different.
struct Source:Library {
    std::map<std::string,std::vector<size_t>> groups[2];
    Source(const std::string& dir,const std::string& book_name,U64 modulus,
           const std::string& roster,const std::string& actions,const std::string& observation={}):
        Library(dir,book_name,roster,actions,observation) {
        if (!modulus) throw std::invalid_argument("Zero holdout modulus");
        for (size_t i=0;i<rows.size();++i) {
            const auto& e=rows[i];
            U64 h=0;
            for (U8 b:e.parent) h=splitmix64(h^b);
            auto& g=groups[h%modulus==0];
            g[""].push_back(i);
            g[e.modality].push_back(i);
        }
    }
    const std::vector<size_t>& domain(bool holdout,const std::string& modality) const {
        const auto& g=groups[holdout];
        const auto it=g.find(modality);
        static const std::vector<size_t> empty;
        return it==g.end()?empty:it->second;
    }
    const Entry& row(bool holdout,const std::string& modality,U64 i) const {
        return rows.at(domain(holdout,modality).at(i));
    }
};
} // namespace cca::tape
