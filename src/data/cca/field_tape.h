// Storage framing lies outside ccctok and clodtok. A .u16.zst file is
// exactly the little-endian action stream used by a slice of a U16 tape.
#pragma once
#include "field_program.h"
#include <optional>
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
// Acquisition owns the descriptor and mapping. Neither the tokenizer
// nor a tape cursor has a refill loop or an intermediate file buffer.
class Mapping {
    const U8* base=nullptr;
    size_t length=0;
public:
    Mapping()=default;
    explicit Mapping(const fs::path& path) {open(path);}
    Mapping(const Mapping&)=delete;
    Mapping(Mapping&& m) noexcept:base(std::exchange(m.base,nullptr)),length(std::exchange(m.length,0)) {}
    ~Mapping(){if (base) munmap(const_cast<U8*>(base),length);}
    void open(const fs::path& path) {
        const auto size=fs::file_size(path);
        void* p=nullptr;
        if(size) {
            const int fd=::open(path.c_str(),O_RDONLY);
            if (fd<0) throw std::runtime_error("cannot open "+path.string());
            p=mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0);
            ::close(fd);
            if (p==MAP_FAILED) throw std::runtime_error("cannot map "+path.string());
        }
        if(base) munmap(const_cast<U8*>(base),length);
        base=static_cast<const U8*>(p);
        length=size;
    }
    void prefetch() const {
        if(length) (void)madvise(const_cast<U8*>(base),length,MADV_WILLNEED);
    }
    tiles::Bytes bytes() const {return {base,length};}
    tiles::Bytes range(U64 offset,U64 bytes) const {
        if (offset>length || bytes>length-offset) throw std::runtime_error("range outside mapping");
        return this->bytes().subspan(offset,bytes);
    }
};

// Sequentially consume the requested ID interval. A single display
// document can be much longer than a batch. Keep the decompressor at
// the exact last ID requested, including across lookahead boundaries.
class Reader {
    Mapping source;
    std::unique_ptr<ZSTD_DStream,decltype(&ZSTD_freeDStream)> z{nullptr,ZSTD_freeDStream};
    ZSTD_inBuffer input{};
    U64 remaining=0;
public:
    Reader(const fs::path& path,U64 offset=0,U64 count=UINT64_MAX,bool compressed=true):source(path) {
        auto bytes=source.bytes();
        if (!compressed) {
            if(count==UINT64_MAX && offset<=bytes.size()/2) count=bytes.size()/2-offset;
            if(offset>bytes.size()/2 || count>bytes.size()/2-offset)
                throw std::runtime_error("action range outside tape");
            remaining=count;
            bytes=bytes.subspan(2*offset,2*count);
        } else {
            const U64 size=ZSTD_getFrameContentSize(bytes.data(),bytes.size());
            if (size>=ZSTD_CONTENTSIZE_ERROR || size%2 || offset ||
                (count!=UINT64_MAX && count!=size/2)) throw std::runtime_error("invalid ID framing");
            remaining=size/2;
            z.reset(ZSTD_createDStream());
            if (!z) throw std::bad_alloc();
        }
        input={bytes.data(),bytes.size(),0};
    }
    U64 left() const {return remaining;}
    void read(std::span<U16> dst) {
        if (dst.size()>remaining) throw std::runtime_error("ID range outside document");
        if (!z) {
            if(!dst.empty()) std::memcpy(dst.data(),static_cast<const U8*>(input.src)+input.pos,dst.size_bytes());
            input.pos+=dst.size_bytes();
        } else {
            ZSTD_outBuffer output{dst.data(),dst.size_bytes(),0};
            size_t more=1;
            while (more && (output.pos<output.size || dst.size()==remaining)) {
                auto before=input.pos+output.pos;
                more=ZSTD_decompressStream(z.get(),&output,&input);
                if (ZSTD_isError(more)) throw std::runtime_error(ZSTD_getErrorName(more));
                if(more && input.pos+output.pos==before) throw std::runtime_error("truncated ID file");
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
inline Forest replay(Reader input,const Vocab& book,U64 stop=UINT64_MAX,U64* used=nullptr) {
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

// Scope lengths are storage metadata only. Expose the pre-action key.
struct ScopeCursor {
    std::span<const U8> input;
    U64 left=0;
    U16 value=0;
    void read(std::span<U16> dst) {
        while (!dst.empty()) {
            if (!left) {
                unsigned shift=0;
                for (;;) {
                    if (input.empty()) throw std::runtime_error("invalid scope length");
                    U8 b=input[0];
                    input=input.subspan(1);
                    const int st=feed_varint_step(left,shift,b,UINT64_MAX);
                    if (st<0) throw std::runtime_error("invalid scope length");
                    if (st>0) break;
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
    static U64 release(const field::program::Publication& p,double fraction,bool ids) {
        if(fraction<0) return 0;
        size_t n=0;
        p.cuts([&](U64,U64,U64){++n;});
        if(!n) return (ids?p.id_count:p.wire_bytes)-1;
        auto index=release_count(n,fraction);
        U64 end=0;
        p.cuts([&](U64,U64 bytes,U64 actions){if(index && !--index) end=ids?actions:bytes;});
        return end;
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
            if(!name.empty() && fs::is_regular_file(root/name)) read_dictionary(root/name);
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
    const field::program::Publication& publish(const Entry& e,field::program::Sink sink,
                                                U64& size,const Vocab* use=nullptr) const {
        Mapping src(root/e.path);
        src.prefetch();
        size=src.bytes().size();
        if(!use && !book_bytes.empty()) use=&book;
        return field::program::encode({src.bytes(),use},sink).publication;
    }
    Reader open_tape(const Entry& e) const {
        if (e.storage.empty()) return Reader(root/"fields"/(e.path+".u16.zst"));
        return Reader(root/e.storage,e.offset,e.total,e.compressed);
    }
};

// Live and archived fields expose the same adjacent-action cursor.
// The live directory pins destination pages only. Neither the source
// mapping nor the producer's command graph follows it to the consumer.
class Window:public ActionCursor<Window> {
    std::optional<Reader> stream;
    std::optional<ActionViews> views;
    std::optional<IDTransducer> replay;
    ScopeCursor scope;
public:
    Window(ActionViews&& directory,U64 n,U64 size,U64 release):
            ActionCursor(n,size,release),views(std::move(directory)) {}
    Window(const Library& owner,const Entry& e,double fraction,const Vocab* override_book=nullptr):
            ActionCursor(0,e.source_bytes,0),scope{e.runs} {
        if(owner.originals) {
            auto& directory=views.emplace();
            const auto& p=owner.publish(e,{field::program::Sink::TrainingWindow,&directory},
                                       source_bytes,override_book);
            pairs=p.id_count-1;
            prompt=Entry::release(p,fraction,true);
        } else {
            stream.emplace(owner.open_tape(e));
            pairs=stream->left()-1;
            if(e.runs.empty()) replay.emplace(&owner.book,false);
            if(fraction>=0) prompt=e.cuts.empty()?pairs:e.cuts[release_count(e.cuts.size(),fraction)-1].ids;
        }
    }
    ActionViews* parts(){return views?&*views:nullptr;}
    void read(std::span<U16> ids,std::span<U16> scopes) {
        if(ids.empty()) return;
        if(views) {views->read(ids,scopes);return;}
        stream->read(ids);
        if(replay) replay->push_scoped(ids,scopes);
        else scope.read(scopes);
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
