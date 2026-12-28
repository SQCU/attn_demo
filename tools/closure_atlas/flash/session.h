// An archive replay never opens pack/. Each scheduler observation is a
// complete, independently addressable release, parented to its original SWF.
#pragma once
#define HS_ARCHIVE_TAPE
#include "hs_archive.h"

namespace hs::flash {
constexpr auto book_name="clodtok-768.ccv";
inline Buffer recover(const tape::Library& source,const tape::Entry& row) {
    auto tree=tape::replay(source.open_tape(row),source.book);
    Buffer raw;
    if (!tree.restore_byte_tree(raw,row.source_bytes))
        throw std::runtime_error("Incomplete original "+row.path);
    return raw;
}

struct Archive:tape::Library {
    std::map<std::string,size_t> files;
    std::vector<std::string> movies;
    explicit Archive(const fs::path& dir):Library(dir,book_name,{},dir/"actions.tsv","original") {
        for (size_t i=0;i<rows.size();++i) {
            const auto& path=rows[i].path;
            files[path]=i;
            if (path.ends_with(".swf") || path.ends_with(".SWF")) movies.push_back(path);
        }
    }
    const tape::Entry& entry(const std::string& path) const {
        auto i=files.find(path);
        if (i==files.end()) throw std::runtime_error("No archived original for "+path);
        return rows.at(i->second);
    }
};

struct Tick {
    std::string control,links;
    U32 frame=0;
    Buffer avm;
    static constexpr U32 clock=fourcc('C','T','R','L'), shown=fourcc('F','R','A','M'),
                         events=fourcc('E','X','E','C'), assets=fourcc('L','O','A','D');
    Buffer tokenize(U64& size,Written& roles) const {
        Buffer raw(control.begin(),control.end());
        std::vector<ByteSpan> spans{{0,raw.size(),kNoParent,clock}};
        auto add=[&](U32 role,const auto& bytes) {
            auto lo=raw.size();
            raw.insert(raw.end(),bytes.begin(),bytes.end());
            spans.push_back({lo,raw.size(),0,role});
        };
        U8 visible[4];
        store_le32(visible,frame);
        add(shown,std::span(visible));
        if (!avm.empty()) add(events,avm);
        if (!links.empty()) add(assets,links);
        size=raw.size();
        return encode_spans(raw,spans,fourcc('T','I','C','K'),true,&roles);
    }
    static Tick read(const tape::Library& src,U64 n) {
        const auto& row=src.rows.at(n);
        auto f=tape::replay(src.open_tape(row),src.book);
        Buffer raw;
        if (!f.restore_byte_tree(raw,row.source_bytes)) throw std::runtime_error("Incomplete tick");
        Tick t;
        U64 offset=0;
        for (const auto& e:std::span(f.enclosures).subspan(1)) {
            if (e.meta_hi-e.meta_lo!=4 || e.extent>raw.size()-offset)
                throw std::runtime_error("Incomplete observation field");
            auto p=raw.data()+offset;
            switch (load_le32(f.wire.data()+e.meta_lo)) {
                case clock: t.control.assign((const char*)p,e.extent); break;
                case shown:
                    if (e.extent!=4) throw std::runtime_error("Incomplete stage frame");
                    t.frame=load_le32(p); break;
                case events: t.avm.assign(p,p+e.extent); break;
                case assets: t.links.assign((const char*)p,e.extent); break;
                default: throw std::runtime_error("Unknown observation field");
            }
            offset+=e.extent;
        }
        return t;
    }
};

struct Writer {
    fs::path dir;
    ActionIndex index;
    std::ofstream ids;
    const Archive& source;
    std::string movie;
    U64 offset=0,ticks=0,wire=0,bytes=0;
    Writer(const Archive& a,fs::path out,std::string path):
        dir(out),index(dir),ids(dir/"session.u16",std::ios::binary),source(a),movie(path) {
        ids.exceptions(std::ios::badbit|std::ios::failbit);
        fs::copy_file(a.root/book_name,dir/book_name);
        std::ofstream config(dir/"actions.toml");
        config.exceptions(std::ios::badbit|std::ios::failbit);
        config<<"title = \"Flash interaction\"\n[vocab]\nvocab_size = "<<a.book.size<<"\n"
               "[[sources]]\nname = \"flash\"\nkind = \"action_tapes\"\narchive_dir = \".\"\n"
               "index_tsv = \"actions.tsv\"\nmodalities = [\"runtime\"]\n";
    }
    void append(const Tick& tick) {
        ActionRow row{movie+"/tick/"+std::to_string(ticks),movie,"runtime","interaction","session.u16"};
        Written roles;
        const auto encoded=tick.tokenize(row.source,roles);
        row.wire=encoded.size();
        auto actions=encode_written(encoded,roles,source.book,[&](const auto& s,size_t lo,size_t,auto run) {
            if(s.kind==SPAN_VALUES && row.cuts.empty()) row.cuts.push_back({0,s.wire_lo,lo});
            scope_runs(s,encoded,run,roles.trace,source.book,s.text,
                [&](size_t n,U16 value){row.scopes(n,value);});
        });
        row.flush();
        if(row.cuts.empty()) row.cuts.push_back({0,row.wire-1,actions.size()-1});
        little_endian(actions);
        ids.write(reinterpret_cast<const char*>(actions.data()),actions.size()*2);
        row.offset=offset;
        row.count=actions.size();
        index.append(row);
        ++ticks;
        offset+=actions.size();wire+=row.wire;bytes+=row.source;
    }
    void finish() {
        ids.close();
        if (ticks) index.publish(dir);
    }
};

struct Comparison {
    U64 ticks=0,control=0,frame=0,avm=0,asset=0,first=0;
    void compare(const Tick& expected,const Tick& actual) {
        ++ticks;
        control+=expected.control!=actual.control;
        frame+=expected.frame!=actual.frame;
        avm+=expected.avm!=actual.avm;
        asset+=expected.links!=actual.links;
        if (!first && (frame || avm || asset)) first=ticks;
    }
};
} // namespace hs::flash
