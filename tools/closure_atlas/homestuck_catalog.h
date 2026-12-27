// Join existing action tapes. Only the parser declares group and parent.
// The scope index is a cache of pre-action observations, never a model input
// describing the length of a run. No record, clock or wire is rewritten.
#pragma once
#include "homestuck_tape.h"
#include <algorithm>
#include <map>
#include <set>
#include <sstream>

namespace hs {
struct ActionRow {
    std::string path,parent,group,observation,storage;
    bool packed=false;
    U64 source=0,offset=0,count=0,wire=0;
    std::vector<tape::Cut> cuts;
    Buffer runs;
    U64 changes=0;
    U64 pending=0;
    U16 key=0;
    void flush() {
        if(!pending) return;
        append_varint(pending,runs);
        runs.push_back(U8(key));runs.push_back(U8(key>>8));
        ++changes;pending=0;
    }
    void scopes(U64 n,U16 value) {
        if(key!=value) flush();
        key=value;pending+=n;
    }
    void observe(const fs::path& dir,const Vocab& book) {
        tape::Reader input(dir/storage,offset,packed?UINT64_MAX:count,packed);
        count=input.left();
        IDs saved(std::min<U64>(count,ZSTD_DStreamOutSize()/sizeof(U16)));
        IDTransducer tx(&book,false);
        // Byte trees hand off after support and before the first value.
        // A field uses its actual joint stage boundaries.
        U64 cut=0,end=0;
        for (U64 lo=0;lo<count;) {
            const auto n=std::min<U64>(saved.size(),count-lo);
            input.read(std::span(saved).first(n));
            for (U64 i=0;i<n;++i) {
                const auto scope=tx.current_scope_u16();
                scopes(1,scope);
                if (!cut && tx.awaiting_values()) {cut=lo+i;end=tx.wire_size();}
                tx.push_id(saved[i]);
            }
            lo+=n;
        }
        flush();
        const auto forest=std::move(tx).finish();
        if (!forest.is_strict_valid() || (!packed && wire!=forest.wire.size()))
            throw std::runtime_error("incomplete archived observation "+path);
        wire=forest.wire.size();
        if (cuts.empty()) {
            if (packed || !cut) {cut=count-1;end=wire-1;}
            cuts.push_back({0,end,cut});
        }
    }
};

inline std::vector<std::string> cells(const std::string& line, char delimiter='\t') {
    std::vector<std::string> a;
    std::istringstream in(line);
    for (std::string x;std::getline(in,x,delimiter);) a.push_back(std::move(x));
    return a;
}
struct ActionIndex {
    std::ofstream index,runs;
    U64 offset=0;
    ActionIndex(const fs::path& root):
        index(root/"actions.tsv.new"),runs(root/"actions.runs.new",std::ios::binary) {
        index.exceptions(std::ios::badbit|std::ios::failbit);
        runs.exceptions(std::ios::badbit|std::ios::failbit);
        index<<"path\tparent\tmodality\tobservation\tbytes\tstorage\tzstd\tid_offset\tids\twire_bytes\trun_offset\trun_bytes\truns\tstage_wire_id_prefixes\n";
    }
    void append(const ActionRow& e) {
        index<<e.path<<'\t'<<e.parent<<'\t'<<e.group<<'\t'<<e.observation<<'\t'
             <<e.source<<'\t'<<e.storage<<'\t'<<e.packed<<'\t'
             <<e.offset<<'\t'<<e.count<<'\t'<<e.wire<<'\t'<<offset<<'\t'<<e.runs.size()<<'\t'<<e.changes<<'\t';
        for (auto& cut:e.cuts) index<<cut.stage<<'/'<<cut.wire<<'/'<<cut.ids<<',';
        index<<'\n';
        runs.write(reinterpret_cast<const char*>(e.runs.data()),e.runs.size());
        offset+=e.runs.size();
    }
    void publish(const fs::path& root) {
        runs.close();
        index.close();
        // Readers may still map the previous runs. Leave its inode intact.
        fs::rename(root/"actions.runs.new",root/"actions.runs");
        fs::rename(root/"actions.tsv.new",root/"actions.tsv");
    }
};
inline void catalog(const fs::path& root,const fs::path& declarations,const Vocab& book) {
    using Provenance=std::pair<std::string,std::string>;
    std::map<std::string,Provenance> groups;
    for (auto part:{"originals","flash","live","music","music/packets"}) {
        std::ifstream in(declarations/part/"works.tsv");
        for (std::string line;std::getline(in,line);) {
            auto row=cells(line);
            auto name=row.at(3)=="packets" ? "views/packets/"+row[0]+".pk01" : row[0];
            groups.emplace(name,Provenance{row.at(6),row.at(7)});
        }
    }
    std::vector<ActionRow> rows;
    auto add=[&](const fs::path& file,bool text) {
        std::ifstream in(root/file);
        std::string line;
        std::getline(in,line);
        while (std::getline(in,line)) {
            const auto a=cells(line);
            auto& e=rows.emplace_back();
            if (text) {
                e.parent="page/"+a[0];
                e.path=e.parent+"/"+a[1];
                e.group="text";
                e.observation="markup";
            } else {
                e.path=a[0];
                e.observation=a[2];
                std::tie(e.group,e.parent)=groups.at(e.path);
            }
            e.storage=(file.parent_path()/(file.stem().string()+".ccctok-clodtok.u16")).string();
            e.source=std::stoull(a.at(text?2:6));
            e.offset=std::stoull(a.at(text?6:9));
            e.count=std::stoull(a.at(text?7:10));
            e.wire=std::stoull(a.at(text?8:11));
        }
    };
    for (auto& item:fs::directory_iterator(root/"media"))
        if (item.path().extension()==".tsv") add(item.path().lexically_relative(root),false);
    if (fs::exists(root/"text/markup.tsv")) add("text/markup.tsv",true);
    tape::Library library(root);
    for (const auto& field:library.rows) {
        auto& e=rows.emplace_back();
        e.path="fields/"+field.path;
        e.packed=true;
        e.observation="field";
        e.parent=field.path;
        e.group=groups.at(e.parent).first;
        e.source=field.source_bytes;
        e.storage=e.path+".u16.zst";
        e.cuts=field.cuts;
    }
    std::sort(rows.begin(),rows.end(),[](auto& a,auto& b){return a.path<b.path;});
    tiles::Requests(tiles::hardware().workers).map(rows.size(),[&](size_t j) {
        rows[j].observe(root,book);
    });
    ActionIndex index(root);
    for (const auto& e:rows) index.append(e);
    index.publish(root);
    std::cerr<<rows.size()<<" complete observations, "<<index.offset<<" bytes of scope runs\n";
}

// Compare the actual window cursor with a sequential replay of the saved
// actions. The final action of a document has no successor in that document.
inline void windows(const fs::path& root,const fs::path& report,U64 capacity) {
    tape::Source source(root.string(),"clodtok-768.ccv",10,"",(root/"actions.tsv").string());
    std::vector<WindowMetric> measured(source.rows.size());
    tiles::Requests(tiles::hardware().workers).map(source.rows.size(),[&](size_t j) {
        const auto& e=source.rows[j];
        auto& m=measured[j];
        const auto cut=e.cuts[release_count(e.cuts.size(),0.5)-1];
        m.run_bytes=e.runs.size();
        tape::Window w(source,e,0.5);
        auto reader=source.open_tape(e);
        m.observe(w,source.book,capacity,cut,e.wire,[&](auto dst){reader.read(dst);});
    });
    std::ofstream out(report);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out<<"modality\tsplit\tcapacity\tobservations\tparents\tids\tnext_pairs\twindow_reads\t"
          "scope_bytes\treply_targets\tinput_diffs\ttarget_diffs\tscope_diffs\tmask_diffs\tcut_diffs\twire_diffs\n";
    for (U64 holdout=0;holdout<2;++holdout) {
        for (const auto& [name,g]:source.groups[holdout]) {
            std::set<std::string_view> parents;
            WindowMetric m;
            for (size_t i:g) {
                parents.insert(source.rows[i].parent);
                const auto& a=measured[i];
                m.ids+=a.ids; m.run_bytes+=a.run_bytes; m.reads+=a.reads; m.active+=a.active;
                m.x+=a.x; m.y+=a.y; m.scope+=a.scope; m.mask+=a.mask; m.cut+=a.cut; m.wire+=a.wire;
            }
            out<<(name.empty()?"all":name)<<'\t'<<(holdout?"holdout":"train")<<'\t'<<capacity
               <<'\t'<<g.size()<<'\t'<<parents.size()<<'\t'<<m.ids<<'\t'<<m.ids-g.size()<<'\t'
               <<m.reads<<'\t'<<m.run_bytes<<'\t'<<m.active<<'\t'<<m.x<<'\t'<<m.y<<'\t'<<m.scope
               <<'\t'<<m.mask<<'\t'<<m.cut<<'\t'<<m.wire<<'\n';
        }
    }
    out.close();
}
} // namespace hs
