#ifndef HS_ARCHIVE_COUNTS_H
#define HS_ARCHIVE_COUNTS_H
#include "clodtok.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string_view>

// Aggregate positions and distinct types with the same predicate. Calling
// this on text is a semantic choice. Binary f5 and f6 are ordinary bytes.
namespace hs {
using namespace cca;
using Bytes = std::span<const U8>;
using Buffer = std::vector<U8>;
namespace fs = std::filesystem;

inline Buffer read(const fs::path& name) {
  Buffer data(fs::file_size(name));
  std::ifstream file(name,std::ios::binary);
  file.exceptions(std::ios::badbit|std::ios::failbit);
  file.read(reinterpret_cast<char*>(data.data()),data.size());
  return data;
}
template<class F> void fields(Bytes data, F visit) {
  size_t lo=0;
  for (size_t i=0; i<data.size(); ++i) if (!data[i]) {
    visit(data.subspan(lo,i-lo));
    lo=i+1;
  }
  if (lo!=data.size()) throw std::runtime_error("incomplete text field");
}
struct Counts {
  U64 n=0, octets=0, multi=0, bow=0, eow=0, both=0, shift=0, caps=0;
  U64 bow_alone=0, eow_alone=0, boundary_content=0, marker_content=0, markers_only=0;
  U64 merged_markers=0, crossing=0, b_count=0, e_count=0, markup=0, markup_content=0;
  U64 markup_merged=0,markup_with_land=0;

  void add(Bytes w, U64 count=1, bool tags=false,bool marks=true) {
    bool b=false,e=false,s=false,c=false,payload=false,after=false,cross=false,tag=false;
    for (U8 x : w) {
      if (marks && x==kLandBow) { b=true; cross|=after; b_count+=count; }
      else if (marks && x==kLandEow) { e=after=true; e_count+=count; }
      else if (marks && x==kLandShift) s=true;
      else if (marks && x==kLandCaps) c=true;
      else if (tags && x>=0xfa) tag=true;
      else payload=true;
    }
    const bool mark=b||e||s||c;
    n+=count;
    octets+=count*w.size();
    multi+=count*(w.size()>1);
    bow+=count*b; eow+=count*e; both+=count*(b&&e);
    shift+=count*s; caps+=count*c;
    bow_alone+=count*(b&&w.size()==1);
    eow_alone+=count*(e&&w.size()==1);
    boundary_content+=count*((b||e)&&payload);
    marker_content+=count*(mark&&payload);
    markers_only+=count*(mark&&!payload&&!tag);
    merged_markers+=count*(mark&&w.size()>1);
    crossing+=count*cross;
    markup+=count*tag;
    markup_content+=count*(tag&&payload);
    markup_merged+=count*(tag&&w.size()>1);
    markup_with_land+=count*(tag&&mark);
  }
  static void header(std::ostream& o) {
    o<<"book\tview\tunit\tn\texpansion_bytes\tmultibyte\tbow\teow\tboth\tshift\tcaps"
        "\tbow_alone\teow_alone\tboundary_content\tmarker_content\tmarkers_only"
        "\tmerged_markers\teow_before_bow\tbow_occurrences\teow_occurrences\tmarkup\tmarkup_content\tmarkup_merged\tmarkup_with_land\n";
  }
  void print(std::ostream& o, std::string_view name, std::string_view view, std::string_view unit) const {
    o<<name<<'\t'<<view<<'\t'<<unit;
    for (auto x : {n,octets,multi,bow,eow,both,shift,caps,bow_alone,eow_alone,
                   boundary_content,marker_content,markers_only,merged_markers,crossing,
                   b_count,e_count,markup,markup_content,markup_merged,markup_with_land}) o<<'\t'<<x;
    o<<'\n';
  }
};
} // namespace hs
#endif // HS_ARCHIVE_COUNTS_H

#if defined(HS_ARCHIVE_TAPE) && !defined(HS_ARCHIVE_TAPE_H)
#define HS_ARCHIVE_TAPE_H
#include "cca/field_tape.h"
#include <algorithm>
#include <map>
#include <set>
#include <sstream>

namespace hs {
using cca::tape::IDs;
using cca::tape::recover;
using cca::tape::little_endian;

// The same comparison consumes original fields and archived observations.
// Read an independent action stream at exactly the window cursor's cuts.
struct WindowMetric {
    U64 ids=0,run_bytes=0,reads=0,active=0,x=0,y=0,scope=0,mask=0,cut=0,wire=0;
    U64 prefix=0,last=0;
    template<class Read> void observe(tape::Window& w,const Vocab& book,U64 capacity,
                                      tape::Cut boundary,U64 bytes,Read read) {
        ids=w.pairs+1;
        prefix=ids;
        auto& a=tiles::Team::local().resume().temporary;
        auto mark=a.mark();
        capacity=std::min(w.pairs,capacity);
        auto* inputs=a.array<U16>(capacity);
        auto* targets=a.array<U16>(capacity);
        auto* keys=a.array<U16>(capacity);
        auto* reference=a.array<U16>(capacity+1);
        auto* weights=a.array<float>(capacity);
        U16 current=0;
        read(std::span<U16>(&current,1));
        IDTransducer replay(&book,false);
        for(U64 pos=0;pos<w.pairs;) {
            auto n=std::min(capacity,w.pairs-pos);
            w.copy({inputs,n},{targets,n},{keys,n},{weights,n});
            reference[0]=current;
            read(std::span<U16>(reference+1,n));
            ++reads;
            // The cut belongs to a prefix of the source, even when it
            // falls strictly inside a training window.
            auto compare=[&](U64 start,U64 length) {
                replay.push_spans({reference+start,length},
                    [&](size_t i,size_t count,U16 key,U64,bool) {
                        for(auto k=start+i;k<start+i+count;++k) scope+=keys[k]!=key;
                    });
            };
            if(pos<boundary.ids && boundary.ids<=pos+n) {
                auto count=boundary.ids-pos;
                compare(0,count);
                cut+=replay.wire_size()!=boundary.wire;
                compare(count,n-count);
            } else compare(0,n);
            for(U64 i=0;i<n;++i) {
                if(inputs[i]!=reference[i]) {++x;prefix=std::min(prefix,pos+i);}
                y+=targets[i]!=reference[i+1];
                mask+=weights[i]!=float(pos+i+1>=boundary.ids);
                active+=weights[i]!=0;
            }
            current=reference[n];
            pos+=n;
            if(pos==w.pairs && targets[n-1]!=current) {last=1;prefix=std::min(prefix,pos);}
        }
        replay.push_id(current);
        wire+=replay.wire_size()!=bytes;
        a.restore(mark);
    }
};

inline int present(IDs ids,const Vocab& v,std::string_view request) {
    if (request=="wire") {
        auto f=detokenize_ids(ids,v,false);
        std::cout.write(reinterpret_cast<const char*>(f.wire.data()),f.wire.size());
    } else {
        if (request=="scopes") replay_scopes(ids,ids,v);
        little_endian(ids);
        std::cout.write(reinterpret_cast<const char*>(ids.data()),ids.size()*sizeof(U16));
    }
    return 0;
}

// Join existing action tapes. Only the parser declares group and parent.
// The scope index is a cache of pre-action observations, never a model input
// describing the length of a run. No record, clock or wire is rewritten.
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
            tx.push_spans(std::span(saved).first(n),[&](U64 i,U64 length,U16 scope,U64 at,bool values) {
                scopes(length,scope);
                if(!cut && values) {cut=lo+i;end=at;}
            });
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
#endif // HS_ARCHIVE_TAPE && HS_ARCHIVE_TAPE_H
