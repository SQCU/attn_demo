#pragma once
#include "enclosure_atoms.h"
#include "ccc_reader.h"
#include <filesystem>
#include <fstream>
#include <charconv>

namespace ccc {
using enclosure::View;
using enclosure::Bytes;
using enclosure::Index;
using enclosure::U;
using enclosure::Product;
using enclosure::Parsed;
using enclosure::Storage;

inline std::vector<View> split(View line) {
    std::vector<View> values;
    while (true) {
        size_t j=line.find('\t');
        values.push_back(line.substr(0,j));
        if (j==View::npos) return values;
        line.remove_prefix(j+1);
    }
}
inline U natural(View s) {
    U n;
    auto [end,err]=std::from_chars(s.begin(),s.end(),n);
    if (err!=std::errc{} || end!=s.end()) throw std::invalid_argument("expected decimal natural");
    return n;
}
struct Span {
    Bytes name;
    U first,stop;
    Index parents;
};
// Optional acceleration for a sealed, ordinary ID publication. The
// transport index for the inverse never needs any of these fields.
struct Publication {
    Bytes ids_hash,label;
    U set,ordinal,expanded,controls,motion=0;
    std::vector<Tape::Run> runs;
    void read(View encoded,U size) {
        U prior=0;
        while (!encoded.empty()) {
            auto end=encoded.find(',');
            auto entry=encoded.substr(0,end);
            auto sep=entry.find('/');
            if (sep==View::npos) throw std::invalid_argument("expected stop/scope");
            U stop=natural(entry.substr(0,sep)),tag=natural(entry.substr(sep+1));
            if (stop<=prior || stop>size || tag>2*U(UINT16_MAX)+1)
                throw std::invalid_argument("invalid scope interval");
            runs.push_back({stop,Word(tag/2),bool(tag%2)});
            if (tag%2) motion+=stop-prior;
            prior=stop;
            if (end==View::npos) break;
            encoded.remove_prefix(end+1);
        }
        if (prior!=size || !size) throw std::invalid_argument("incomplete scope index");
    }
};
struct Member {
    Bytes name,hash,source_kind,split_name;
    std::unique_ptr<Publication> publication;
    size_t set=0,ordinal=0;
    U offset=0,size=0,width=0,height=0,frames=0,fps=0,fps_den=1,rate=0,stride=0,channels=0,bits=0,temporal=0,law=0;
    std::vector<Span> spans;
    Bytes permutation;
    Index parents;

    // The capture adapter supplies one plus each parent index, or
    // zero for an outer activation. Its order groups equal depths.
    void activations(View links) {
        parents.clear();
        while (!links.empty()) {
            auto stop=links.find(',');
            parents.push_back(natural(links.substr(0,stop)));
            if (stop==View::npos) break;
            links.remove_prefix(stop+1);
        }
    }
    enclosure::Axis activation_axis() const {
        Index depths,ends;
        for (U j=0;j<parents.size();++j) {
            U p=parents[j];
            if (p>j) throw std::invalid_argument("non-prior activation");
            U d=p?depths[p-1]+1:0;
            if (d+1<ends.size()) throw std::invalid_argument("unordered activation layers");
            if (d==ends.size()) ends.push_back(j+1);
            else ends.back()=j+1;
            depths.push_back(d);
        }
        return {"activation",std::move(ends),"linked",0,0,parents};
    }
    std::vector<Product> span_roots() const {
        std::vector<Product> roots;
        roots.reserve(spans.size());
        for (auto& s:spans)
            roots.push_back(Product::octets(s.name,s.stop-s.first,roots.size(),s.parents));
        return roots;
    }
    void chart(const std::filesystem::path& file) {
        std::ifstream input(file);
        Bytes line;
        while (std::getline(input,line)) {
            auto v=split(line);
            Span s{Bytes(v.at(0)),natural(v.at(1)),natural(v.at(2))};
            for (size_t j=3;j<v.size();++j) s.parents.push_back(natural(v[j]));
            spans.push_back(std::move(s));
        }
        bind_spans();
    }
    void bind_spans() {
        permutation.clear();
        Index ids(spans.size());
        std::iota(ids.begin(),ids.end(),0);
        std::sort(ids.begin(),ids.end(),[&](U i,U j){return spans[i].first<spans[j].first;});
        U p=0;
        for (size_t j=0;j<ids.size();++j) {
            auto& s=spans[ids[j]];
            if (s.first!=p || s.stop<=p) throw std::invalid_argument("spans must partition the file");
            for (auto parent:s.parents) if (parent>=ids[j]) throw std::invalid_argument("non-prior span prerequisite");
            p=s.stop;
            permutation+=enclosure::le(ids[j]^j,8);
        }
        if (p!=size) throw std::invalid_argument("incomplete span chart "+name);
        while (!permutation.empty() && !permutation.back()) permutation.pop_back();
    }
    Parsed parse(View src,const Storage& pin) const {
        using namespace enclosure;
        const View kind(source_kind);
        if (size!=src.size()) throw invalid_argument("source extent");
        if (kind=="text" || kind=="bytes") {
            if (!size) return Parsed(kind,{le(0,8)},{});
            Parsed doc(kind,{le(size,8)},{Product::octets(Bytes(kind),size,0,{},"site")});
            doc.assign(0,byte_source(octet_view(src),0,pin));
            return doc;
        }
        if (kind=="stack") {
            if (!stride || stride>UINT32_MAX) throw invalid_argument("supply the snapshot stride");
            U count=size/stride,tail=size%stride;
            std::vector<Product> roots;
            auto add=[&](U first,U stop,U width) {
                Axes axes{{"snapshot",{count+bool(tail)},"chain",first,stop},
                          {"byte",{stride},"fixed",0,width}};
                roots.push_back({"stack",std::move(axes),1,{"xor"},127,128,1,0,{},"octet"});
            };
            if (!parents.empty()) {
                if (!count || tail || stride%parents.size())
                    throw invalid_argument("incomplete activation layout");
                Axes axes{{"snapshot",{count},"chain"},activation_axis(),
                          Axis::fixed("byte",stride/parents.size())};
                roots.push_back({"stack",std::move(axes),1,{"xor"},127,128,1,0,{},"octet"});
            } else if (count) add(0,count,stride);
            if (tail) add(count,count+1,tail);
            Parsed doc(kind,{le(size,8),le(stride,4)},std::move(roots));
            auto all=byte_source(octet_view(src),stride,pin);
            if (!tail && count && parents.empty()) doc.assign(0,all);
            else for (U i=0;i<doc.chart.roots.size();++i) doc.assign(i,doc.plane(i).gather(all));
            return doc;
        }
        if (kind=="llvm-bc" || !spans.empty()) {
            if (spans.empty() && size) throw invalid_argument("need a source span partition");
            Parsed doc(kind,{"\1",permutation},span_roots());
            for (U i=0;i<spans.size();++i) {
                const auto& s=spans[i];
                doc.assign(i,byte_source(octet_view(src.substr(s.first,s.stop-s.first)),0,pin));
            }
            return doc;
        }
        if (kind=="chp") return chp_publication(src,temporal,law);
        if (kind=="jpeg") return jpeg_publication(src);
        if (kind=="mpeg") return mpeg_publication(src);
        if (kind=="pcm" || kind=="f32le") return pcm_publication(src,channels,bits,rate,kind=="f32le");
        if (kind=="wav") return wave_publication(src);
        if (kind=="image" || kind=="video" || kind=="motion")
            return video_publication(src,width,height,kind=="image"?1:frames,rate,fps,kind=="motion",
                                     kind=="image" && bits?bits:8,fps_den);
        throw std::invalid_argument("undeclared source kind");
    }
};

// All acquisition metadata is compiled before issuing the first request.
// Views into a TSV row are valid only while that row is being consumed.
struct Columns {
    std::vector<View> names,values;
    View operator()(View key) const {
        auto at=std::find(names.begin(),names.end(),key);
        return at==names.end()?View{}:values.at(at-names.begin());
    }
    U number(View key,U absent=0) const {
        auto s=(*this)(key);
        return s.empty()?absent:natural(s);
    }
};
template<class F> void read_manifest(const std::filesystem::path& path,F consume) {
    std::ifstream in(path);
    Bytes head,line;
    if (!std::getline(in,head)) throw std::runtime_error("missing manifest "+path.string());
    Columns row{split(head)};
    while (std::getline(in,line)) {
        row.values=split(line);
        consume(row);
    }
    if (!in.eof()) throw std::runtime_error("incomplete manifest "+path.string());
}

struct Catalog {
    struct Blob {Bytes label,path;};
    std::vector<Blob> blobs;
    std::vector<Member> items;
    size_t largest=0;
    Bytes vocabulary;
    void add(View label,View kind,const std::filesystem::path& path,const std::filesystem::path& blob) {
        auto set=blobs.size(),start=items.size();
        blobs.push_back({Bytes(label),blob.string()});
        U offset=0;
        read_manifest(path,[&](const Columns& get) {
            Member item;
            item.set=set;
            item.ordinal=get.number("origin_ordinal",items.size()-start);
            item.name=get("file");
            View declared=get("source_kind");
            if (declared.empty()) declared=get("kind");
            item.source_kind=(kind=="declared" || kind=="-" || kind=="published")?declared:kind;
            item.split_name=get("split");
            item.hash=get("source_sha256");
            item.offset=get.number("physical_offset",offset);
            item.size=get.number("physical_bytes");
            item.width=get.number("width");
            item.height=get.number("height");
            item.frames=get.number("frames");
            item.fps=get.number("fps");
            item.fps_den=get.number("fps_den",1);
            item.rate=get.number("rate");
            item.temporal=get.number("temporal_rank");
            item.law=get.number("presentation_law");
            item.stride=get.number("stride");
            item.activations(get("activation_parents"));
            item.bits=get.number("bits");
            item.channels=get.number("channels");
            if (!get("chart").empty()) item.chart(path.parent_path()/get("chart"));
            offset=item.offset+item.size;
            if (kind=="published") {
                if (item.size%sizeof(Word) || item.offset%sizeof(Word))
                    throw std::invalid_argument("partial publication");
                if (vocabulary.empty()) vocabulary=get("vocabulary");
                if (vocabulary.empty() || vocabulary!=get("vocabulary"))
                    throw std::invalid_argument("mixed published dictionaries");
                auto& p=*(item.publication=std::make_unique<Publication>());
                p.set=get.number("set");
                p.ordinal=get.number("ordinal");
                p.label=get("label");
                p.expanded=get.number("wire");
                p.controls=get.number("controls");
                p.ids_hash=get("ids_sha256");
                p.read(get("scope_ends"),item.size/sizeof(Word));
            } else largest=std::max<size_t>(largest,item.size);
            items.push_back(std::move(item));
        });
    }
    explicit Catalog(const FileSet& source) {
        auto path=std::filesystem::path(source.manifest);
        if (source.kind!="collection") {
            add(source.kind,source.kind,path,source.source);
            return;
        }
        if (source.source!="-") throw std::invalid_argument("collection supplies its own blobs");
        auto base=path.parent_path();
        read_manifest(path,[&](const Columns& row) {
            if (row("label").empty() || row("kind").empty() || row("manifest").empty() ||
                row("blob").empty() || row("kind")=="collection")
                throw std::invalid_argument("expected label, kind, manifest and blob");
            add(row("label"),row("kind"),base/row("manifest"),base/row("blob"));
        });
        if (blobs.empty()) throw std::invalid_argument("empty collection");
    }
};
} // namespace ccc
