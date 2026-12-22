#pragma once
#include "enclosure_declaration.h"
#include "ccc_training.h"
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
struct Member {
    Bytes name,hash;
    U offset=0,size=0,width=0,height=0,frames=0,fps=0,rate=0;
    std::vector<Span> spans;
    Bytes permutation;

    void chart(const std::filesystem::path& file) {
        std::ifstream input(file);
        Bytes line;
        while (std::getline(input,line)) {
            auto v=split(line);
            Span s{Bytes(v.at(0)),natural(v.at(1)),natural(v.at(2))};
            for (size_t j=3;j<v.size();++j) s.parents.push_back(natural(v[j]));
            spans.push_back(std::move(s));
        }
        Index ids(spans.size());
        std::iota(ids.begin(),ids.end(),0);
        std::sort(ids.begin(),ids.end(),[&](U i,U j){return spans[i].first<spans[j].first;});
        U p=0;
        for (size_t j=0;j<ids.size();++j) {
            auto& s=spans[ids[j]];
            if (s.first!=p || s.stop<=p) throw std::invalid_argument("spans must partition the file");
            p=s.stop;
            permutation+=enclosure::le(ids[j]^j,8);
        }
        if (p!=size) throw std::invalid_argument("incomplete bitcode chart "+file.string());
        while (!permutation.empty() && !permutation.back()) permutation.pop_back();
    }
    Parsed parse(View kind,View src,const Storage& pin) const {
        using namespace enclosure;
        if (kind=="text") {
            Parsed doc(kind,{le(size,8)},{Product::octets("text",size,0,{},"site")});
            doc.assign(0,byte_source(octet_view(src),0,pin));
            return doc;
        }
        if (kind=="llvm-bc") {
            std::vector<Product> roots;
            roots.reserve(spans.size());
            for (auto& s:spans)
                roots.push_back(Product::octets(s.name,s.stop-s.first,roots.size(),s.parents));
            Parsed doc(kind,{"\1",permutation},std::move(roots));
            for (U i=0;i<spans.size();++i) {
                const auto& s=spans[i];
                doc.assign(i,byte_source(octet_view(src.substr(s.first,s.stop-s.first)),0,pin));
            }
            return doc;
        }
        if (kind=="jpeg") return jpeg_publication(src);
        if (kind=="mpeg") return mpeg_publication(src);
        if (kind=="wav") return wave_publication(src);
        if (kind=="image" || kind=="video" || kind=="motion")
            return video_publication(src,width,height,kind=="image"?1:frames,rate,fps,kind=="motion");
        throw std::invalid_argument("undeclared source kind");
    }
};

struct Catalog {
    Bytes kind;
    std::vector<Member> items;
    size_t largest=0;
    explicit Catalog(const FileSet& source):kind(source.kind) {
        auto path=std::filesystem::path(source.manifest);
        std::ifstream in(path);
        std::string head,line;
        if (!std::getline(in,head)) throw std::runtime_error("missing manifest "+path.string());
        auto names=split(head);
        U offset=0;
        while (std::getline(in,line)) {
            auto values=split(line);
            auto get=[&](View key)->View {
                auto at=std::find(names.begin(),names.end(),key);
                return at==names.end()?View{}:values.at(at-names.begin());
            };
            auto number=[&](View key) {auto s=get(key);return s.empty()?U(0):natural(s);};
            Member item;
            item.name=get("file");
            item.hash=get("source_sha256");
            item.offset=get("physical_offset").empty()?offset:number("physical_offset");
            item.size=number("physical_bytes");
            item.width=number("width");
            item.height=number("height");
            item.frames=number("frames");
            item.fps=number("fps");
            item.rate=number("rate");
            if (!get("chart").empty()) item.chart(path.parent_path()/get("chart"));
            offset=item.offset+item.size;
            largest=std::max<size_t>(largest,item.size);
            items.push_back(std::move(item));
        }
    }
};

// A deterministic counter per observation. Sampling does not consume a
// shared RNG, so completion order has no bearing on the requested window.
inline U random_word(U x) {
    x+=0x9e3779b97f4a7c15ULL;
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
} // namespace ccc
