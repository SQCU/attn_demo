// Two source declarations for existing PC01 archives. The wire receives
// ordinary products. No capture ABI is needed by the reader.
#include "ccc_files.h"
#include <iostream>
#include <sstream>

namespace fs=std::filesystem;
namespace {
using namespace ccc;
Bytes activation_links(const Member& member,View bytes) {
    // LIVE_CAPTURE records Frame through ready, with no tail padding.
    // A root carries NONE and children name an earlier activation.
    constexpr U width=30,parent=12;
    if (!member.stride || member.stride%width || bytes.empty() || bytes.size()%member.stride)
        throw std::invalid_argument("incomplete PC01 snapshot");
    U activations=member.stride/width;
    Index links;
    Bytes source;
    for (U i=0;i<bytes.size();i+=member.stride) {
        for (U j=0;j<activations;++j) {
            U p=enclosure::word(bytes,i+j*width+parent,4);
            U tag=p==UINT32_MAX?0:p+1;
            if (!i) {
                if (tag>j) throw std::invalid_argument("non-prior debugger frame");
                links.push_back(tag);
                if (j) source+=',';
                source+=std::to_string(tag);
            } else if (links[j]!=tag) {
                throw std::invalid_argument("publish a new layout at the change of stack shape");
            }
        }
    }
    return source;
}

Bytes bitcode(const Member& member,const enclosure::Declaration& decl,const fs::path& dir,U index) {
    // Ask the same product law for frontiers. Make this a source order
    // and remap every earlier dependency. Physical offsets are untouched.
    Index ordinal(member.spans.size());
    for (U i=0;i<decl.sections.size();++i) ordinal[decl.sections[i].root]=i;
    Bytes name=std::to_string(index)+".tsv";
    std::ofstream out(dir/name);
    for (const auto& s:decl.sections) {
        const auto& span=member.spans[s.root];
        out<<span.name<<'\t'<<span.first<<'\t'<<span.stop;
        for (auto p:span.parents) out<<'\t'<<ordinal.at(p);
        out<<'\n';
    }
    if (!out.flush()) throw std::runtime_error("short chart");
    return name;
}
} // namespace

int main(int argc,char** argv) try {
    if (argc!=6) throw std::invalid_argument("ccc_charts stack|llvm-bc INDEX BYTES OUT LANES");
    bool debug=ccc::View(argv[1])=="stack";
    if (!debug && ccc::View(argv[1])!="llvm-bc") throw std::invalid_argument("unrecognized archive");
    ccc::files::Ranges raw(argv[2],argv[3]);
    fs::path dir=argv[4];
    fs::create_directories(dir);
    std::vector<ccc::Bytes> rows(raw.size()),details(raw.size());
    ccc::files::visit(ccc::natural(argv[5]),raw.size(),[&](size_t i) {
        const auto& m=raw.index.items[i];
        std::ostringstream r,s;
        r<<m.name<<'\t'<<m.offset<<'\t'<<m.size<<'\t'<<m.hash<<'\t'<<m.stride<<'\t';
        s<<i<<'\t';
        if (debug) {
            auto links=activation_links(m,raw[i]);
            r<<links;
            s<<m.size/m.stride<<'\t'<<m.stride/30<<'\t'<<links;
        } else {
            auto chart=enclosure::Declaration(m.span_roots());
            r<<bitcode(m,chart,dir,i);
            ccc::U moved=0,cross=0,dependencies=0;
            for (ccc::U j=0;j<chart.sections.size();++j) {
                auto k=chart.sections[j].root;
                dependencies+=m.spans[k].parents.size();
                if (j!=k) {
                    ++moved;
                    cross+=m.spans[k].stop-m.spans[k].first;
                }
            }
            s<<m.spans.size()<<'\t'<<dependencies<<'\t'<<moved<<'\t'<<cross;
        }
        rows[i]=r.str();
        details[i]=s.str();
    });
    std::ofstream index(dir/"sources.tsv");
    index<<"file\tphysical_offset\tphysical_bytes\tsource_sha256\tstride\t"
         <<(debug?"activation_parents":"chart")<<'\n';
    std::cout<<"ordinal\t"<<(debug?"snapshots\tactivations\tparent_links":
                                    "spans\tprerequisites\tmoved\tmoved_bytes")<<'\n';
    for (size_t i=0;i<raw.size();++i) {
        index<<rows[i]<<'\n';
        std::cout<<details[i]<<'\n';
    }
    if (!index.flush() || !std::cout.flush()) throw std::runtime_error("short declaration");
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
