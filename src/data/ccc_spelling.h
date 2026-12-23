#pragma once
#include "ccc_catalog.h"
#include "piece_engine.h"

namespace ccc {
namespace {
std::unique_ptr<Pieces> dictionary(const Bytes& path) {
    if (path=="-") {
        std::vector<Bytes> atoms;
        for (Id j=0;j<256;++j) atoms.emplace_back(1,char(j));
        return std::make_unique<Pieces>(std::move(atoms),std::vector<double>(256),false);
    }
    std::ifstream file(path,std::ios::binary);
    auto read=[&](auto& v) {file.read((char*)&v,sizeof(v));};
    std::array<char,4> magic;
    uint8_t method;
    Id n;
    read(magic);read(method);read(n);
    if (!file || View(magic.data(),4)!="CCV1" || (method!=1 && method!=2) || n>65536)
        throw std::invalid_argument("expected CCV1 PathPiece-L or MinGram with short IDs");
    std::vector<Bytes> words(n);
    std::vector<double> scores(n);
    for (Id j=0;j<n;++j) {
        Id len=0;
        read(len);
        read(scores[j]);
        words[j].resize(len);
        if (!file.read(words[j].data(),len)) throw std::invalid_argument("short CCV1");
    }
    if (file.peek()!=EOF) throw std::invalid_argument("trailing CCV1");
    return std::make_unique<Pieces>(std::move(words),std::move(scores),method==1);
}

// Both native paths use these same literal and dictionary cuts. The
// observer sees runs in token space, with no dependence on a later ID.
std::pair<size_t,size_t> place(const Spelling& jobs,const enclosure::Session& stream,
                               const Parsed& doc,Tape& tape,bool keep) {
    const auto length=jobs.total/sizeof(Word);
    tape.ids.resize(keep?length:0);
    tape.runs.clear();
    size_t controls=0,motion=0,at=0;
    for (auto& job:jobs.jobs) {
        const auto stop=at+job.size();
        if (keep) job.write<Word>(reinterpret_cast<char*>(tape.ids.data()));
        if (job.controls) {
            controls+=stop-at;
            auto mid=std::clamp<size_t>(stream.meta_end,at,stop);
            const auto end=stream.stages.empty()?stop:std::clamp<size_t>(stream.stages[0][2],at,stop);
            tape.mark(mid,0);
            tape.mark(end,1);
            tape.mark(stop,2);
        } else {
            const auto& section=doc.section(job.owner);
            bool moving=doc.chart.roots[section.root].family=="M";
            tape.mark(stop,section.scope,moving);
            if (moving) motion+=stop-at;
        }
        at=stop;
    }
    return {controls,motion};
}
} // namespace
} // namespace ccc
