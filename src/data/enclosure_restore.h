#pragma once
#include "enclosure_atoms.h"

namespace enclosure {
// This boundary runs after the generic receiver has finished. The inverse
// reads the layout from the message. An unseen declaration can still be
// decoded and re-emitted without installing a physical source renderer.
inline Bytes restore_source(const Parsed& doc) {
    if (!doc.field(3).empty()) throw invalid_argument("assemble partial publications first");
    if (doc.layout_size==2 && doc.layout(0)=="\1") {
        // Declared spans occur in prerequisite order. Undo the physical
        // permutation only here, after all sparse site identities exist.
        const U n=doc.chart.roots.size();
        auto& permutation=doc.layout(1);
        if (permutation.size()>8*n || (!permutation.empty() && !permutation.back()))
            throw invalid_argument("redundant permutation");
        std::vector<bool> used(n);
        Bytes result;
        size_t size=0;
        for (const auto& s:doc.chart.sections) size+=s.frontier.size;
        result.reserve(size);
        for (U pos=0;pos<n;++pos) {
            U i=pos;
            if (8*pos<permutation.size())
                i^=word(permutation,8*pos,std::min<U>(8,permutation.size()-8*pos));
            if (i>=n || used[i]) throw invalid_argument("invalid source permutation");
            used[i]=true;
            auto& p=doc.chart.roots[i];
            if (p.encoding!="octet" || p.axes.size()!=1 || p.instance!=i || p.axes[0].name!="byte")
                throw invalid_argument("expected an annotated byte span");
            U count=p.axes[0].last();
            auto start=result.size();
            result.resize(start+count);
            restore_into(*doc.column(i),reinterpret_cast<uint8_t*>(result.data()+start),count,0);
        }
        return result;
    }
    auto kind=doc.kind();
    if (kind=="chp") return chp_source(doc);
    if (kind=="jpeg") return jpeg_source(doc);
    if (kind=="mpeg") return mpeg_source(doc);
    if (kind=="image" || kind=="video" || kind=="wav" || kind=="pcm" || kind=="f32le")
        return spectral_source(doc);
    if (kind=="text" || kind=="bytes" || kind=="stack") {
        U n=word(doc.layout(0),0,8);
        if (kind!="stack") return n?doc.octets(0,n):Bytes{};
        U stride=word(doc.layout(1),0,4);
        if (!stride) throw invalid_argument("zero stack stride");
        Bytes out;
        for (U j=0;j<doc.chart.roots.size();++j) {
            U width=0;
            for (U k:doc.chart.slots[j]) width+=doc.chart.sections.at(k).frontier.size;
            if (!width || width>n-out.size()) throw invalid_argument("inconsistent stack extent");
            auto at=out.size();
            out.resize(at+width);
            auto* dst=reinterpret_cast<uint8_t*>(out.data()+at);
            auto rows=doc.chart.slots[j].size()==1 ? doc.column(j):doc.plane(j).scatter(doc.columns(j));
            restore_into(*rows,dst,width,stride);
            if (at) {
                if (width>stride || at<stride) throw invalid_argument("invalid partial snapshot");
                for (U k=0;k<width;++k) dst[k]^=out[at-stride+k];
            }
        }
        if (out.size()!=n) throw invalid_argument("incomplete stack");
        return out;
    }
    throw invalid_argument("no physical inverse for this declaration");
}
} // namespace enclosure
