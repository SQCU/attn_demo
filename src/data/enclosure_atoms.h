// CHP1 is an input table, not a replacement for an observed waveform or
// image. These are the two precision layers of AtomTable in enclosure_media.
#pragma once
#include "enclosure_declaration.h"

namespace enclosure {
struct AtomTable {
    static constexpr size_t header=20;
    U rank,channels,count,width;
    std::vector<Product> roots;
    Index columns;
    explicit AtomTable(View presentation,View h) {
        if (presentation.size()!=2 || h.size()!=header || h.substr(0,4)!="CHP1" ||
            !h[4] || !h[5] || h[6]!=8 || h[7])
            throw invalid_argument("expected a single-stage FSQ8 CHP1 table");
        rank=uint8_t(h[4]);
        channels=uint8_t(h[5]);
        count=word(h,8,4);
        if (uint8_t(presentation[0])>rank || uint8_t(presentation[1])>1 ||
            (presentation[0] && presentation[1])) throw invalid_argument("invalid CHP1 presentation");
        width=rank*(rank+3)+2*channels;
        if (!count) return;
        Axes axes{{"nibble",{1,2},"linked",0,0,{0,1}},Axis::fixed("slot",count)};
        const char* names[]={"center","log_scale","shear","frequency","quadratic_phase"};
        U sizes[]={rank,rank,rank*(rank-1)/2,rank,rank*(rank+1)/2};
        for (U i=0;i<5;++i) if (sizes[i]) {
            auto fields=axes;
            fields.push_back(Axis::fixed(names[i],sizes[i]));
            roots.push_back({"CHP",std::move(fields),1,{"parameter"},15,0,0,i});
            columns.push_back(sizes[i]);
        }
        roots.push_back({"CHP",std::move(axes),channels,{"real","imag"},15,0,0,5});
        columns.push_back(2*channels);
    }
    Index sizes() const {return {4*rank,4*width,4*width};}
    // The source keeps all fields of each slot together. The linked
    // nibble axis puts every high digit before any low digit on CL3.
    template<bool Read,class RowsIn> void transfer(const Declaration& chart,RowsIn& rows,
                                      const char* in,char* out) const {
        U base=0;
        for (U i=0;i<columns.size();++i) {
            U n=columns[i];
            for (auto j:chart.slots[i]) {
                const auto& s=chart.sections[j];
                U shift=s.local?0:4;
                if constexpr (Read) {
                    for (auto [k,v]:rows[j]->entries)
                        out[base+k/n*width+k%n]|=char(v<<shift);
                } else {
                    auto& values=rows[j]=std::make_shared<Relation>();
                    for (U a=0;a<count;++a) for (U b=0;b<n;++b) {
                        auto digit=(uint8_t(in[base+a*width+b])>>shift)&15;
                        if (digit) values->entries.emplace_back(a*n+b,digit);
                    }
                }
            }
            base+=n;
        }
    }
};

inline Parsed chp_publication(View src,U temporal,U law) {
    Headers layout{le(temporal,1)+le(law,1),Bytes(src.substr(0,AtomTable::header))};
    AtomTable table(layout[0],layout[1]);
    src.remove_prefix(AtomTable::header);
    Headers fields;
    for (U n:table.sizes()) {
        if (src.size()<n) throw invalid_argument("short CHP1 layout");
        fields.emplace_back(src.substr(0,n));
        src.remove_prefix(n);
    }
    if (src.size()!=table.width*table.count) throw invalid_argument("invalid CHP1 table size");
    Parsed doc("chp",std::move(layout),std::move(table.roots),std::move(fields));
    table.transfer<false>(doc.chart,doc.body,src.data(),nullptr);
    return doc;
}
inline Bytes chp_source(const Parsed& doc) {
    AtomTable table(doc.layout(0),doc.layout(1));
    if (doc.chart.roots!=table.roots) throw invalid_argument("inconsistent CHP1 basis");
    Bytes out=doc.layout(1);
    U field=0;
    for (U n:table.sizes()) {
        auto& bytes=doc.metadata(field++);
        if (bytes.size()!=n) throw invalid_argument("inconsistent CHP1 metadata");
        out+=bytes;
    }
    U start=out.size();
    out.resize(start+table.count*table.width);
    table.transfer<true>(doc.chart,doc.body,nullptr,out.data()+start);
    return out;
}
} // namespace enclosure
