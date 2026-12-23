#pragma once
#include "enclosure_declaration.h"

namespace enclosure {
inline Parsed byte_record(View src,View kind="bytes",const Storage& pin={}) {
    U n=src.size();
    if (!n) return Parsed(kind,{le(0,8)},{});
    Parsed doc(kind,{le(n,8)},{Product::octets(Bytes(kind),n,0,{},"site")});
    doc.assign(0,byte_source(octet_view(src),0,pin));
    return doc;
}

// Source bytes can be in a different order from the declaration. Both
// the file inverse and observations use this one physical permutation.
inline Index physical_order(const Parsed& doc) {
    auto n=doc.chart.roots.size();
    auto& permutation=doc.layout(1);
    if (permutation.size()>8*n || (!permutation.empty() && !permutation.back()))
        throw invalid_argument("redundant permutation");
    std::vector<bool> used(n);
    Index order;
    order.reserve(n);
    for (U pos=0;pos<n;++pos) {
        U i=pos;
        if (8*pos<permutation.size())
            i^=word(permutation,8*pos,std::min<U>(8,permutation.size()-8*pos));
        if (i>=n || used[i]) throw invalid_argument("invalid source permutation");
        used[i]=true;
        auto& p=doc.chart.roots[i];
        if (p.encoding!="octet" || p.axes.size()!=1 || p.instance!=i || p.axes[0].name!="byte"
            || doc.chart.slots[i].size()!=1 || p.axes[0].first ||
            p.axes[0].last()!=doc.chart.sections[doc.chart.slots[i][0]].frontier.size)
            throw invalid_argument("expected an annotated byte span");
        order.push_back(i);
    }
    return order;
}
} // namespace enclosure
