#pragma once
#include "enclosure_declaration.h"

namespace enclosure {
struct Rectangle {
    U y0,x0,y1,x1;
    bool inside(U y,U x) const {return y0<=y && y<y1 && x0<=x && x<x1;}
};

// Pull the rectangle back through the declaration. Each restriction
// changes only the sparse relation. The existing stage writer recomputes
// occupancy, gaps, values and all required framing at the new support.
inline void retain_region(Parsed& doc,U base,Rectangle rect,std::optional<unsigned> drop={}) {
    if (doc.kind()!="image" && doc.kind()!="video") throw invalid_argument("need a spatial field");
    for (size_t j=0;j<doc.body.size();++j) {
        const auto& s=doc.chart.sections[j];
        const auto& p=doc.chart.roots[s.root];
        auto& r=doc.body[j];
        // Audio and other non-spatial products are unaffected.
        if (s.depth<=base || r->entries.empty() || (p.family!="I" && p.family!="M")) continue;
        Region request;
        for (const auto& a:p.axes) {
            if (a.name=="y") request.push_back(a.intersecting(rect.y0,rect.y1));
            else if (a.name=="x") request.push_back(a.intersecting(rect.x0,rect.x1));
            else request.push_back({{a.first,a.last()}});
        }
        r=s.frontier.project(*r,{request},drop,p.encoding=="observed");
    }
}
} // namespace enclosure
