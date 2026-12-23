#pragma once
#include "enclosure_declaration.h"
#include <map>

namespace enclosure {
// The previous header is the sole shared default. An open key may advance
// only by adjoining the next section interval of that same description.
class Publications {
    struct Pending {
        Fields header;
        U stop;
    };
    std::map<Bytes,Pending> open;
    static bool same(const Fields& a,const Fields& b) {
        if (a.size()!=b.size()) return false;
        for (U j=0;j<a.size();++j) if (j!=3) {
            if (extent(a[j])!=extent(b[j])) return false;
            if (a[j].index() ? bindings(a[j])!=bindings(b[j]) : a[j]!=b[j]) return false;
        }
        return true;
    }
public:
    bool idle() const {return open.empty();}
    bool advance(const Parsed& doc) {
        if (!doc.partial()) return true;
        auto it=open.find(doc.key);
        if (it==open.end()) {
            if (doc.first) throw std::invalid_argument("missing first release");
        } else if (it->second.stop!=doc.first || !same(it->second.header,doc.fields))
            throw std::invalid_argument("inconsistent continuation");
        if (doc.stop==doc.chart.sections.size()) {
            if (it!=open.end()) open.erase(it);
            return true;
        }
        if (it!=open.end()) it->second.stop=doc.stop;
        else open.emplace(doc.key,Pending{doc.fields,doc.stop});
        return false;
    }
};
} // namespace enclosure
