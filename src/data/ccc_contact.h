#pragma once
#include "ccc_codec.h"
#include "ccc_neighborhood.h"

namespace ccc {
// Optional fine address for the existing shared memory. This view does
// not change the serialization. A compound refers to the first question
// it answers, including a continuation digit of an earlier rank.
struct Contact {
    Count parent,branch;
    static Count join(Count a,Count b) {
        return random_word(a+0xd1342543de82ef95ULL*b);
    }
    static Count name(Count state,View bytes) {
        state=join(state,bytes.size());
        for (unsigned char b:bytes) state=(state^b)*0x100000001b3ULL;
        return state;
    }
    static Contact locate(const Parsed& doc,Receiver::Anchor a) {
        const auto& shell=doc.section(a.section-doc.first);
        const auto& product=doc.chart.roots[shell.root];
        Count parent=join(name(shell.local!=0,product.family),product.instance);
        parent=join(parent,product.parents.size());
        for (U p:product.parents) parent=join(parent,p);
        Count branch=0;
        U lane=shell.frontier.coordinates(a.site,[&](size_t j,U x) {
            const auto& axis=product.axes[j];
            auto b=axis.context(shell.local,x);
            parent=join(join(name(name(parent,axis.name),axis.law),axis.ends.back()),b.parent);
            branch=join(join(join(name(branch,axis.name),b.depth),b.step),b.digit);
        });
        branch=name(branch,product.components.at(lane/product.channels));
        return {parent,join(join(branch,lane%product.channels),a.digit)};
    }
    // The serial address includes up to two earlier IDs. The enclosing
    // address uses a parent and a local branch. The mixed address adds
    // the last serialized pair to the parent. All are for the next step.
    static Neighbors receive(Suffix& suffix,const Receiver& rx,Word id) {
        auto k=suffix.receive(rx.scope(),id);
        if (auto a=rx.anchor()) {
            auto c=locate(rx.declaration(),*a);
            k.enclosure=join(join(c.parent,c.branch),id);
            k.mixed=join(c.parent,(Count(suffix.size>=2)<<32)|(k.serial&0xffffffff));
        }
        return k;
    }
};
} // namespace ccc
