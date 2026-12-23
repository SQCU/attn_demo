#pragma once
#include "ccc_codec.h"
#include "enclosure_publications.h"

namespace ccc {
using enclosure::Publications;

class ReleaseWriter {
    const Codec& codec;
    Fields prior;
    Publications schedule;
    bool closed=false;
public:
    explicit ReleaseWriter(const Codec& c):codec(c) {}
    Tape publish(Parsed doc,Accounting* info=nullptr,bool staged=true) {
        if (closed) throw std::invalid_argument("closed stream");
        auto result=codec.encode(doc,info,staged,prior);
        schedule.advance(doc);
        prior=std::move(doc.fields);
        return result;
    }
    Tape finish() {
        if (closed || !schedule.idle()) throw std::invalid_argument("invalid close");
        closed=true;
        return codec.close(prior.empty());
    }
};

class ReleaseReader {
    const Codec& codec;
    Publications schedule;
    std::optional<Receiver> current;
public:
    explicit ReleaseReader(const Codec& c):codec(c) {current.emplace(codec,Fields{},true);}
    bool closed() const {return !current;}
    std::span<const U> value_choices() {return current.value().value_choices();}
    const Receiver& cursor() const {return current.value();}
    // Supply one ID, independent of what the source was. At most one
    // publication can end here. A close is a literal CL3 control.
    std::optional<Parsed> push(Word id,Accounting* info=nullptr,Tape* canonical=nullptr) {
        auto& rx=current.value();
        rx.push(id);
        if (!rx.done()) return {};
        if (rx.closed()) {
            current.reset();
            return {};
        }
        auto doc=rx.finish(info,canonical);
        schedule.advance(doc);
        current.emplace(codec,doc.fields,schedule.idle());
        return doc;
    }
};

// Assembly is optional. A consumer of the coefficient stream can retire
// each release without ever forming the complete source or a dense field.
class Assembly {
    Publications schedule;
    std::map<Bytes,enclosure::Sections> open;
public:
    std::optional<Parsed> take(Parsed doc) {
        if (!doc.partial()) return doc;
        bool final=schedule.advance(doc);
        auto& rows=open[doc.key];
        rows.insert(rows.end(),doc.body.begin(),doc.body.end());
        if (!final) return {};
        doc.body=std::move(rows);
        open.erase(doc.key);
        doc.first=doc.stop=0;
        doc.key.clear();
        doc.fields[3]=Bytes{};
        return doc;
    }
};
} // namespace ccc
