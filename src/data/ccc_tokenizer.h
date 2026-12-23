// Byte interface. No dictionary, external parser or prediction policy.
#pragma once
#include "enclosure_observation.h"
#include "enclosure_spans.h"

namespace enclosure {
inline Bytes tokenize(Parsed doc,bool staged=true) {
    Session io(true,true);
    io.staged=staged;
    doc.encode(io);
    if (io.splices.empty()) return std::move(io.wire);
    Bytes wire;
    wire.reserve(io.octets);
    io.fragments(io.wire,[&](U,U,View part){wire.append(part);});
    return wire;
}
inline Bytes tokenize(View bytes) {return tokenize(byte_record(bytes));}

inline Observation detokenize(View wire,U credit=Detokenizer::default_credit) {
    Detokenizer reader(credit);
    reader.feed(wire);
    return std::move(reader).finish();
}

// Explicit materialization of an untyped byte source. Data intervals
// omitted from closures are plain bytes. The record retains original
// root identities and address terms, including those without referents.
struct ByteClosure {
    U record,root,first,stop;
    Index parents;
};
struct OuterBytes {
    Bytes bytes;
    std::vector<ByteClosure> closures;
};

// Preserve the declared order of dependencies. Step through a dropped
// parent to its parents, leaving the rest of the DAG alone.
inline Index surviving_parents(const Declaration& chart,const std::vector<bool>& kept,U root) {
    const auto& direct=chart.roots[root].parents;
    if (std::all_of(direct.begin(),direct.end(),[&](U p){return kept[p];})) return direct;
    Index result,stack(direct.rbegin(),direct.rend());
    std::vector<bool> seen(root);
    while (!stack.empty()) {
        U j=stack.back();
        stack.pop_back();
        if (seen[j]) continue;
        seen[j]=true;
        if (kept[j]) result.push_back(j);
        else {
            auto& parents=chart.roots[j].parents;
            stack.insert(stack.end(),parents.rbegin(),parents.rend());
        }
    }
    return result;
}

// Typed coefficient rows remain available without invoking a renderer.
// A byte view is defined directly for octet sources and plain literals.
// Only this requested projection ever writes out inherited physical zeros.
inline std::optional<OuterBytes> outer_bytes(const Observation& read,U limit=64ULL<<20) {
    OuterBytes out;
    View wire=read.wire;
    auto literal=[&](U first,U stop) {
        if (stop-first>limit-out.bytes.size()) return false;
        out.bytes.append(wire.substr(first,stop-first));
        return true;
    };
    for (U r=0;r<read.records.size();++r) {
        const auto& item=read.records[r];
        if (item.start==read.exterior) break;
        if (!item.doc) {
            if (!literal(item.start,item.stop)) return {};
            continue;
        }
        auto& doc=*item.doc;
        if (doc.partial()) return {};
        Index order;
        try {
            if (doc.layout_size==2 && doc.layout(0)=="\1") order=physical_order(doc);
            else if (doc.kind()=="bytes" || doc.kind()=="text") {
                if (doc.chart.roots.empty()) continue;
                if (doc.chart.roots.size()!=1 || doc.chart.sections.size()!=1 ||
                    doc.chart.roots[0].encoding!="octet") return {};
                order.push_back(0);
            } else return {};
        } catch (const invalid_argument&) {return {};}
          catch (const std::bad_variant_access&) {return {};}

        // Every span has one section. A bad placement only discharges
        // the uses for which it supplied the missing premise.
        std::vector<bool> kept(order.size());
        std::vector<const LiteralTerm*> failed(order.size());
        for (auto& t:item.lifted) if (View(t.scope)=="sites") failed[t.owner]=&t;
        Index length(order.size());
        for (U root:order) {
            U j=doc.chart.slots[root].front();
            auto& placement=item.support[j];
            U n=doc.chart.sections[j].frontier.size;
            if (placement.unbound) {
                const auto* f=failed[j];
                n=f && f->anchor!=Cursor::none?f->anchor:0;
            }
            if (j>=item.completed) {
                const auto& q=read.pending;
                if (q && View(q->scope)=="value" && q->owner==j)
                    n=q->anchor==Cursor::none?n:std::min(n,q->anchor);
                else n=0;
            }
            length[root]=n;
            kept[root]=n!=0;
        }
        for (U root:order) {
            U j=doc.chart.slots[root].front();
            U n=length[root],start=out.bytes.size();
            if (n) {
                if (n>limit-start) return {};
                out.bytes.resize(start+n);
                restore_into(*doc.body[j],reinterpret_cast<uint8_t*>(out.bytes.data()+start),n,0);
                out.closures.push_back({r,root,start,start+n,surviving_parents(doc.chart,kept,root)});
            }
            if (auto* t=failed[j]) {
                if (!literal(t->first,t->stop)) return {};
                if (t->end!=Cursor::none && !literal(t->payload,t->end)) return {};
            }
        }
    }
    if (read.exterior!=Cursor::none && !literal(read.exterior,wire.size())) return {};
    return out;
}
} // namespace enclosure
