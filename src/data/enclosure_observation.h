#pragma once
#include "enclosure_publications.h"

namespace enclosure {
// A read is allowed to end between any two bytes. These offsets refer to
// the input tape, including across publications. Stage cuts are local.
struct ObservedRecord {
    U start=0,header_end=0,stop=0,known=0,completed=0;
    bool staged=true,ended=false;
    std::optional<Parsed> doc;
    std::vector<Support> support;
    std::vector<Stage> stages;
    std::vector<LiteralTerm> lifted;

    bool intact() const {return doc && ended && lifted.empty();}
    std::optional<I> implicit(U j) const {
        if (!doc || j>=completed) return {};
        auto [n,p,m,kind,depth]=doc->chart.shape.at(doc->first+j);
        if (!kind && p+m==1) return p?1:-1;
        if (kind==1 && !p && !m) return 0;
        return {};
    }
    // Only an explicit projection into the old one-row-per-occupied-site
    // interface expands constant runs. A total read never needs that.
    Parsed project(U max_rows) const {
        if (!intact()) throw invalid_argument("projection requires a bound record");
        auto result=*doc;
        for (U j=0;j<support.size();++j) if (auto v=implicit(j)) {
            auto n=support[j].size;
            if (n>max_rows) throw std::length_error("implicit row projection exceeds request");
            max_rows-=n;
            auto& rows=result.body[j];
            rows=std::make_shared<Relation>();
            rows->entries.reserve(n);
            for (auto r:support[j].runs)
                for (U k=r.first;k<r.stop();++k) rows->entries.emplace_back(k,*v);
        }
        return result;
    }
};

struct Observation {
    Bytes wire;
    std::vector<ObservedRecord> records;
    std::optional<LiteralTerm> pending;
    U exterior=Cursor::none; // all bytes from here have no remaining questions
    bool closed=false;
    View replay() const {return wire;}
    View tail() const {return exterior==Cursor::none?View{}:View(wire).substr(exterior);}
};

// The same Session as the canonical writer and strict reader. A child
// signal lands at the nearest independently determined continuation.
// Only loss of the outer stream itself makes all following bytes bare.
class Detokenizer {
    Observation result;
    Publications schedule;
    ReadEffects effects;
    std::optional<Session> current;
    std::optional<Parsed> declaration;
    U head=0,prior=Cursor::none;
    bool inherited=true;

    void begin(U start) {
        effects.origin=start;
        effects.begin=0;
        effects.detached=false;
        inherited=true;
        head=0;
        auto& io=current.emplace(false,false);
        io.effects=&effects;
        if (prior!=Cursor::none) io.base=result.records[prior].doc->fields;
        io.run(io.envelope(start==0,schedule.idle()));
    }

    void settle(bool ended) {
        auto& io=*current;
        auto& item=result.records.emplace_back();
        item.start=effects.origin;
        item.stop=item.start+io.octets;
        item.header_end=head;
        item.staged=io.staged;
        item.ended=ended;
        item.known=io.known_sections;
        item.completed=io.complete_sections;
        item.lifted.swap(effects.terms);
        if (declaration) {
            declaration->body=std::move(io.rows);
            item.doc=std::move(declaration);
            declaration.reset();
            if (ended && inherited) prior=result.records.size()-1;
            item.support=std::move(io.masks);
            item.stages=std::move(io.stages);
        }
        current.reset();
    }

    void header() {
        auto& io=*current;
        head=effects.origin+io.octets;
        // A missing binding in a layout field does not remove the chart.
        // Never inherit a damaged header or consult unbound chart bytes.
        for (auto& term:effects.terms) {
            inherited=false;
            if (term.owner==1 || term.owner==2 || term.owner==3) return;
        }
        declaration.emplace(std::move(io.fields),&effects.allowance);
        if (inherited) try {
            schedule.advance(*declaration);
        } catch (const invalid_argument&) {
            // The relationship to an earlier release failed. Its own
            // declaration still independently determines the body.
            inherited=false;
            effects.terms.push_back({"header","continuation",3,Cursor::none,effects.origin,head});
        }
        io.shape=declaration->schedule();
        io.run(io.body());
    }

    void fall(const char* why) {
        auto& io=*current;
        if (View(io.scope)=="stream") result.exterior=effects.origin;
        if (why) effects.terms.push_back({"header",why,Cursor::none,Cursor::none,
                                        effects.origin,effects.origin+io.octets});
        settle(false);
    }

public:
    static constexpr U default_credit=64ULL<<20;
    explicit Detokenizer(U declaration_credit=default_credit):effects(declaration_credit) {}
    Detokenizer(const Detokenizer&)=delete;
    Detokenizer& operator=(const Detokenizer&)=delete;

    // An optional string adapter may suspend immediately before a marked
    // text leaf. Its decoded bytes re-enter the identical byte cursor.
    std::optional<U> text_count() const {
        if (!current || !declaration || View(current->scope)!="value") return {};
        U j=current->owner;
        auto& root=declaration->chart.roots[declaration->section(j).root];
        if (root.family!="text" || root.encoding!="octet" || current->masks[j].unbound) return {};
        return current->masks[j].size;
    }
    U feed(View input,bool stop_at_text=false) {
        const U start=result.wire.size(),end=start+input.size();
        U offset=start;
        auto bytes=octet_view(input);
        while (offset<end && result.exterior==Cursor::none) {
            if (!current) begin(offset);
            auto& io=*current;
            try {
                U target=Cursor::none;
                if (stop_at_text && declaration) {
                    for (U j=io.complete_sections;j<io.shape.size();++j) {
                        auto& root=declaration->chart.roots[declaration->section(j).root];
                        if (root.family=="text" && root.encoding=="octet" && !io.masks[j].unbound) {
                            target=j;
                            break;
                        }
                    }
                }
                io.read_until(bytes.subspan(offset-start),target);
                offset=effects.origin+io.octets;
                if (!io.ready()) {
                    if (offset==end || text_count()) break;
                    continue;
                }
                if (io.closed) {
                    result.closed=true;
                    result.exterior=offset;
                    current.reset();
                    break;
                }
                if (!declaration) {
                    header();
                    if (!declaration) {settle(false);continue;}
                    if (!io.ready()) continue;
                }
                settle(true);
            } catch (Unenclose) {
                offset=effects.origin+io.octets;
                fall(nullptr);
            } catch (ReadEffects::Exhausted) {
                offset=effects.origin+io.octets;
                fall("declaration extent");
            } catch (const invalid_argument&) {
                offset=effects.origin+io.octets;
                fall("declaration");
            } catch (const std::out_of_range&) {
                offset=effects.origin+io.octets;
                fall("reference");
            }
        }
        if (result.exterior!=Cursor::none) offset=end;
        result.wire.append(input.substr(0,offset-start));
        return offset-start;
    }

    Observation finish() && {
        if (current) {
            auto& io=*current;
            result.pending=LiteralTerm{io.scope,io.question,io.owner,io.anchor,
                                       effects.origin+effects.begin,effects.origin+io.octets};
            settle(false);
        } else if (result.exterior==Cursor::none) {
            U n=result.wire.size();
            result.pending=LiteralTerm{"stream",n?"publication":"signature",
                                       Cursor::none,Cursor::none,n,n};
        }
        prior=Cursor::none;
        schedule=Publications{};
        return std::exchange(result,Observation{});
    }
};

} // namespace enclosure
