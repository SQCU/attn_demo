// Exact next actions on an already declared, free CL3 value field.
// Only immutable constraints are shared. No actor history is a table key.
using enclosure::Interval;
using enclosure::Session;
using enclosure::U;

#include "piece_choices.h"

struct Branch {
    LastMachine::Position spelling;
    Interval digit;
    bool operator<(const Branch& b) const {
        return std::tie(spelling,digit.lo,digit.hi)<
               std::tie(b.spelling,b.digit.lo,b.digit.hi);
    }
};

struct Passage {
    Branch dest;
    size_t paid;
};

// A finite product with edges weighted by completed values accepts an
// ultimately periodic set of exact lengths. Store its transient and one
// period, even when the caller's requested length is immense.
struct Lengths {
    vector<uint8_t> yes;
    size_t start=0;
    bool live(U n) const {
        if (n<yes.size()) return yes[n];
        return yes[start+(n-start)%(yes.size()-start)];
    }
};

struct FieldProduct {
    const Pieces& pieces;
    const LastMachine& machine;
    ActionStore& cache;
    const Interval initial;
    const bool raw;
    const WordRows* table=nullptr;
    std::map<Branch,Lengths> difficult;
    FieldProduct(const Pieces& p,Interval h,bool literal)
        : pieces(p),machine(p.frontier()),cache(p.actions()),initial(h),raw(literal) {}

    bool step(const Branch& a, Id k, Passage& edge) const {
        if (k>=pieces.size()) return false;
        auto word=pieces.word(k);
        edge={a,0};
        if (!consume_word(word,raw,initial,edge.dest.digit,edge.paid)) return false;
        if (table) {
            auto q=table->target[a.spelling.row*table->stride+k];
            if (q==UINT16_MAX) return false;
            edge.dest.spelling.row=q;
            return true;
        }
        return machine.take(edge.dest.spelling,word)==k;
    }

    bool certificate(const Branch& s) {
        auto h=s.digit;
        if (cache.independent(h,raw)) return true;
        for (unsigned b=0;b<256;++b)
            if (h.viable(b,raw) && machine.reset(s.spelling,b)) return true;
        return false;
    }

    // Called only for starts for which one fresh digit fails to settle
    // the question. Discover residuals without unrolling the horizon.
    const Lengths& solve(const Branch& root) {
        if (auto i=difficult.find(root);i!=difficult.end()) return i->second;
        struct Vertex {
            Branch start;
            size_t enough=SIZE_MAX;
            vector<std::pair<size_t,size_t>> arcs;
        };
        std::deque<Vertex> graph;
        std::map<Branch,size_t> index;
        auto insert=[&](const Branch& v) {
            auto [i,newKey]=index.try_emplace(v,graph.size());
            if (newKey) graph.push_back({v});
            return i->second;
        };
        insert(root);
        size_t lag=1;
        for (size_t i=0;i<graph.size();++i) {
            auto& node=graph[i];
            vector<Passage> hard;
            for (Id k=0;k<pieces.size();++k) {
                Passage e;
                if (!step(node.start,k,e)) continue;
                if (certificate(e.dest)) {
                    const size_t need=e.paid+(e.dest.digit!=initial);
                    node.enough=std::min(node.enough,need);
                    if (node.enough<=1) break;
                } else hard.push_back(std::move(e));
            }
            if (node.enough<=1) continue;
            for (const auto& e : hard) {
                if (e.paid>=node.enough) continue;
                node.arcs.emplace_back(e.paid,insert(e.dest));
                lag=std::max(lag,e.paid);
            }
        }
        // A zero-payment edge strictly shrinks the quotient's upper bound.
        // Its destination is consequently available earlier in the same row.
        vector<size_t> order;
        for (size_t i=0;i<graph.size();++i) order.push_back(i);
        std::sort(order.begin(),order.end(),[&](size_t i,size_t j){
            return graph[i].start.digit.hi<graph[j].start.digit.hi;
        });
        vector<vector<uint8_t>> answers(1,vector<uint8_t>(graph.size()));
        for (size_t i:order) answers[0][i]=(graph[i].start.digit==initial);
        std::map<vector<uint8_t>,size_t> windows;
        size_t start;
        for (size_t n=1;;++n) {
            answers.emplace_back(graph.size());
            for (size_t i:order) {
                auto& node=graph[i];
                bool ok=n>=node.enough;
                if (!ok) for (auto [j,d]:node.arcs) {
                    if (j<=n && answers[n-j][d]) {ok=true;break;}
                }
                answers[n][i]=ok;
            }
            if (n<pieces.limit()+1) continue;
            vector<uint8_t> key;
            for (size_t d=0;d<lag;++d)
                key.insert(key.end(),answers[n-d].begin(),answers[n-d].end());
            auto [i,fresh]=windows.emplace(std::move(key),n);
            if (!fresh) {start=i->second; answers.pop_back(); break;}
        }
        for (auto& [s,i]:index) {
            auto [it,added]=difficult.try_emplace(s);
            if (!added) continue;
            auto& r=it->second;
            for (const auto& row : answers) r.yes.push_back(row[i]);
            r.start=start;
            // A constant periodic part needs only its first member.
            if (std::all_of(r.yes.begin()+start,r.yes.end(),
                            [&](uint8_t v){return v==r.yes[start];}))
                r.yes.resize(start+1);
        }
        return difficult.at(root);
    }

    bool accepts(const Passage& e,U m) {
        if (e.paid>=m) return e.paid==m && e.dest.digit==initial;
        return certificate(e.dest) || solve(e.dest).live(m-e.paid);
    }
};

// Internal labels identify a reusable choice row. No label, bitset or
// proof byte enters the caller's tape.
struct RowPlan {
    struct Condition { Id id; size_t paid; const Lengths* language; };
    vector<Condition> conditional;
    LiveRow interior;
    std::shared_ptr<const ShapeChoices> fit;
    LiveRow adjusted;

    RowPlan(FieldProduct& field,const Branch& from)
        : fit(field.cache.digits(field.raw,field.initial,from.digit)) {
        interior=field.cache.canonical(from.spelling,field.table);
        interior.intersect(fit->fits.back());
        for (Id k:fit->pending) {
            if (!interior.has(k)) continue;
            Passage e;
            field.step(from,k,e);
            if (!field.certificate(e.dest))
                conditional.push_back({k,e.paid,&field.solve(e.dest)});
        }
    }

    const LiveRow& get(U m) {
        if (m>=fit->fits.size()-1 && conditional.empty()) return interior;
        adjusted=interior;
        if (m<fit->fits.size()-1) adjusted.intersect(fit->fits[m]);
        for (auto [k,d,language] : conditional)
            if (adjusted.has(k)) adjusted.set(k,language->live(m-d));
        return adjusted;
    }
};

struct Actions {
    FieldProduct field;
    Branch current;
    U remaining;
    Session* reader=nullptr;
    U expected=0;
    std::map<Branch,RowPlan> uncommon;
    vector<std::unique_ptr<RowPlan>> common;
    size_t compiled=0;
    LiveRow end;
    Actions(const Pieces& p,U n,Interval h,bool raw)
        : field(p,h,raw),current{{},h},remaining(n) {
        end.bits.resize((p.size()+63)/64);
    }
    Actions(const Pieces& p,Session& r)
        : Actions(p,0,r.domain,r.literal) {
        if (r.writing || r.ready() || r.version!=3 || std::string_view(r.scope)!="value" ||
            r.shift || r.owner>=r.known_sections || !r.collect_values ||
            !r.rows[r.owner]->entries.empty())
            throw invalid_argument("need the beginning of a declared CL3 value section");
        reader=&r;
        remaining=r.masks[r.owner].size;
        expected=r.octets;
    }
    void attached() const {
        if (reader && reader->octets!=expected)
            throw invalid_argument("reader advanced outside the current action sequence");
    }
    const LiveRow& row() {
        attached();
        if (!remaining) return end;
        if (current.spelling.row!=none && current.digit==field.initial) {
            if (common.empty()) common.resize(field.machine.table.size());
            auto& ref=common[current.spelling.row];
            if (!ref) {ref=std::make_unique<RowPlan>(field,current);++compiled;}
            return ref->get(remaining);
        }
        auto [i,added]=uncommon.try_emplace(current,field,current);
        compiled+=added;
        return i->second.get(remaining);
    }
    bool allows(Id k) {
        attached();
        Passage e;
        return remaining && field.step(current,k,e) && field.accepts(e,remaining);
    }
    void take(Id k,const LiveRow* live=nullptr,bool deposit=false) {
        attached();
        Passage e;
        if (!remaining || !field.step(current,k,e) ||
            !(live ? live->has(k) : field.accepts(e,remaining)))
            throw invalid_argument("action has no canonical completion in this section");
        auto s=field.pieces.word(k);
        if (deposit) {
            if (s.size()==1) reader->wire.push_back(s.front());
            else reader->wire.append(s);
        } else if (reader) {
            reader->read({reinterpret_cast<const uint8_t*>(s.data()),s.size()});
            expected+=s.size();
        }
        current=std::move(e.dest);
        remaining-=e.paid;
    }

    // No call out to the caller during a fragment. All choice and grammar
    // transitions remain ordered. The CL reader can lower their *already
    // committed* bytes together using its ordinary borrowed-span path.
    template<class Word=Id,class F> size_t read(Bytes ids,F visit,bool until_end=false) {
        if (ids.size()%sizeof(Word)) throw invalid_argument("partial ID");
        attached();
        const bool deposit=reader && reader->retain;
        auto finish=[&] {
            if (deposit) expected+=reader->read_deposited();
        };
        size_t p=0;
        try {
            for (;p<ids.size();p+=sizeof(Word)) {
                if (until_end && !remaining) break;
                Id k=read_id<Word>(ids.data()+p);
                if constexpr (std::is_same_v<F,std::nullptr_t>) take(k,nullptr,deposit);
                else {
                    const auto& live=row();
                    visit(k,live);
                    take(k,&live,deposit);
                }
            }
        } catch (...) {
            finish();
            throw;
        }
        finish();
        return p/sizeof(Word);
    }
};
