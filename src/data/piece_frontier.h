// Longest-last minimum-count paths. See docs/metadata-dictionary-actions.md section 3.
// Intern only unfinished dictionary matches and their relative path counts.
// Ordered by suffix length, so an equal count replaces a shorter winner.
struct LastMachine {
    using Fringe = vector<std::pair<Id,int>>;
    struct Edge {
        Id next, winner;
        bool operator==(const Edge&) const = default;
    };
    // Inherit all byte transitions from row zero. A bit set here means
    // an old suffix changes the answer. Its rank selects one exception.
    struct Row {
        std::array<uint64_t,4> different{};
        Id first;
        uint8_t before[4];
    };
    struct Position {
        Id row = 0;
        Fringe unlisted;
        auto operator<=>(const Position&) const = default;
    };

    Trie forward;
    vector<int> tail;
    std::array<Edge,256> root;
    vector<Row> table;
    vector<Edge> exceptions;
    vector<Fringe> states;
    std::map<Fringe,Id> index;
    size_t uncached = 0;

    // Only the amount of precomputation is bounded. The same transition
    // operates on a literal fringe when an entry was not interned.
    static constexpr size_t rows = (16u<<20)/(256*sizeof(Edge));
    size_t payload() const {
        return sizeof(root)+table.size()*sizeof(Row)+exceptions.size()*sizeof(Edge);
    }
    Edge edge(Id row,uint8_t b) const {
        auto& t=table[row];
        unsigned group=b>>6;
        uint64_t mask=t.different[group],bit=uint64_t(1)<<(b&63);
        if (!(mask&bit)) return root[b];
        return exceptions[t.first+t.before[group]+std::popcount(mask&(bit-1))];
    }
    template<class F> void changes(Id row,F f) const {
        for (unsigned j=0;j<4;++j)
            for (auto u=table[row].different[j];u;u&=u-1)
                f(uint8_t(j*64+std::countr_zero(u)));
    }
    explicit LastMachine(const vector<std::string>& words) :
        forward(words,false), tail(forward.nodes.size(),0) {
        // If the old start would need a larger count than a fresh tiling
        // on every possible remaining suffix, no extension can use it.
        vector<int> count(forward.limit+1);
        for (const auto& w : words) if (w.size()>1) {
            count[w.size()]=0;
            for (size_t j=w.size()-1; j; --j) {
                count[j]=1+count[j+1];
                forward.visit<false>(w,j,[&](Id,size_t width) {
                    count[j]=std::min(count[j],1+count[j+width]);
                });
            }
            Id node=uint8_t(w[0]);
            for (size_t j=1; j<w.size(); ++j) {
                tail[node]=std::max(tail[node],count[j]);
                node=forward.child(node,uint8_t(w[j]));
            }
        }
        intern({});
        for (Id r=0; r<states.size(); ++r) {
            Row edges{};
            edges.first=exceptions.size();
            std::array<uint64_t,4> changed{};
            if (!r) changed.fill(UINT64_MAX);
            for (auto [prefix,offset] : states[r])
                for (auto [b,node] : forward.nodes[prefix].next)
                    changed[b>>6]|=uint64_t(1)<<(b&63);
            Fringe next;
            for (unsigned j=0;j<4;++j) {
                edges.before[j]=exceptions.size()-edges.first;
                for (auto u=changed[j];u;u&=u-1) {
                    unsigned bit=std::countr_zero(u);
                    uint8_t b=j*64+bit;
                    Id winner=advance(states[r],b,next);
                    auto result=Edge{intern(next),winner};
                    if (!r) root[b]=result;
                    else if (result!=root[b]) {
                        edges.different[j]|=uint64_t(1)<<bit;
                        exceptions.push_back(result);
                    }
                    uncached+=result.next==none;
                }
            }
            table.emplace_back(edges);
        }
        if (!uncached) {
            index.clear();
            states.clear();
            states.shrink_to_fit();
        }
        table.shrink_to_fit();
        exceptions.shrink_to_fit();
    }

    Id intern(const Fringe& q) {
        auto i=index.find(q);
        if (i!=index.end()) return i->second;
        if (states.size()>=rows) return none;
        Id row=states.size();
        index.emplace(q,row);
        states.push_back(q);
        return row;
    }

    Id advance(const Fringe& q, uint8_t b, Fringe& out) const {
        int delta=1;
        Id winner=b;
        out.clear();
        if (!forward.nodes[b].next.empty()) out.emplace_back(b,0);
        for (auto [u,a] : q) {
            Id v=forward.child(u,b);
            if (v==none) continue;
            const auto& t=forward.nodes[v];
            if (t.end!=none && a+1<=delta) {
                winner=t.end;
                delta=a+1;
            }
            if (!t.next.empty()) out.emplace_back(v,a);
        }
        size_t keep=0;
        for (auto [v,cost] : out) {
            if (cost-delta<tail[v]) out[keep++]={v,cost-delta};
        }
        out.resize(keep);
        return winner;
    }

    Id take(Position& p, uint8_t b) const {
        if (p.row!=none) {
            const auto transition=edge(p.row,b);
            if (transition.next!=none) {
                p.row=transition.next;
                return transition.winner;
            }
        }
        Fringe out;
        Id winner=advance(p.row==none ? p.unlisted : states[p.row],b,out);
        auto i=index.find(out);
        p.row=i==index.end() ? none : i->second;
        if (p.row==none) p.unlisted=std::move(out);
        else p.unlisted.clear();
        return winner;
    }

    // A word is a legal canonical extension precisely if its rightmost
    // winner returns to the previous committed boundary.
    Id take(Position& p, Bytes word) const {
        Id last=none;
        for (uint8_t b : word) last=take(p,b);
        return last;
    }

    bool reset(const Position& p, uint8_t b) const {
        if (p.row!=none) {
            auto e=edge(p.row,b);
            if (e.next!=none) return e==root[b];
        }
        for (auto [u,a] : p.row==none ? p.unlisted : states[p.row])
            if (forward.child(u,b)!=none) return false;
        return true;
    }

};
