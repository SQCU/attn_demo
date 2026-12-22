// Longest-last minimum-count paths. See docs/metadata-dictionary-actions.md section 3.
// Intern only unfinished dictionary matches and their relative path counts.
// Ordered by suffix length, so an equal count replaces a shorter winner.
struct LastMachine {
    using Fringe = vector<std::pair<Id,int>>;
    struct Edge {
        Id next, winner;
        bool operator==(const Edge&) const = default;
    };
    using Row = std::array<Edge,256>;
    struct Position {
        Id row = 0;
        Fringe unlisted;
        auto operator<=>(const Position&) const = default;
    };

    Trie forward;
    vector<int> tail;
    vector<Row> table;
    vector<Fringe> states;
    std::map<Fringe,Id> index;
    size_t uncached = 0;

    // Only the amount of precomputation is bounded. The same transition
    // operates on a literal fringe when an entry was not interned.
    static constexpr size_t rows = (16u<<20)/sizeof(Row);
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
            Row edges;
            if (r) edges=table.front();
            std::array<bool,256> changed{};
            if (!r) changed.fill(true);
            for (auto [prefix,offset] : states[r])
                for (auto [b,node] : forward.nodes[prefix].next) changed[b]=true;
            Fringe next;
            for (unsigned b=0; b<256; ++b) if (changed[b]) {
                Id winner=advance(states[r],uint8_t(b),next);
                Id dest=intern(next);
                edges[b]={dest,winner};
                uncached+=dest==none;
            }
            table.emplace_back(edges);
        }
        if (!uncached) {
            index.clear();
            states.clear();
        }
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
            const auto edge=table[p.row][b];
            if (edge.next!=none) {
                p.row=edge.next;
                return edge.winner;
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
        if (p.row!=none && table[p.row][b].next!=none) return table[p.row][b]==table[0][b];
        for (auto [u,a] : p.row==none ? p.unlisted : states[p.row])
            if (forward.child(u,b)!=none) return false;
        return true;
    }

    void winners(Bytes input, Id* out) const {
        if (!uncached) {
            Id r=0;
            for (uint8_t b : input) {
                const auto edge=table[r][b];
                r=edge.next;
                *out++=edge.winner;
            }
        } else {
            Position p;
            for (uint8_t b : input) *out++=take(p,b);
        }
    }
};
