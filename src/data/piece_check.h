// A sealed inverse only asks whether a sequence of complete words is
// canonical. The live machine additionally names the next exact fringe.
// Quotient the former by equality of all legal continuations. The quotient
// is compiled once per dictionary, without scanning a document.
struct CheckRows {
    using State=uint16_t;
    struct Override {State id,next;};
    static constexpr State reject=UINT16_MAX;
    size_t stride=0;
    vector<State> group;
    vector<State> links; // includes one absorbing rejection row
    vector<uint8_t> first,last;
    const std::array<uint64_t,1024>& interior;
    size_t count=0,rounds=0;

    CheckRows(const Pieces& p,const LastMachine& m,const std::array<vector<Id>,256>& starts)
      : interior(p.interior_pairs()) {
        if (m.uncached || p.size()>UINT16_MAX || m.table.size()>=reject) return;
        // Bound the compilation working set even for foreign dictionaries.
        if (p.size()*(m.table.size()+1)>(16u<<20)/sizeof(State)) return;
        stride=p.size();
        vector<State> root(stride);
        vector<vector<Override>> delta(m.table.size());
        for (Id i=0;i<stride;++i) {
            auto s=p.word(i);
            first.push_back(uint8_t(s.front()));
            last.push_back(uint8_t(s.back()));
            LastMachine::Position q;
            m.take(q,s);
            root[i]=q.row;
        }
        for (Id r=1;r<m.table.size();++r) {
            m.changes(r,[&](uint8_t b) {
                for (Id k:starts[b]) {
                    LastMachine::Position q{r,{}};
                    State next=m.take(q,p.word(k))==k ? State(q.row) : reject;
                    if (next!=root[k]) delta[r].push_back({State(k),next});
                }
            });
        }
        // All non-rejection states accept the empty suffix. Refine using
        // only transitions whose target class differs from that of row 0.
        group.resize(delta.size());
        for (;;) {
            ++rounds;
            std::map<vector<Id>,State> index;
            vector<State> finer(group.size());
            vector<Id> key;
            for (size_t r=0;r<delta.size();++r) {
                key.clear();
                for (auto [i,q]:delta[r]) {
                    State target=q==reject ? reject : group[q];
                    if (target!=group[root[i]]) key.push_back((Id(i)<<16)|target);
                }
                finer[r]=index.try_emplace(key,State(index.size())).first->second;
            }
            if (group==finer) {count=index.size();break;}
            group.swap(finer);
        }
        // Group by the observed action. A word can locate its column
        // before its predecessor has supplied a state. Each column ends
        // in the absorbing rejection cell.
        links.resize((count+1)*stride,State(count));
        for (size_t k=0;k<stride;++k)
            std::fill_n(links.data()+k*(count+1),count,group[root[k]]);
        State built=0;
        for (size_t r=1;r<group.size();++r) if (group[r]>built) {
            ++built;
            for (auto [k,q]:delta[r])
                links[k*(count+1)+built]=q==reject ? State(count) : group[q];
        }
    }

    auto agreement(const Pieces& p) const {
        size_t edges=0,legal=0,changes=0;
        const auto& m=p.frontier();
        for (Id i=0;i<group.size();++i) for (Id k=0;k<stride;++k) {
            LastMachine::Position q{i,{}};
            bool accepted=m.take(q,p.word(k))==k;
            State target=accepted ? group[q.row] : State(count);
            changes+=links[k*(count+1)+group[i]]!=target;
            legal+=accepted;
            ++edges;
        }
        return std::make_tuple(edges,legal,changes);
    }

    template<class Word> bool cut(const char* p) const {
        const auto a=last[read_id<Word>(p-sizeof(Word))],b=first[read_id<Word>(p)];
        return !(interior[a*4+(b>>6)]&(uint64_t(1)<<(b&63)));
    }

    // The same immutable ID string has already been expanded. All indices
    // are in range. Work can start independently where no dictionary word
    // contains the adjacent bytes, even across a very long sequence.
    template<class Word> bool accepts(const char* tape,size_t n) const {
        constexpr size_t lanes=12;
        size_t start[lanes+1]{},width=n;
        start[lanes]=n;
        if (n<256) {
            State q=0;
            for (size_t i=0;i<n;++i) q=links[read_id<Word>(tape+sizeof(Word)*i)*(count+1)+q];
            return q!=count;
        }
        for (size_t k=1;k<lanes;++k) {
            size_t i=std::max(start[k-1],n*k/lanes);
            while (i<n && !cut<Word>(tape+sizeof(Word)*i)) ++i;
            start[k]=i;
        }
        State states[lanes]{};
        for (size_t k=0;k<lanes;++k) width=std::min(width,start[k+1]-start[k]);
        for (size_t i=0;i<width;++i) {
            for (size_t k=0;k<lanes;++k) {
                const Id value=read_id<Word>(tape+sizeof(Word)*(start[k]+i));
                states[k]=links[value*(count+1)+states[k]];
            }
        }
        for (size_t k=0;k<lanes;++k) {
            auto q=states[k];
            for (size_t i=start[k]+width;i<start[k+1];++i) q=links[read_id<Word>(tape+sizeof(Word)*i)*(count+1)+q];
            if (q==count) return false;
        }
        return true;
    }
};
