// D_i is the shortest count and S_i=i-D_i. In a window of 16
// ends, 0 <= S_i-S_j <= (i-j)+15 <= 30. Low bytes suffice.
// The youngest lane holds S_i. Append only after settling that end.
struct Savings {
    unsigned __int128 low=0;
    size_t candidate(size_t atom,size_t w) const {
        const uint8_t delta=uint8_t(low)-uint8_t(low>>(8*(w-1)));
        return atom-(w-1)+delta;
    }
    void append(size_t n) { low=(low<<8)|uint8_t(n); }
};

inline bool literal_equal(const char* tape,Bytes input) {
    for (uint8_t b : input) {
        if (read_id(tape)!=b) return false;
        tape+=sizeof(Id);
    }
    return true;
}

// All missing winners inherit the literal. A compound may jump over
// earlier winners. Following these links visits only the selected path.
struct Trace {
    struct Match { size_t stop; Id id; };
    vector<Match> winners;
    size_t count=0;

    template<bool verify,class Pointer>
    bool visit(Pointer tape, Bytes source,const vector<Id>& width) const {
        size_t at=source.size(),left=count;
        auto literals=[&](size_t start) {
            left-=at-start;
            auto dst=tape+left*sizeof(Id);
            auto part=source.substr(start,at-start);
            if constexpr (verify) return literal_equal(dst,part);
            else {widen(dst,part); return true;}
        };
        for (auto j=winners.rbegin();j!=winners.rend();++j) {
            if (j->stop>at) continue;
            if (j->stop!=at && !literals(j->stop)) return false;
            auto p=tape+(--left)*sizeof(Id);
            if constexpr (verify) {
                if (read_id(p)!=j->id) return false;
            } else std::memcpy(p,&j->id,sizeof(Id));
            at=j->stop-width[j->id];
        }
        return !at || literals(0);
    }
};
