// D_i is the shortest count and S_i=i-D_i. In a window of 16
// ends, 0 <= S_i-S_j <= (i-j)+15 <= 30. Each single gain is in
// [0,15]. Hold sixteen successive gains as nibbles in one register.
struct Savings {
    uint64_t low=0;
    size_t candidate(size_t atom,size_t w) const {
        if (w==2) return atom-1+(low&15);
        // Sum just the youngest w-1 gains. Even the full 15-term
        // prefix fits a byte, so multiplication has no byte carries.
        constexpr uint64_t odd=0x0f0f0f0f0f0f0f0full;
        uint64_t x=low<<(4*(17-w));
        x=(x&odd)+((x>>4)&odd);
        return atom-(w-1)+((x*0x0101010101010101ull)>>56);
    }
    void append(size_t gain) { low=(low<<4)|gain; }
    void skip(size_t n) { low=n>=16 ? 0 : low<<(4*n); }
};

template<class Word=Id>
inline bool literal_equal(const char* tape,Bytes input) {
#if defined(__aarch64__) && defined(__AARCH64EL__)
    while (input.size()>=16) {
        auto q=planes<Word>(tape);
        auto x=veorq_u8(q.val[0],vld1q_u8(reinterpret_cast<const uint8_t*>(input.data())));
        auto m=vorrq_u8(vorrq_u8(x,q.val[1]),vorrq_u8(q.val[2],q.val[3]));
        if (vmaxvq_u8(m)) return false;
        input.remove_prefix(16);
        tape+=16*sizeof(Word);
    }
#endif
    for (uint8_t b : input) {
        if (read_id<Word>(tape)!=b) return false;
        tape+=sizeof(Word);
    }
    return true;
}

// All missing winners inherit the literal. A compound may jump over
// earlier winners. Following these links visits only the selected path.
struct Trace {
    struct Match { size_t stop; Id id; };
    vector<Match> winners;
    std::unique_ptr<Id[]> choice;
    size_t count=0;

    // Traverse the winning tiling once, in reverse. A window uses the
    // same links as the whole writer and can stop at its left edge.
    template<class Single,class Run>
    bool walk(Bytes source,const vector<Id>& width,size_t first,Single one,Run run) const {
        size_t at=source.size(),left=count;
        if (choice) {
            while (left>first) {
                Id k=choice[at-1];
                if (!one(--left,k)) return false;
                at-=k<256 ? 1 : width[k];
            }
            return true;
        }
        auto literals=[&](size_t start) {
            left-=at-start;
            return run(left,source.substr(start,at-start));
        };
        for (auto j=winners.rbegin();j!=winners.rend();++j) {
            if (left<=first) return true;
            if (j->stop>at) continue;
            if (j->stop!=at && !literals(j->stop)) return false;
            if (left<=first) return true;
            if (!one(--left,j->id)) return false;
            at=j->stop-width[j->id];
        }
        return left<=first || literals(0);
    }

    template<bool verify,class Word=Id,class Pointer>
    bool visit(Pointer tape, Bytes source,const vector<Id>& width) const {
        return walk(source,width,0,[&](size_t i,Id k) {
            auto p=tape+i*sizeof(Word);
            if constexpr (verify) return read_id<Word>(p)==k;
            else {store_id<Word>(p,k); return true;}
        },[&](size_t i,Bytes part) {
            auto p=tape+i*sizeof(Word);
            if constexpr (verify) return literal_equal<Word>(p,part);
            else {widen<Word>(p,part); return true;}
        });
    }
};
