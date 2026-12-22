// Factor grammar fit and lexical consistency. Only a word ending in an
// interval without a universal reset may require a joint witness search.
// A device can materialize a complete spelling transition per ID.
// The owner keeps both immutable views alive for each bound cursor.
struct WordRows {
    size_t stride;
    const uint16_t* target;
    const U* bits;
};

struct LiveRow {
    vector<U> bits;
    size_t count=0;
    bool has(Id i) const {
        return i/64<bits.size() && ((bits[i/64]>>(i%64))&1);
    }
    void set(Id i,bool on) {
        U bit=U(1)<<(i%64);
        U& x=bits[i/64];
        count-=bool(x&bit);
        if (on) x|=bit;
        else x&=~bit;
        count+=on;
    }
    void intersect(const LiveRow& other) {
        count=0;
        for (size_t i=0;i<bits.size();++i) {
            bits[i]&=other.bits[i];
            count+=std::popcount(bits[i]);
        }
    }
};

inline bool consume_word(Bytes word,bool raw,Interval initial,Interval& h,size_t& paid) {
    for (uint8_t b : word) {
        auto r=h.consume(b,raw,3);
        if (r==Interval::invalid) return false;
        if (r!=Interval::more) {++paid;h=initial;}
    }
    return true;
}

struct ShapeChoices {
    vector<LiveRow> fits;
    vector<Id> pending;
};

#include "piece_check.h"

struct ActionStore {
    struct Once {
        std::once_flag built;
        LiveRow row;
    };
    using Key=std::tuple<bool,U,U,U,U>;
    const Pieces& pieces;
    const LastMachine& machine;
    vector<Once> spelling;
    std::mutex lock;
    std::map<Key,std::shared_ptr<const ShapeChoices>> shapes;
    std::array<unsigned,257> unused{};
    std::array<vector<Id>,256> starts;
    std::once_flag minimized;
    std::unique_ptr<CheckRows> checks;

    const CheckRows& verifier() {
        std::call_once(minimized,[&]{ checks=std::make_unique<CheckRows>(pieces,machine,starts); });
        return *checks;
    }

    explicit ActionStore(const Pieces& p)
        : pieces(p),machine(p.frontier()),spelling(machine.table.size()) {
        std::array<bool,256> used{};
        for (Id i=0;i<p.size();++i) starts[uint8_t(p.word(i)[0])].push_back(i);
        for (Id i=256;i<p.size();++i)
            for (uint8_t b : p.word(i).substr(1)) used[b]=true;
        for (size_t i=0;i<256;++i) unused[i+1]=unused[i]+!used[i];
    }
    bool independent(Interval h,bool raw) const {
        const U top=std::min<U>(h.hi,raw ? 255 : 127);
        return h.lo<=top && unused[top+1]>unused[h.lo];
    }
    LiveRow canonical(const LastMachine::Position& pos,const WordRows* fast) {
        if (fast) {
            const U* p=fast->bits+pos.row*(fast->stride/64);
            LiveRow row;
            row.bits.assign(p,p+fast->stride/64);
            return row; // intersect computes the count
        }
        auto build=[&](LiveRow& row){
            row.bits.assign((pieces.size()+63)/64,UINT64_MAX);
            if (pieces.size()%64) row.bits.back()=(U(1)<<(pieces.size()%64))-1;
            row.count=pieces.size();
            auto decide=[&](Id i) {
                auto s=pos;
                if (machine.take(s,pieces.word(i))!=i) row.set(i,false);
            };
            if (pos.row==none)
                for (Id i=0;i<pieces.size();++i) decide(i);
            else machine.changes(pos.row,[&](uint8_t b){ for (Id i:starts[b]) decide(i); });
        };
        if (pos.row==none) {
            LiveRow row;
            build(row);
            return row;
        }
        auto& slot=spelling[pos.row];
        std::call_once(slot.built,build,std::ref(slot.row));
        return slot.row;
    }
    std::shared_ptr<const ShapeChoices> digits(bool raw,Interval initial,Interval h) {
        Key key{raw,initial.lo,initial.hi,h.lo,h.hi};
        std::lock_guard guard(lock);
        if (auto i=shapes.find(key);i!=shapes.end()) return i->second;
        auto out=std::make_shared<ShapeChoices>();
        auto& masks=out->fits;
        const size_t words=(pieces.size()+63)/64;
        masks.resize(pieces.limit()+1);
        for (auto& m:masks) m.bits.resize(words);
        for (Id i=0;i<pieces.size();++i) {
            Interval end=h;
            size_t paid=0;
            if (!consume_word(pieces.word(i),raw,initial,end,paid)) continue;
            masks[paid+(end!=initial)].set(i,true);
            if (!independent(end,raw)) out->pending.push_back(i);
        }
        for (size_t j=1;j<masks.size();++j) {
            // Each word belongs to precisely one minimum completion count.
            masks[j].count+=masks[j-1].count;
            for (size_t i=0;i<words;++i) masks[j].bits[i]|=masks[j-1].bits[i];
        }
        // Only observed scalar intervals need rows. Bound retained space
        // even when successive declarations use different 64-bit bounds.
        const size_t capacity=(16u<<20)/(masks.size()*words*sizeof(U)+
                                         pieces.size()*sizeof(Id)+sizeof(ShapeChoices));
        if (shapes.size()>capacity) shapes.clear();
        shapes.emplace(key,out);
        return out;
    }
};

ActionStore& Pieces::actions() const {
    std::call_once(prepared,[&]{ store=std::make_shared<ActionStore>(*this); });
    return *store;
}
