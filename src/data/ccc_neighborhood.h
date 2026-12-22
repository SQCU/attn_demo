#pragma once
#include "ccc_reader.h"
#include <array>
#include <stdexcept>

namespace ccc {
// Keys for the transition FOLLOWING the ID just received. Leading count
// distinguishes a short history from a real leading zero. scope is the
// existing product/depth role of this ID, derivable before consuming it.
struct Neighbors {
    Count serial, enclosure, mixed;
};
struct Suffix {
    Count low=0;
    unsigned size=0;
    Neighbors receive(Word scope,Word id) {
        size=size<3?size+1:3;
        low=((low<<16)|id)&0xffffffffffffULL;
        return {(Count(size)<<48)|low,(Count(scope)<<16)|id,
                (Count(size>=2)<<48)|(Count(scope)<<32)|(low&0xffffffff)};
    }
};

// Separate tables allow two familiar patterns to meet for the first
// time. Weights and table sizes belong to the consumer, never the tape.
template<size_t Width>
struct AdditiveMemory {
    using Row=std::array<float,Width>;
    std::span<const Row> serial,enclosure;
    Row read(Neighbors k) const {
        if (serial.empty() || enclosure.empty()) throw std::invalid_argument("empty address table");
        const auto& s=serial[choose(k.serial,serial.size())];
        const auto& e=enclosure[choose(k.enclosure,enclosure.size())];
        Row result;
        for (size_t i=0;i<Width;++i) result[i]=s[i]+e[i];
        return result;
    }
};
} // namespace ccc
