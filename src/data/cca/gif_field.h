// Conventional contiguous byte sink and the release cuts. The encoder
// itself publishes ranked views and does not parse its own output.
#pragma once
#include "field_program.h"
#include "field_wire.h"

namespace cca::field {
inline Count counts(const program::Graph& g) {
    Count result;
    const auto& p=g.publication;
    for(U i=0;i<p.n;++i) {
        auto& row=p.layer[i];
        if(!row.values) continue;
        ++result.layers;
        (i&1?result.motion:result.image)+=row.values;
        result.carry_bytes+=row.carry;
    }
    p.cuts([&](U stage,U bytes,U){result.cuts.push_back({stage,bytes});});
    for(U d=0;d<=g.g.depth;++d) {
        const auto& group=g.plan.groups[d];
        result.tracks.first+=group.active_channels;
        result.tracks.second+=group.through;
    }
    return result;
}
} // namespace cca::field
