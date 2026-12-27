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
        const auto& last=row.out.spans[row.out.length-1];
        const U end=last.wire_offset+last.piece.input.size();
        if(result.cuts.empty() || result.cuts.back().stage!=i/2)
            result.cuts.push_back({i/2,end});
        else result.cuts.back().bytes=end;
    }
    for(U d=0;d<=g.g.depth;++d) {
        U high[4]{};
        for(U t=0;t<g.g.n;++t) if(auto* part=g.shells[d].parts[t])
            for(U c=0;c<4;++c) if(part->samples.values[c]) {
                ++result.tracks.first;high[c]=t+1;
            }
        for(auto x:high) result.tracks.second+=x;
    }
    return result;
}
inline Buffer tokenize_gif(Bytes data,Count& count) {
    const auto& graph=program::encode(data);
    count=counts(graph);
    Buffer bytes;
    graph.publication.copy(bytes);
    return bytes;
}
} // namespace cca::field
