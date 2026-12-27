#pragma once
#include "homestuck_counts.h"
#include "cca/field_tape.h"

namespace hs {
using cca::tape::IDs;
using cca::tape::recover;
using cca::tape::little_endian;

inline int present(IDs ids,const Vocab& v,std::string_view request) {
    if (request=="wire") {
        auto f=detokenize_ids(ids,v,false);
        std::cout.write(reinterpret_cast<const char*>(f.wire.data()),f.wire.size());
    } else {
        if (request=="scopes") replay_scopes(ids,ids,v);
        little_endian(ids);
        std::cout.write(reinterpret_cast<const char*>(ids.data()),ids.size()*sizeof(U16));
    }
    return 0;
}
} // namespace hs
