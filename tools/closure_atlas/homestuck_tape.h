#pragma once
#include "homestuck_counts.h"
#include "cca/field_tape.h"

namespace hs {
using cca::tape::IDs;
using cca::tape::recover;
using cca::tape::little_endian;

// The same comparison consumes original fields and archived observations.
// Read an independent action stream at exactly the window cursor's cuts.
struct WindowMetric {
    U64 ids=0,run_bytes=0,reads=0,active=0,x=0,y=0,scope=0,mask=0,cut=0,wire=0;
    U64 prefix=0,last=0;
    template<class Read> void observe(tape::Window& w,const Vocab& book,U64 capacity,
                                      tape::Cut boundary,U64 bytes,Read read) {
        ids=w.pairs+1;
        prefix=ids;
        auto& a=tiles::Team::local().resume().temporary;
        auto mark=a.mark();
        capacity=std::min(w.pairs,capacity);
        auto* inputs=a.array<U16>(capacity);
        auto* targets=a.array<U16>(capacity);
        auto* keys=a.array<U16>(capacity);
        auto* reference=a.array<U16>(capacity+1);
        auto* weights=a.array<float>(capacity);
        U16 current=0;
        read(std::span<U16>(&current,1));
        IDTransducer replay(&book,false);
        for(U64 pos=0;pos<w.pairs;) {
            auto n=std::min(capacity,w.pairs-pos);
            w.copy({inputs,n},{targets,n},{keys,n},{weights,n});
            reference[0]=current;
            read(std::span<U16>(reference+1,n));
            ++reads;
            // The cut belongs to a prefix of the source, even when it
            // falls strictly inside a training window.
            auto compare=[&](U64 start,U64 length) {
                replay.push_spans({reference+start,length},
                    [&](size_t i,size_t count,U16 key,U64,bool) {
                        for(auto k=start+i;k<start+i+count;++k) scope+=keys[k]!=key;
                    });
            };
            if(pos<boundary.ids && boundary.ids<=pos+n) {
                auto count=boundary.ids-pos;
                compare(0,count);
                cut+=replay.wire_size()!=boundary.wire;
                compare(count,n-count);
            } else compare(0,n);
            for(U64 i=0;i<n;++i) {
                if(inputs[i]!=reference[i]) {++x;prefix=std::min(prefix,pos+i);}
                y+=targets[i]!=reference[i+1];
                mask+=weights[i]!=float(pos+i+1>=boundary.ids);
                active+=weights[i]!=0;
            }
            current=reference[n];
            pos+=n;
            if(pos==w.pairs && targets[n-1]!=current) {last=1;prefix=std::min(prefix,pos);}
        }
        replay.push_id(current);
        wire+=replay.wire_size()!=bytes;
        a.restore(mark);
    }
};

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
