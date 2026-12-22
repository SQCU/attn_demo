#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace ccc::capacity {
// All durations here are milliseconds. Each point describes one grid,
// not a separate batch at every data or tensor replica.
struct Shape {
    int contexts, length, layers, width, intermediate, vocabulary, memory_width, memory_rows;
    double predictions() const {return double(contexts)*length;}
    double blocks() const {return double(layers)*width*(4.*width+3.*intermediate);}
    double gate() const {return 4.*width*memory_width;}
    double parameters() const {
        return blocks()+gate()+2.*(double(width)*vocabulary+double(memory_width)*memory_rows);
    }
    // Nominal dense products. Causal attention uses T(T+1)/2 query/key pairs.
    // KV prefill projects the last hidden state of each sequence only.
    double flops(bool prefill) const {
        return 2*predictions()*(blocks()+gate()+double(layers)*width*(length+1))+
               2.*width*vocabulary*(prefill?double(contexts):predictions());
    }
    double product_ms(double aggregate_tflops,bool prefill=true) const {
        return flops(prefill)/(aggregate_tflops*1e9);
    }
};
struct ServiceTimes {
    double fresh_ms;           // complete batch, no earlier document available
    double one_window_ms;      // service time per document, persistent queue
    double all_windows_ms;     // same, consuming every target and all scopes
    double targets_per_doc;    // includes the final ragged interval
    double prefill_ms;
    double forward_backward_ms;
    double update_tail_ms;     // effective residual at this operating point
};
struct Policy {
    double readers;            // independent equivalent source engines
    double windows;            // expected windows consumed per document
    int accumulation;
    double model_speed;
    double critical_targets;
};
struct Point {
    double data_ms,prefill_ms,forward_backward_ms,step_ms;
    double effective_batch,readers_at_parity,model_speed_at_parity;
    double batch_efficiency,accumulation_optimum;
};
// Endpoint interpolation is per document. Increasing reuse changes both
// service time and the number of distinct documents required. Only the
// endpoints are observations. Throughput scaling assumes independent readers.
inline Point evaluate(Shape s,ServiceTimes t,Policy p) {
    double m=t.targets_per_doc/s.length;
    double k=std::clamp(p.windows,1.,m);
    double f=m>1?(k-1)/(m-1):0.;
    double source=std::lerp(t.one_window_ms,t.all_windows_ms,f)*s.contexts/k;
    double supply=source/p.readers;
    double prefill=t.prefill_ms/p.model_speed;
    double fb=t.forward_backward_ms/p.model_speed;
    double body=std::max(supply,fb);
    double tail=t.update_tail_ms/p.model_speed;
    double batch=s.predictions()*p.accumulation;
    return {supply,prefill,fb,p.accumulation*body+tail,
            batch,source/prefill,t.prefill_ms/supply,
            p.critical_targets/(batch+p.critical_targets),
            std::max(1.,std::sqrt(tail*p.critical_targets/(body*s.predictions())))};
}
// The tied-embedding Muon record has no vocabulary-sized second head.
inline double projected_targets(double parameters,double reference=524288.,
                                 double reference_parameters=123532032.) {
    return parameters*reference/reference_parameters;
}
} // namespace ccc::capacity
