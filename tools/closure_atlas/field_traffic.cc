// Track the exact logical objects crossing the field operators. This
// traversal runs separately from the timed pipeline. It observes the
// production layouts, supports and spelling intervals without tracing
// individual machine instructions or claiming physical cache misses.
#include "homestuck_tape.h"
#include "cca/gif_field.h"
#include <bitset>
#include <numeric>
#include <string_view>

namespace {
using namespace hs;
using namespace cca::field;
struct Meter {
    const char* name;
    void add(std::string_view group,std::string_view key,U value) const {
        std::cout<<name<<'\t'<<group<<'\t'<<key<<'\t'<<value<<'\n';
    }
    void packets(std::string_view group,const Planes& src) const {
        U digits=0,excess=0,allocation=0,heads=0;
        for(auto& tracks:src.rows) for(auto& track:tracks) {
            ++heads;
            for(auto* w=track.head;w;w=w->next) {
                digits+=w->size();excess+=w->extra;
                allocation+=(sizeof(Word)+w->size()+w->extra+7)&~U(7);
            }
        }
        add(group,"tracks",heads);add(group,"words",src.words);
        add(group,"digits",digits);add(group,"excess",excess);
        add(group,"packed16",16*src.words+digits+excess);
        add(group,"record_bytes",src.bytes);add(group,"aligned_bytes",allocation);
    }
    void temporal(const Planes& events,const ClockPlan& time) const {
        U rows=0,lanes=0,edges=0,groups=0,mac=0,own=0,coeffs=0;
        Blocks b(events);
        std::vector<U> marks(time.n),bound(time.n);
        const auto walk=[&](U32 t,auto f) {
            for(U32 p=time.addresses[t].parent;p;p=time.addresses[p].parent) {
                const auto& a=time.addresses[p];
                const auto w=time.filters[a.filter][t-a.start-1-(a.depth && t>p)];
                if(w) f(p,w);
            }
        };
        for(U32 t=1;t<time.n;++t) walk(t,[&](auto p,I64 w){bound[p]+=std::abs(w);});
        for(auto& w:time.filters) coeffs+=w.size();
        for(auto& job:b.jobs) {
            for (auto* w:b.view(job)) if(w->tick) {
                own+=w->size();
                marks[w->tick]|=w->mask;
                const U pairs=w->mask|(w->mask>>1);
                const U four=(pairs|(pairs>>2))&0x1111111111111111ULL;
                walk(w->tick,[&](U32 p,I64) {
                    ++edges;
                    groups+=std::popcount(four);
                    mac+=w->size();
                    marks[p]|=w->mask;
                });
            }
            for(auto& m:marks) if(m) {++rows;lanes+=std::popcount(m);m=0;}
        }
        const auto g="time";
        add(g,"blocks",b.jobs.size());add(g,"own",own);add(g,"touched",rows);
        add(g,"candidate_lanes",lanes);add(g,"word_edges",edges);
        add(g,"nonempty_quartet_edges",groups);add(g,"nonzero_products",mac);
        add(g,"weight_count",coeffs);
        add(g,"max_abs_row_sum_q32",*std::max_element(bound.begin(),bound.end()));
        add(g,"depths",time.rows.size());add(g,"node_bytes",sizeof(Projection::Node));
        add(g,"address_bytes",sizeof(ClockPlan::Address));
        add(g,"block_job_bytes",sizeof(Blocks::Job));
    }
    void dictionary(const Forest& f,const Vocab& v,std::span<const U16> ids) const {
        U n=0,total=0,longest=0,marked=0,body=0,support=0,pairs=0,dp=0;
        std::bitset<2048> live;
        Vocab::Scratch scratch;
        for(const auto& s:f.spans) {
            if(s.kind==SPAN_VALUES) body+=s.wire_hi-s.wire_lo;
            if(s.kind==SPAN_SUPPORT) support+=s.wire_hi-s.wire_lo;
            spelling_intervals(f,s,v.method,scratch,[&](auto x,bool text) {
                ++n;total+=x.size();marked+=text*x.size();longest=std::max<U>(longest,x.size());
                if(x.size()<2 || !v.method || v.size<=256) return;
                dp+=x.size();pairs+=x.size()-1;
                for(U i=1;i<x.size();++i) {
                    auto key=v.method==1?Vocab::pair_key(x[i],x[i-1]):Vocab::pair_key(x[i-1],x[i]);
                    live.set(key/32);
                }
            });
        }
        U maxlen=0;
        for(auto id:ids) maxlen=std::max<U>(maxlen,v.word(id).size());
        const auto g="dictionary";
        add(g,"wire",f.wire.size());add(g,"body",body);add(g,"support",support);
        add(g,"metadata",f.wire.size()-body-support);add(g,"intervals",n);
        add(g,"atoms",total);add(g,"marked",marked);add(g,"dp",dp);
        add(g,"longest",longest);add(g,"longest_id",maxlen);
        add(g,"ids",ids.size());add(g,"pair_queries",pairs);
        add(g,"distinct_aligned_pair_lines",live.count());add(g,"pair_bytes",4*v.pairs.size());
        add(g,"edge_bytes",sizeof(Vocab::Edge)*v.arcs.size());
        add(g,"pool_bytes",v.pool.size());add(g,"window_bytes",sizeof(Vocab::State)*v.window());
        add(g,"vocabulary",v.size);add(g,"maxlen",v.max_len);
    }
    void run(const Vocab& v) const {
        auto bytes=read(name);
        auto x=GifReader(bytes).analyze();
        auto& events=x.events;
        Layout layout(x.clock.shape());
        const auto g="source";
        add(g,"octets",bytes.size());add(g,"width",layout.g.w);add(g,"height",layout.g.h);
        add(g,"releases",layout.g.n);add(g,"clock_bytes",x.clock.bytes().size());
        add(g,"rectangles",x.work.rectangles);add(g,"painted",x.work.painted);
        add(g,"changed_quads",x.work.lifted);
        packets("changes",events);
        temporal(events,layout.time);
        auto y=layout.transform<false>(std::move(events));
        packets("projection",y);
        Count count;
        auto f=Transducer::take_wire(serialize(x.clock,layout,std::move(y),count),false);
        auto ids=encode_ids(f,v);
        dictionary(f,v,ids);
    }
};
}
int main(int argc,char** argv) {
    if(argc<3) {std::cerr<<"field-traffic BOOK SOURCE ...\n";return 2;}
    Vocab v;
    if(!v.load_ccv1(read(argv[1]))) throw invalid_argument("dictionary");
    std::cout<<"input\toperator\tquantity\tvalue\n";
    for(int i=2;i<argc;++i) Meter{argv[i]}.run(v);
}
