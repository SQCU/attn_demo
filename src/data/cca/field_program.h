// One field transformation. Input, page lifetimes and sink choice are
// explicit operands. No intermediate CCC document crosses this boundary.
#pragma once
#include "field_machine.h"

namespace cca::field::program {
struct Release {
    Bytes source;
    const Vocab* dictionary=nullptr;
    bool observe=false;
};
struct Graph {
    Source source;
    Geometry g;
    TimeGrid grid;
    RankPlan plan;
    Machine machine;
    Publication publication;
    Size clock_size;

    void disclose_clock(Worker& w) {
        auto& pub=publication;
        const auto& [head,frame,width,height,background,loops,size,indices]=source;
        auto* b=w.output.array<U8>(32+3*Size(size));
        auto* p=b;
        for(U32 v:{width,height,size,loops,1u,100u}) p=number(p,v);
        for(auto* f=head;f;f=f->next) p=number(p,f->delay);
        static constexpr U8 tag[]={'H','C','0','1'};
        clock_size=Size(p-b);
        pub.root.put(w,SPAN_HEADER,{kMagic,4});
        // The positive clock numerator already proves nonempty payload.
        // Inherited scopes do not require the finished body.
        pub.root.header(w,clock_size,0,tag,false,true);
        pub.root.payload(w,{b,clock_size});
        for(Size i=1;i<=pub.n+1;++i) pub.at(i).key=pub.root.key;
        pub.end.close(w);
        pub.root.commit(w);
        pub.end.commit(w);
    }
    void start(Worker& w,Release release,Sink sink,Devices& devices) {
        source.parse_view(w.output,release.source);
        g.build(w.output,source.width,source.height,source.size);
        grid.plan(w,source,g);
        machine.open(w,grid,devices,release.observe);
        publication.open(w,g.layers,release.dictionary,sink);
        disclose_clock(w);
        plan.build(w,grid,publication,clock_size);
        grid.expand(w);
    }
    Metrics report() const {
        Metrics result{};
        for(auto* space=grid.first;space;space=space->parent)
            for(U32 y=0;y<space->rows;++y) {
                const auto& line=space->lines[y];
                for(U32 x=0;x<line.n;++x) result+=line.slots[x].tally;
            }
        // Each measurement writes an eight-byte rank pointer and its
        // four-byte length receipt, including empty results.
        result.device.q32_outputs=(sizeof(U64)+sizeof(U32))*result.device.q32_rows;
        for(U32 d=0;d<=g.depth;++d) {
            result.packets+=plan.groups[d].occupied;
            result.device.q32_outputs+=plan.groups[d].air_payload;
        }
        return result;
    }
    // The independent projection report consumes changes in tick,
    // spatial-rank order. Only that consumer requests these references.
    template<class F> void observations(Worker& w,F visit) const {
        struct Ref {U32 tick;U64 base;const RankWord* word;};
        Team::Scratch scratch(*w.team);
        auto result=w.output.array<std::span<const Ref>>(g.depth+1);
        for(U32 d=0;d<=g.depth;++d) {
            const auto& group=plan.groups[d];
            Size n=0;
            for(Size i=0;i<group.rows;++i) n+=group.grid[i]->observed.size();
            auto* items=w.output.array<Ref>(n);
            Size used=0;
            for(Size i=0;i<group.rows;++i) {
                const auto& row=*group.grid[i];
                for(const auto& v:row.observed)
                    if(v.bytes) items[used++]={v.tick,row.interval.base,&v.word()};
            }
            Order::by_key(w,w.output,items,used,std::bit_width(g.n-1),
                [=](Worker&,Ref* sorted){result[d]={sorted,used};});
        }
        w.team->finish();
        for(U32 d=0;d<=g.depth;++d)
            for(const auto& r:result[d]) visit(d,r.tick,r.base,*r.word);
    }
};

inline const Graph& issue(Release input,Sink sink,Team& team) {
    if(sink.spelling() && !input.dictionary) throw std::invalid_argument("dictionary required for ID sink");
    auto& engine=tiles::devices();
    auto& w=team.begin(sink.kind==Sink::TrainingWindow?&sink.window->retained.pages():nullptr);
    auto* graph=w.output.make<Graph>();
    team.share(engine.supply);
    w.submit(w.id,[graph,input,sink,&engine](Worker& lane){graph->start(lane,input,sink,engine);});
    return *graph;
}
inline const Graph& encode(Release input,Sink sink,Team& team=Team::local()) {
    auto& graph=issue(input,sink,team);
    team.finish();
    return graph;
}
} // namespace cca::field::program
