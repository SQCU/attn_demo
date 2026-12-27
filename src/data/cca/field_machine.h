// A ready row names a span of occupied sites in the original pages.
// Only its position in a physical submission depends on arrival order.
// Its coefficient addresses and disclosure rank come from the parser.
#pragma once
#include "field_rank.h"

namespace cca::field::program {
struct Machine {
    struct Batch {
        std::span<Square*> members;
        Arena table;
        Projector projector;
        RunStats& cost() {return members.front()->tally.device;}
    };
    Devices* engines;
    const Geometry* geometry;
    struct Member {Square* square;Member* next;};
    struct Ready {
        Machine* machine;
        Size size,sites;
        Member *first,*last;
        static void merge(Ready& a,const Ready& b) {
            a.last->next=b.first;a.last=b.last;
            a.size+=b.size;a.sites+=b.sites;
        }
        bool compatible(const Ready& b) const {return machine==b.machine;}
        bool full() const {
            return sites*sizeof(LiftSite)+size*sizeof(Member)>=hardware().share;
        }
    };
    bool observe;

    void open(Worker&,TimeGrid& grid,Devices& devices,bool audit) {
        engines=&devices;geometry=grid.geometry;observe=audit;
        grid.context=this;
        grid.on_lift=[](void* ctx,Worker& r,Square& s){
            auto& self=*static_cast<Machine*>(ctx);
            auto* member=r.output.make<Member>(&s,nullptr);
            coalesce(r,Kernel::Lift,Ready{&self,1,s.lanes,member,member},[](Worker& w,Ready group){
                auto* b=w.output.make<Batch>();
                auto** members=w.output.array<Square*>(group.size);
                b->members={members,group.size};
                for(auto* p=group.first;p;p=p->next) *members++=p->square;
                auto* machine=group.machine;
                machine->lift(w,*b,group.sites);
            });
        };
    }

    static void publish(Worker& w,Batch& batch) {
        batch.table.retire(w.output);
        for(auto* s:batch.members) {
            s->consumed(w);
            RankPlan::publish(w,*s);
        }
    }
    void project(Worker& w,Batch& b) {
        b.table.retire(w.output);
        b.table.enter(w.output);
        for(auto* s:b.members) for(auto& sig:s->signals) sig.inputs.retire(w.output);
        b.projector.begin(w,*geometry,b.members,b.table,observe,
            [this,&b](Worker& q){contract(q,b);});
    }
    void contract(Worker& w,Batch& b) {
        auto& p=b.projector;
        auto& g=*geometry;
        if(!p.nr) {publish(w,b);return;}
        const Size input=(sizeof(Measurement)+2*sizeof(U64))*p.nr+sizeof(Point)*p.np+sizeof(Quad)*p.packed;
        const auto product=g.wide?Kernel::Wide:Kernel::Project;
        Operation op{product,nullptr,0,p.work};
        op.segments=borrow(w.team->pages(),p.clocks,p.nc,sizeof(ClockRow)/8,8,TILE_I64);
        op.columns=p.np;
        Demand demand{product,p.work,input,(g.wide?8:2)*p.work};
        demand.columns=op.columns;
        engines->rows(w,p.x,p.y,demand,op,Projector::contract,
            [&b,input](Worker& q,const Operation& result) {
                const bool vector=result.engine==Engine::Vector;
                auto& cost=b.cost();
                for(auto* s:b.members) {
                    auto& t=s->tally.device;
                    (vector?t.cpu_products:t.gpu_products)+=s->tally.products;
                }
                if(vector) cost.cpu_wide_lanes+=result.lanes;
                else {
                    cost.gpu_lanes+=result.lanes;
                    cost.q32_slots+=b.projector.capacity;
                    cost.q32_rows+=b.projector.nr;
                    cost.q32_inputs+=input;
                    ++cost.gpu_calls;
                    cost.gpu_ns+=result.ns;
                }
                publish(q,b);
            });
    }
    static void lift_row(const Pages& slab,mesh_tile view,mesh_tile) {
        auto& r=*row<LiftRun>(slab,view,0);
        auto* cells=reinterpret_cast<LiftSite*>(slab.data()+r.offset);
        U32 head=0,mask[3]{},channels[3]{},n[3]{};
        auto* rows=reinterpret_cast<Sample*>(slab.data()+r.target);
        auto* values=reinterpret_cast<Quad*>(slab.data()+r.target+8*r.values);
        const U32 width=std::popcount(r.starts);
        const auto output=r.values?0:rows->source;
        Digits digits[3];
        if(!r.values) for(auto& d:digits) d.begin();
        for(U32 m=r.starts;m;m&=m-1) {
            const auto bit=m&-m,tail=m&(m-1);
            const auto span=r.columns&((tail&-tail)-bit);
            auto& cell=cells[head++];
            auto eval=[&](unsigned t) {
                std::array<int,16> x;
                for(unsigned i=0;i<16;++i) x[i]=U8(cell.pair[i/4]>>(32*t+8*(i%4)));
                return lift_round(lift_linear(x),[](int a,unsigned s){return a>>s;});
            };
            auto a=eval(0),b=eval(1);
            for(unsigned j=0;j<3;++j) {
                Quad quad;
                for(unsigned c=0;c<4;++c) quad[c]=int16_t(b[4*j+c]-a[4*j+c]);
                if(!std::bit_cast<U64>(quad)) continue;
                mask[j]|=span;
                for(auto v:quad) channels[j]+=(v!=0)*std::popcount(span);
                if(r.values) values[j*width+n[j]++]=quad;
                else for(auto m=span;m;m&=m-1)
                    for(U32 c=0;c<4;++c) digits[j].add(std::countr_zero(m),c,quad[c]);
            }
        }
        for(U32 j=0;j<3;++j) {
            const auto at=r.values?byte_offset(slab,values+j*width):
                                output+j*spatial_stride(std::popcount(r.columns));
            if(!r.values) digits[j].pack(slab.data()+at);
            rows[j*r.stride]={r.tick,U16(r.values?(r.starts&mask[j]):0),U16(channels[j]),
                              (at<<16)|mask[j]};
        }
    }
    static void layout(const Pages& slab,mesh_tile x,mesh_tile) {
        const auto& a=*row<LiftLayout>(slab,x,0);
        auto at=[&](Size p){return slab.data()+p;};
        const auto* input=reinterpret_cast<const SiteRun*>(at(a.runs));
        auto* label=reinterpret_cast<Sample*>(at(a.labels));
        auto* front=reinterpret_cast<LiftRun*>(at(a.front));
        auto* back=reinterpret_cast<LiftRun*>(at(a.back));
        auto digits=a.digits;
        U32 left=a.left,right=a.right;
        for(U32 j=0;j<a.count;++j) {
            auto source=input[j];
            U32 width=std::popcount(source.starts);
            bool solo=(a.direct>>j)&1;
            auto i=solo?left:right-width;
            auto* out=solo?front++:--back;
            auto skip=solo?0:2*(3*a.count-j)+3*(a.right-right);
            *out={source.offset,i,source.starts,source.columns,a.labels+j*sizeof(Sample),
                  source.tick,U16(a.count),U16(skip)};
            if(solo) {
                label[j].source=digits;digits+=source.digit_bytes();
                left+=width;
            } else right-=width;
        }
    }
    void lift(Worker& w,Batch& b,Size sites) {
        for(auto* s:b.members) s->dest->pages.enter(w.output);
        if(!sites) {project(w,b);return;}
        b.table.enter(w.output);
        auto& slab=w.team->pages();
        Size n=0,ng=0;
        for(auto* s:b.members) for(auto& sig:s->signals) {
            n+=sig.runs;ng+=sig.groups_count;
        }
        auto* runs=b.table.array<LiftRun>(n);
        auto* map=b.table.array<LiftLayout>(ng);
        U32 left=0,right=U32(sites),columns=0;
        auto* front=runs;
        auto* back=runs+n;
        auto* next=map;
        for(auto* s:b.members) for(auto& sig:s->signals) {
            auto& arena=observe?w.output:s->dest->pages;
            auto digits=sig.digits?byte_offset(slab,arena.get(sig.digits,alignof(RankWord))):0;
            for(auto* p=sig.groups;p;p=p->next) {
                auto a=p->sizes;
                *next++={byte_offset(slab,p->runs.data()),byte_offset(slab,p->labels),
                         digits,byte_offset(slab,front),byte_offset(slab,back),a.direct,
                         left,right,a.count,columns};
                auto count=std::popcount(a.direct);
                front+=count;back-=a.count-count;
                digits+=digit_unit*a.digit_units;
                left+=a.sites-a.temporal;right-=a.temporal;
                columns+=3*ceil_div(a.count,16);
            }
        }
        auto x=borrow(slab,map,ng,sizeof(LiftLayout)/8,8,TILE_I64);
        const auto bytes=ng*sizeof(LiftLayout)+n*(sizeof(SiteRun)+sizeof(LiftRun));
        RowPool::offer(w,Kernel::Layout,layout,x,n,bytes,n*16,
            [this,&b,runs,n,sites,solo=Size(front-runs)](Worker& q) {
                apply_lift(q,b,runs,n,sites,solo);
            },nullptr,columns);
    }
    void apply_lift(Worker& w,Batch& b,LiftRun* runs,Size n,Size sites,Size solo) {
        auto& slab=w.team->pages();
        auto x=borrow(slab,runs,n,4,8,TILE_I64);
        Operation op{Kernel::Lift,nullptr,0,sites};
        op.isolated_rows=solo;
        engines->rows(w,x,{},{Kernel::Lift,sites,n*sizeof(LiftRun)+sites*sizeof(LiftSite),
                             4*lift_nonzeros()*sites},op,lift_row,
          [this,&b](Worker& q,const Operation& result) {
            b.cost().cpu_color+=result.vector_sites;
            b.cost().air_color+=result.lanes-result.tensor_sites-result.vector_sites;
            b.cost().ane_color+=result.tensor_sites;
            b.cost().ane_lanes+=result.planes*engines->spatial;
            if(result.planes) {
                b.cost().ane_calls+=result.planes;
                b.cost().ane_ns+=result.ns;
                b.cost().ane_submit_ns+=result.submit_ns;
                b.cost().gather_ns+=result.gather_ns;
                b.cost().ready_ns+=result.ready_ns;
                b.cost().queue_ns+=result.queue_ns;
                b.cost().reply_ns+=result.reply_ns;
                b.cost().scatter_ns+=result.scatter_ns;
            }
            project(q,b);
        });
    }
};
} // namespace cca::field::program
