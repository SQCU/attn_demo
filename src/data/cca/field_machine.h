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
    // Each source interval is a single projection domain. A tensor
    // slice ends between intervals so every child sees all points in
    // its temporal support, with an unchanged logical measurement rank.
    void contract(Worker& w,Batch& b) {
        auto& p=b.projector;
        if(!p.nr) {publish(w,b);return;}
        auto segments=borrow(w.team->pages(),p.clocks,p.nc,sizeof(ClockRow)/8,8,TILE_I64);
        const auto product=geometry->wide?Kernel::Wide:Kernel::Project;
        const ClockRow zero{};
        auto endpoint=[&](Size i)->const ClockRow& {return i?p.clocks[i-1]:zero;};
        auto column=[&](Size i) {
            const auto& a=endpoint(i);return a.column+a.first+a.sources;
        };
        auto grid=[&](Range x,Size bytes) {
            return Devices::row_grid(endpoint(x.hi).targets-endpoint(x.lo).targets,bytes,
                                     p.x.stride_r+p.y.stride_r);
        };
        auto price=[&](Range x) {
            const auto& a=endpoint(x.lo);
            const auto& z=endpoint(x.hi);
            const Size n=z.targets-a.targets;
            if(!n) return Demand{};
            const Size ops=z.operations-a.operations,columns=column(x.hi)-column(x.lo);
            const Size input=(sizeof(Measurement)+2*sizeof(U64))*n+
                             sizeof(Point)*columns+sizeof(Quad)*(z.quads-a.quads);
            Demand d{product,ops,input,(geometry->wide?8:2)*ops};
            d.parallelism=std::min(grid(x,input).groups(),w.team->size());
            d.columns=columns;
            return d;
        };
        auto fit=[&](Range x,Size pitch) {
            Size limit=column(x.lo)+pitch,lo=x.lo,hi=x.hi;
            while(hi-lo>1) {
                auto mid=lo+(hi-lo)/2;
                if(column(mid)<=limit) lo=mid;else hi=mid;
            }
            return Range{x.lo,lo};
        };
        Size* pending=nullptr;
        engines->pool.schedule(Range{0,p.nc},price,fit,
          [](Range& rest,Range prefix){rest.lo=prefix.hi;},
          [&](Range x,Demand d,Router::Route route,bool cut) {
            if(cut) {
                if(!pending) pending=w.output.make<Size>(Size(1));
                std::atomic_ref<Size>(*pending).fetch_add(1,std::memory_order_relaxed);
            }
            const auto& a=endpoint(x.lo);
            const auto& z=endpoint(x.hi);
            const Size terms=z.products-a.products,slots=z.capacity-a.capacity;
            Operation op{product,nullptr,0,d.lanes};
            op.segments=slice(segments,x.lo,0,x.hi-x.lo,segments.cols);
            op.columns=d.columns;
            auto measures=slice(p.x,a.targets,0,z.targets-a.targets,p.x.cols);
            engines->rows(w,measures,p.y,route,op,grid(x,d.bytes),Projector::contract,
                [&b,pending,terms,slots,n=measures.rows,bytes=d.bytes](Worker& q,const Operation& result) {
                    auto& cost=b.cost();
                    auto add=[&](uint64_t& x,uint64_t n) {
                        if(pending) std::atomic_ref<uint64_t>(x).fetch_add(n,std::memory_order_relaxed);
                        else x+=n;
                    };
                    if(result.engine==Engine::Vector) {
                        add(cost.cpu_products,terms);
                        add(cost.cpu_wide_lanes,result.lanes);
                    } else {
                        add(cost.gpu_products,terms);
                        add(cost.gpu_lanes,result.lanes);add(cost.q32_slots,slots);
                        add(cost.q32_rows,n);add(cost.q32_inputs,bytes);
                        add(cost.gpu_calls,1);add(cost.gpu_ns,result.ns);
                    }
                    if(!pending || std::atomic_ref<Size>(*pending).fetch_sub(1,std::memory_order_acq_rel)==1)
                        publish(q,b);
                });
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
        engines->lift_grid(w,x,op,lift_row,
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
