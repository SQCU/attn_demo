// Apple placement of the generic PathPiece-L transitions and inverse.
// The same lexical predicate and interval grammar remain authoritative.
// All GPU functions come from Mesh AIR. No runtime source compilation.
using Buffer=id<MTLBuffer>;
using Pipeline=id<MTLComputePipelineState>;

using Clock=uint64_t;

inline Clock uptime() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

#include "piece_commands.h"
#include "piece_project.h"

struct Placement {
    // One row for each mixed block. Atom-only blocks need no descriptor.
    struct Block { size_t id, start; };
    vector<Block> blocks;
    size_t size=0;
    void locate(const Pieces& p,Bytes tape,Replay* proof) {
        blocks.clear();
        extra=0;
        const auto& width=p.widths();
        size=tape.size()/sizeof(Id);
        size_t at=0;
        for (;at+16<=size;at+=16) {
            if (proof && !(at%Replay::step)) proof->base[at/Replay::step]=at+extra;
            const char* s=tape.data()+at*sizeof(Id);
            if (literal_group<false>(s,nullptr)) continue;
            blocks.push_back({at,at+extra});
            for (unsigned j=0;j<16;++j)
                extra+=width.at(read_id(s+j*sizeof(Id)))-1;
        }
        tail=at+extra;
        if (proof && !(at%Replay::step)) proof->base[at/Replay::step]=tail;
        extra+=p.expanded_length(tape.substr(at*sizeof(Id)))-(size-at);
    }
    size_t tail=0,extra=0;

    // The presence scan has established that every high plane is zero.
    void literals(Bytes tape,char* dst,size_t& i,size_t& o,size_t stop) const {
        for (;i<stop;i+=16,o+=16) {
            auto x=vld4q_u8(reinterpret_cast<const uint8_t*>(tape.data()+i*sizeof(Id)));
            vst1q_u8(reinterpret_cast<uint8_t*>(dst+o),x.val[0]);
        }
    }
};

struct DeviceTimes {
    Clock index=0,join=0,cpu=0,ane=0,gpu=0,together=0;
    size_t mixed=0,accelerated=0,scan=0,submissions=0;
};

struct PackTimes {
    Clock gpu=0;
    size_t bytes=0,groups=0,revisited=0,direct=0;
};

struct Mesh {
    const Pieces& model;
    id<MTLDevice> device;
    id<MTL4CommandQueue> queue;
    Packet spelling,unpack;
    Projection projected;
    Pipeline choices,expansion,tiling;
    Buffer words,pitch,targets,masks,edges,pairs;
    WordRows rows;
    size_t state_count;
    Clock build_gpu=0,build_ane=0;
    mesh_as4_ane_plan_t* scan=nullptr;
    size_t scan_rows;
    vector<uint16_t> xs,ys;
    // A cursor reads immutable target/mask buffers. Only bulk expansion
    // leases these mutable transfer buffers, one job at a time.
    std::mutex work;
    Placement layout;
    DeviceTimes times;
    Buffer keys,origins,payload;
    Buffer source,lengths,counts,ids;
    PackTimes packing;
    static constexpr size_t tile=65536;

    Buffer buffer(size_t n) const {
        Buffer out=[device newBufferWithLength:n options:MTLResourceStorageModeShared];
        if (!out) throw std::bad_alloc();
        return out;
    }
    Pipeline pipeline(id<MTLLibrary> lib,NSString* symbol) const {
        NSError* err=nil;
        id<MTLFunction> fn=[lib newFunctionWithName:symbol];
        if (!fn) throw std::runtime_error("missing CCC AIR function");
        Pipeline p=[device newComputePipelineStateWithFunction:fn error:&err];
        if (!p) throw std::runtime_error(err.localizedDescription.UTF8String);
        if (p.threadExecutionWidth!=32)
            throw std::runtime_error("CCC AIR requires 32-lane shuffle groups");
        return p;
    }
    // A channel is the unit of independence. Each resident packet has a
    // fixed binding schema and lives across requests of varying sizes.
    Command submit(Pipeline p,std::initializer_list<Buffer> args,size_t n,size_t width=256,size_t offset=0) {
        return (p==expansion ? unpack : spelling).issue(queue,p,args,n,width,offset);
    }

    Mesh(const Pieces& p,Bytes library,size_t m) : model(p),scan_rows(m) {
        @autoreleasepool {
            const auto& machine=p.frontier();
            if (machine.uncached || p.size()>UINT16_MAX)
                throw invalid_argument("whole-ID AIR needs a closed table and 16-bit IDs");
            device=MTLCreateSystemDefaultDevice();
            queue=[device newMTL4CommandQueue];
            if (!queue) throw std::runtime_error("cannot make GPU queue");
            auto data=dispatch_data_create(library.data(),library.size(),nullptr,DISPATCH_DATA_DESTRUCTOR_DEFAULT);
            NSError* err=nil;
            auto lib=[device newLibraryWithData:data error:&err];
            if (!lib) throw std::runtime_error(err.localizedDescription.UTF8String);
            choices=pipeline(lib,@"ccc_choices");
            expansion=pipeline(lib,@"ccc_expand");
            const bool inline_width=p.size()<=4096;
            tiling=pipeline(lib,inline_width ? @"ccc_pack_step" : @"ccc_pack_spans");
            projected.pipe=pipeline(lib,@"ccc_project");
            state_count=machine.table.size();
            size_t stride=(p.size()+63)&~size_t(63);
            pitch=buffer(4);
            *static_cast<Id*>(pitch.contents)=stride;
            words=buffer(17*stride);
            auto w=static_cast<uint8_t*>(words.contents);
            // Padded IDs walk one atom. No winner can equal a padded ID.
            std::fill_n(w,stride,1);
            for (size_t k=0;k<p.size();++k) {
                auto s=p.word(k);
                w[k]=s.size();
                for (size_t i=0;i<s.size();++i) w[(1+i)*stride+k]=s[i];
            }
            const auto& marks=p.interior_pairs();
            pairs=buffer(sizeof(marks));
            std::memcpy(pairs.contents,marks.data(),sizeof(marks));
            edges=buffer(state_count*256*sizeof(Id));
            auto dst=static_cast<Id*>(edges.contents);
            for (unsigned b=0;b<256;++b) {
                auto e=machine.root[b];
                dst[b]=(e.next<<16)|e.winner;
            }
            for (Id r=1;r<state_count;++r) {
                Id* row=dst+r*256;
                std::memcpy(row,dst,256*sizeof(Id));
                machine.changes(r,[&](uint8_t b){
                    auto e=machine.edge(r,b);
                    row[b]=(e.next<<16)|e.winner;
                });
            }
            targets=buffer(state_count*stride*2);
            masks=buffer(state_count*stride/8);
            Packet compiler;
            auto cmd=compiler.issue(queue,choices,{edges,words,pitch,targets,masks},state_count*stride);
            completed(cmd);
            build_gpu=cmd->end-cmd->begin;
            // The live action machine has consumed the unmodified edges.
            // For sealed input, encode (word length - 1) above its 12-bit
            // winner. A root edge always wins a one-byte atom. Only the
            // sparse differences can require a nonzero width field.
            if (inline_width) {
                for (Id r=1;r<state_count;++r)
                    machine.changes(r,[&](uint8_t b) {
                        auto& edge=dst[r*256+b];
                        edge|=(p.widths()[edge&65535]-1)<<12;
                    });
            }
            rows={stride,static_cast<const uint16_t*>(targets.contents),
                         static_cast<const U*>(masks.contents)};
            prepare_scan();
        }
    }
    // Channels share immutable transitions, vocabulary and pipelines. A
    // caller can use its own queue and mutable work buffers independently.
    Mesh(const Mesh& m) : model(m.model), device(m.device), queue([device newMTL4CommandQueue]),
        choices(m.choices),expansion(m.expansion),tiling(m.tiling),words(m.words),
        pitch(m.pitch),targets(m.targets),masks(m.masks),edges(m.edges),pairs(m.pairs),
        rows(m.rows),state_count(m.state_count),scan_rows(m.scan_rows) {
        if (!queue) throw std::runtime_error("cannot make GPU queue");
        projected.pipe=m.projected.pipe;
        @autoreleasepool { prepare_scan(); }
    }
    void prepare_scan() {
        size_t m=scan_rows;
        if (!m) return;
        if (m>tile || m%64) throw invalid_argument("ANE tile needs 64-row units up to 65536");
        xs.resize(m*16);
        ys.resize(m*16);
        uint16_t lower[16*16];
        for (unsigned i=0;i<16;++i)
            for (unsigned j=0;j<16;++j) lower[i*16+j]=f32_to_bf16(j<i);
        Clock start=uptime();
        scan=mesh_as4_ane_create_fp16(lower,int(m),16,0,16);
        if (!scan) throw std::runtime_error("Mesh ANE triangular scan creation failed");
        build_ane=uptime()-start;
    }
    ~Mesh() { if (scan) mesh_as4_ane_destroy(scan); }

    // Count disagreement on actual word transitions, including the residual
    // state reached by each legal action and the cooperative predicate bit.
    auto agreement() const {
        const auto& machine=model.frontier();
        size_t viable=0,different=0,masked=0,overrides=0;
        for (Id r=0;r<state_count;++r) for (Id k=0;k<model.size();++k) {
            auto pos=LastMachine::Position{r,{}};
            bool ok=machine.take(pos,model.word(k))==k;
            size_t i=r*rows.stride+k;
            viable+=ok;
            different+=rows.target[i]!=(ok ? pos.row : UINT16_MAX);
            masked+=((rows.bits[i/64]>>(i%64))&1)!=ok;
            overrides+=rows.target[i]!=rows.target[k];
        }
        return std::make_tuple(state_count*model.size(),viable,different,masked,overrides,
                               machine.exceptions.size(),machine.payload());
    }

    void reserve(size_t n,size_t bytes) {
        if (keys.length<n*16*sizeof(Id)) {
            keys=buffer(n*16*sizeof(Id));
            origins=buffer(n*sizeof(Id));
        }
        if (payload.length<bytes) payload=buffer(bytes);
    }

    // Only mixed blocks enter either device. The GPU writes into a compact
    // transfer buffer. NEON writes literal spans into the private result.
    // The two devices and host touch disjoint writable allocations.
    void execute(Bytes tape,char* result) {
        size_t i=0,o=0;
        const size_t n=layout.blocks.size();
        auto start=[&](size_t j){return layout.blocks[j].start;};
        auto end=[&](size_t j){
            const size_t extra=j+1<n ? start(j+1)-layout.blocks[j+1].id :
                layout.tail-(layout.size&~size_t(15));
            return layout.blocks[j].id+16+extra;
        };
        auto input=[&](size_t j){return tape.data()+layout.blocks[j].id*sizeof(Id);};
        times.mixed=n;
        for (size_t first=0;first<n;first+=tile) {
            @autoreleasepool {
                const size_t stop=std::min(n,first+tile);
                size_t a=std::min(scan_rows,(stop-first)/2);
                const size_t g=(stop-first-a)&~size_t(1);
                size_t length=0;
                for (size_t j=first;j<first+g;++j) length+=end(j)-start(j);
                Command cmd=nullptr;
                if (g) {
                    reserve(g,length);
                    auto to=static_cast<Id*>(keys.contents);
                    auto base=static_cast<Id*>(origins.contents);
                    Id at=0;
                    for (size_t j=first;j<first+g;++j) {
                        std::memcpy(to,input(j),16*sizeof(Id));
                        to+=16;
                        *base++=at;
                        at+=end(j)-start(j);
                    }
                    cmd=submit(expansion,{keys,words,pitch,origins,payload},g*16);
                    times.accelerated+=g;
                    ++times.submissions;
                }
                const auto h=first+g;
                __block int rc=0;
                __block Clock begin=0,finish=0;
                dispatch_group_t group=nullptr;
                if (a) {
                    // Ignore unused output rows of this fixed-size plan.
                    for (size_t j=0;j<a;++j) {
                        auto from=input(h+j);
                        for (unsigned k=0;k<16;++k) {
                            auto id=read_id(from+k*sizeof(Id));
                            xs[16*j+k]=f32_to_bf16(model.widths()[id]-1);
                        }
                    }
                    times.scan+=a;
                    group=dispatch_group_create();
                    dispatch_group_async(group,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
                        @autoreleasepool {
                            begin=uptime();
                            rc=mesh_as4_ane_exec_fp16(scan,xs.data(),ys.data(),16,0,0);
                            finish=uptime();
                        }
                    });
                }
                Clock c0=uptime();
                for (size_t j=first;j<stop;++j) {
                    layout.literals(tape,result,i,o,layout.blocks[j].id);
                    i+=16;
                    o=end(j);
                }
                if (h+a<stop)
                    model.expand(result+start(h+a),Bytes(input(h+a),16*sizeof(Id)));
                Clock c1=uptime();
                times.cpu+=c1-c0;
                if (group) dispatch_group_wait(group,DISPATCH_TIME_FOREVER);
                if (cmd) completed(cmd);
                if (rc) throw std::runtime_error("Mesh ANE triangular scan failed");
                times.ane+=finish-begin;
                if (cmd) {
                    auto t0=cmd->begin,t1=cmd->end;
                    times.gpu+=t1-t0;
                    auto x=std::max({t0,c0,begin}),y=std::min({t1,c1,finish});
                    times.together+=x<y ? y-x : 0;
                }
                Clock join=uptime();
                auto from=static_cast<const char*>(payload.contents);
                for (size_t j=first;j<h;++j) {
                    auto length=end(j)-start(j);
                    std::memcpy(result+start(j),from,length);
                    from+=length;
                }
                for (size_t j=0;j<a;++j) {
                    auto data=input(h+j);
                    char* dest=result+start(h+j);
                    for (unsigned k=0;k<16;++k) {
                        auto s=model.word(read_id(data+k*sizeof(Id)));
                        size_t offset=k+size_t(bf16_to_f32(ys[j*16+k]));
                        if (offset+s.size()>end(h+j)-start(h+j))
                            throw invalid_argument("offset outside mixed block");
                        std::memcpy(dest+offset,s.data(),s.size());
                    }
                }
                times.join+=uptime()-join;
            }
        }
        layout.literals(tape,result,i,o,layout.size&~size_t(15));
        model.expand(result+layout.tail,tape.substr(i*sizeof(Id)));
    }
};

#include "piece_mesh_pack.h"

inline void mesh_bind(py::module_& m,py::class_<Pieces>& p) {
    py::class_<Mesh>(m,"Cooperative")
        .def("channel",[](const Mesh& x){return std::make_unique<Mesh>(x);},
             py::call_guard<py::gil_scoped_release>(),py::keep_alive<0,1>())
        .def("pack",&mesh_pack<Id>)
        .def("pack16",&mesh_pack<uint16_t>)
        .def("sections",[](Mesh& x,Session& io,enclosure::Shape shape,enclosure::Sections rows) {
            py::gil_scoped_release unlock;
            std::lock_guard guard(x.work);
            @autoreleasepool {
                io.shape=std::move(shape);
                io.rows=std::move(rows);
                io.published.clear();
                x.projected.produce(x.device,x.queue,io);
            }
        })
        .def_property_readonly("packing",[](Mesh& x){
            py::gil_scoped_release unlock;
            std::lock_guard guard(x.work);
            auto& t=x.packing;
            return std::make_tuple(t.bytes,t.groups,t.revisited,t.gpu);
        })
        .def("agreement",&Mesh::agreement,py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("layout",[](const Mesh& x){
            return std::map<std::string,size_t>{
                {"threadgroup_limit",x.device.maxThreadgroupMemoryLength},
                {"pair_bytes",x.model.pair_bytes()},
                {"simd",x.choices.threadExecutionWidth},{"stride",x.rows.stride},
                {"next_bytes",x.targets.length},{"mask_bytes",x.masks.length},
                {"byte_edges",x.edges.length},{"interior_bytes",x.pairs.length},
                {"states",x.state_count},{"gpu_table_ns",x.build_gpu},
                {"ane_rows",x.scan_rows},{"ane_setup_ns",x.build_ane}};
        })
        .def_property_readonly("packets",[](Mesh& x){
            py::gil_scoped_release unlock;
            std::lock_guard guard(x.work);
            return std::map<std::string,size_t>{
                {"pack",x.spelling.submitted},{"expand",x.unpack.submitted},
                {"project",x.projected.packet.submitted},{"project_bind",x.projected.packet.rebounds},
                {"pack_bind",x.spelling.rebounds},{"expand_bind",x.unpack.rebounds}};
        })
        .def_property_readonly("last",[](Mesh& x){
            py::gil_scoped_release unlock;
            std::lock_guard guard(x.work);
            auto& t=x.times;
            return std::map<std::string,size_t>{
                {"mixed",t.mixed},{"gpu_blocks",t.accelerated},{"ane_blocks",t.scan},
                {"direct_bytes",x.packing.direct},
                {"project_ns",x.projected.gpu},{"project_occupied",x.projected.occupied},
                {"commands",t.submissions},{"index_ns",t.index},{"join_ns",t.join},
                {"cpu_ns",t.cpu},{"ane_ns",t.ane},{"gpu_ns",t.gpu},{"overlap_ns",t.together}};
        })
        .def("field",[](const Mesh& x,Session& r){
            auto a=std::make_unique<Actions>(x.model,r);
            a->field.table=&x.rows;
            return a;
        },py::keep_alive<0,1>(),py::keep_alive<0,2>())
        .def("expand",[](Mesh& x,py::buffer ids,bool indexed)->py::object {
            auto buf=ids.request();
            std::string saved;
            auto data=stable_ids(buf,ids,saved);
            std::optional<Replay> proof;
            if (indexed) proof.emplace(x.model,ids,data);
            py::gil_scoped_release unlock;
            std::lock_guard guard(x.work);
            x.times={};
            Clock start=uptime();
            x.layout.locate(x.model,data,proof ? &*proof : nullptr);
            x.times.index=uptime()-start;
            py::gil_scoped_acquire acquire;
            auto result=allocate_result(x.layout.size+x.layout.extra);
            auto dest=PyBytes_AS_STRING(result.ptr());
            {
                py::gil_scoped_release run;
                x.execute(data,dest);
            }
            if (proof) return proof->finish(std::move(result));
            return result;
        },py::arg("ids"),py::arg("indexed")=false);
    p.def("cooperate",[](const Pieces& model,py::bytes library,size_t rows){
        Bytes data{PyBytes_AS_STRING(library.ptr()),size_t(PyBytes_GET_SIZE(library.ptr()))};
        py::gil_scoped_release unlock;
        return std::make_unique<Mesh>(model,data,rows);
    },py::keep_alive<0,1>());
}
