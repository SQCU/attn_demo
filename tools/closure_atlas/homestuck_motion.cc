// Original GIF transport and the composited field are distinct observations.
// Either is replayable without the other. Uses the shared CCA3 writer and CCV1.
#define HS_ARCHIVE_TAPE
#include "hs_archive.h"
#include "cca/field_wire.h"
#include <chrono>
#include <map>
#include <complex>
#include <iomanip>
#include <sstream>
extern "C" {
#include <libavcodec/avcodec.h>
}

namespace {
using namespace hs;
using namespace cca::field;
struct Source {
    std::string path;
    Clock clock;
    Index ends;
};

// Feed actual descriptor boundaries from the GIF parser. The demuxer's
// convenience clock can clamp a delay. Only the original clock goes on wire.
struct Movie {
    AVCodecContext* ctx=nullptr;
    AVPacket* pkt=av_packet_alloc();
    AVFrame* frame=av_frame_alloc();
    Movie() {
        auto* codec=avcodec_find_decoder(AV_CODEC_ID_GIF);
        ctx=avcodec_alloc_context3(codec);
        if (!ctx || avcodec_open2(ctx,codec,nullptr)<0) throw invalid_argument("GIF codec");
    }
    ~Movie() {av_frame_free(&frame);av_packet_free(&pkt);avcodec_free_context(&ctx);}
    template<class F> void visit(const Source& s,Bytes raw,F handle) {
        Buffer pixels(s.clock.width*s.clock.height*4);
        U lo=0,t=0;
        for (auto hi:s.ends) {
            if (hi<lo || hi>raw.size() || hi-lo>INT_MAX || av_new_packet(pkt,int(hi-lo))<0)
                throw invalid_argument("unreadable descriptor");
            std::memcpy(pkt->data,raw.data()+lo,hi-lo);
            if (avcodec_send_packet(ctx,pkt)<0 || avcodec_receive_frame(ctx,frame)<0 ||
                frame->format!=AV_PIX_FMT_BGRA || U(frame->width)!=s.clock.width ||
                U(frame->height)!=s.clock.height) throw invalid_argument("GIF display");
            for (U y=0;y<s.clock.height;++y)
                std::memcpy(pixels.data()+y*s.clock.width*4,frame->data[0]+y*frame->linesize[0],s.clock.width*4);
            handle(t++,pixels);
            av_frame_unref(frame);
            av_packet_unref(pkt);
            lo=hi;
        }
    }
};

std::vector<Source> sources(const char* roster,const char* gif) {
    std::map<std::string,Source> docs;
    std::ifstream list(roster),table(gif);
    if (!list || !table) throw invalid_argument("missing input list");
    std::string line;
    while (std::getline(list,line)) docs["pack/"+line].path="pack/"+line;
    std::getline(table,line);
    while (std::getline(table,line)) {
        auto sep=line.find('\t');
        auto item=docs.find(line.substr(0,sep));
        if (item==docs.end()) continue;
        auto& d=item->second;
        std::istringstream row(line.substr(sep));
        I64 idx,lo,hi,x,y,w,h,dt,disposal,trans,interlace,loops;
        if (!(row>>idx>>lo>>hi>>x>>y>>w>>h>>dt>>disposal>>trans>>interlace>>loops)
            || U(idx)!=d.ends.size()) throw invalid_argument("GIF index");
        d.ends.push_back(hi);
        d.clock.delay.push_back(dt);
        d.clock.loops=loops;
    }
    std::vector<Source> inputs;
    for (auto& [path,s]:docs) {
        if (s.ends.empty()) throw invalid_argument("missing GIF clock "+path);
        std::ifstream f(path,std::ios::binary);
        U8 h[10];
        if (!f.read(reinterpret_cast<char*>(h),10)) throw invalid_argument("missing "+path);
        s.clock.width=load_le16(h+6);s.clock.height=load_le16(h+8);
        inputs.push_back(std::move(s));
    }
    return inputs;
}

// A second, sample-domain calculation of the real chirplet measurements.
// This runs only for the requested projection report, outside tokenization.
struct Direct {
    U comparisons=0;
    double max_rounding=0;
    void measure(const Layout& p,const Planes& events,const Planes& projected,U& rows) {
        const auto n=p.g.n;
        if (n==1) return;
        Blocks source(events),measurements(projected);
        std::vector<std::array<int32_t,64>> coded(n),inputs(n);
        U lane=0;
        std::vector<double> line(n),dc(n),ac(n);
        auto project=[&](U lo,U hi,U mid,bool detail) {
            double d=0,a=0;
            constexpr double z=std::numbers::pi*2;
            for (U i=lo;i<hi;++i) {
                const double u=(i-lo+.5)/(hi-lo)-.5;
                const auto carrier=std::polar(1.,-z*u*u);
                d+=(dc[i]=std::real(carrier));
                a+=(ac[i]=std::imag(std::polar(1.,z*u)*carrier));
            }
            double norm=0,dot=0;
            for (U i=lo;i<hi;++i) {
                const auto w=detail ? ac[i]-a/d*dc[i] : dc[i];
                if (i>=mid) norm+=w;
                dot+=line[i]*w;
            }
            max_rounding=std::max(max_rounding,std::abs(dot/norm-coded[mid][lane]));
            ++comparisons;
        };
        auto divide=[&](auto&& self,U lo,U hi)->void {
            if (hi-lo<2) return;
            auto mid=lo+(hi-lo)/2;
            project(lo,hi,mid,true);
            self(self,lo,mid);self(self,mid,hi);
        };
        for (U i=0,j=0;i<source.jobs.size();++i) {
            U moving=0;
            auto& job=source.jobs[i];
            const auto block=source.view(job);
            for(auto w:block) if (w->tick) {
                moving|=w->mask;
                w->each([&](U index,int32_t v){inputs[w->tick][index]=v;});
            }
            rows+=std::popcount(moving);
            if (!moving) continue;
            // Join the actual encoded measurements to the independent
            // floating point sample-domain reference at the same ranks.
            while(j<measurements.jobs.size()) {
                const auto& tile=measurements.jobs[j];
                auto encoded=measurements.view(tile);
                if (std::pair(tile.group,encoded[0]->base)>std::pair(job.group,block[0]->base)) break;
                ++j;
                if(tile.group==job.group && encoded[0]->base==block[0]->base)
                    for(auto w:encoded) w->each([&](U index,int32_t v){coded[w->tick][index]=v;});
            }
            for (;moving;moving&=moving-1) {
                lane=std::countr_zero(moving);
                for(U k=1;k<n;++k) line[k]=line[k-1]+inputs[k][lane];
                project(1,n,1,false);
                divide(divide,1,n);
            }
            std::fill(coded.begin(),coded.end(),std::array<int32_t,64>{});
            std::fill(inputs.begin(),inputs.end(),std::array<int32_t,64>{});
        }
    }
};

U persist(const fs::path& path,const program::Publication& pub) {
    if(path.has_parent_path()) fs::create_directories(path.parent_path());
    const U n=pub.id_count*sizeof(U16);
    // A pledged length retains the same frame header and permits a bounded
    // output buffer even for the longest observations in the collection.
    std::unique_ptr<ZSTD_CCtx,decltype(&ZSTD_freeCCtx)> ctx(ZSTD_createCCtx(),ZSTD_freeCCtx);
    if (!ctx) throw std::bad_alloc();
    auto zcheck=[](size_t rc) {
        if (ZSTD_isError(rc)) throw invalid_argument(ZSTD_getErrorName(rc));
        return rc;
    };
    zcheck(ZSTD_CCtx_setParameter(ctx.get(),ZSTD_c_compressionLevel,3));
    zcheck(ZSTD_CCtx_setPledgedSrcSize(ctx.get(),n));
    Buffer z(std::min<U64>(ZSTD_CStreamOutSize(),ZSTD_compressBound(n)));
    std::ofstream f(path,std::ios::binary);
    f.exceptions(std::ios::failbit|std::ios::badbit);
    size_t size=0;
    pub.ids([&](auto view){
        auto slice=view.items;
        IDs little;
        if constexpr(std::endian::native==std::endian::big) {
            little.assign(slice.begin(),slice.end());
            little_endian(little);slice=little;
        }
        ZSTD_inBuffer in={slice.data(),slice.size_bytes(),0};
        const bool final=view.rank+slice.size()==pub.id_count;
        size_t left=0;
        do {
            ZSTD_outBuffer out={z.data(),z.size(),0};
            left=zcheck(ZSTD_compressStream2(ctx.get(),&out,&in,final?ZSTD_e_end:ZSTD_e_continue));
            f.write(reinterpret_cast<const char*>(z.data()),out.pos);
            size+=out.pos;
        } while(in.pos<in.size || (final && left));
    });
    f.close();
    return size;
}
struct Prefix {
    U stage,bytes,tokens;
};
struct Result {
    U support=0,values=0,ids=0,storage=0,wrong=0,key_errors=0,changed=0,rows=0;
    U motion_wire=0,motion_ids=0,metadata_ids=0,placement_ids=0,value_ids=0;
    U exact_clock=0,exact_ids=0,exact_wire=0,exact_changes=0,exact_prefix=0;
    std::vector<Prefix> cuts;
};
// An observation tap for the existing projection and display report. The
// production graph has no reader, reference planes or reconstruction.
Planes observations(const program::Graph& graph,const Shape& g,U& holds) {
    Planes events(g);
    std::vector<U8> live(g.n);
    graph.observations(tiles::Team::local().resume(),[&](U d,U32 t,U base,const program::RankWord& word) {
        live[t]=1;
        word.channels([&](U32 c,U bits,Bytes digits,Bytes carry) {
            events.put(4*d+c,t,base,bits,digits,carry);
        });
    });
    events.finish();
    holds=std::count(live.begin()+1,live.end(),0);
    return events;
}
void measure_roles(const program::Publication& p,Result& r) {
    p.cuts([&](U stage,U bytes,U ids){r.cuts.push_back({stage,bytes,ids});});
    p.visit([&](U id,const program::Role& s) {
        const auto bytes=s.source.size,n=s.words.count;
        if(s.kind==SPAN_SUPPORT) {r.support+=bytes;r.placement_ids+=n;}
        else if(s.kind==SPAN_VALUES) {r.values+=bytes;r.value_ids+=n;}
        else r.metadata_ids+=n;
        if(id!=SIZE_MAX && id%2) {r.motion_ids+=n;r.motion_wire+=bytes;}
    });
    r.ids=p.id_count;
}
void check_replay(const Source& s,Bytes raw,const Vocab& v,const Forest& f,const IDs& ids,
                  const Count& count,const Planes& events,Result& r,bool all_cuts) {
    r.exact_ids=encode_ids(f,v)==ids;
    Field field=detokenize(f);
    r.exact_clock=field.clock==s.clock;
    r.exact_changes=field.changes==events && count.image==field.image && count.motion==field.motion;
    if (all_cuts) for (const auto& c:r.cuts) {
        auto prefix=detokenize_ids(std::span(ids).first(c.tokens),v,false);
        auto actual=detokenize(prefix);
        auto expected=detokenize(f,c.stage);
        if (prefix.wire.size()==c.bytes && actual.changes==expected.changes &&
            actual.clock==expected.clock && std::ranges::equal(encode_ids(prefix,v),std::span(ids).first(c.tokens)))
            ++r.exact_prefix;
    }
    Displays player(field);
    Buffer key;
    Movie().visit(s,raw,[&](U t,const Buffer& ref) {
        if (!player.next() || player.pixels.size()!=ref.size()) throw invalid_argument("display geometry");
        const auto& display=player.pixels;
        if (!t) key=display;
        for (size_t i=0;i<ref.size();++i) {
            r.wrong+=display[i]!=ref[i];
            r.key_errors+=key[i]!=ref[i];
        }
    });
}

std::string describe(const Source& s,const Vocab& book,const fs::path& folder,bool direct,
                     Bytes raw,const program::Graph& graph) {
    const auto rows=graph.source.height,cols=graph.source.width,n=graph.source.size;
    const Shape g(rows,cols,n);
    U holds=0,runs=0,skipped=0;
    auto events=observations(graph,g,holds);
    auto count=counts(graph);
    auto stats=graph.report();
    for(auto* f=graph.source.head;f;f=f->next) {runs+=f->runs;skipped+=f->skipped;}
    const auto indices=graph.source.indices;
    const U weights=graph.g.filter_words;
    U pairs=0;
    for(U i=0;i<n-1;++i) pairs+=graph.g.pivot[i].depth;
    Direct audit;
    Result r;
    const U wire_bytes=graph.publication.wire_bytes;
    measure_roles(graph.publication,r);
    r.changed=events.count-count.image;
    auto path=folder/(s.path+".u16.zst");
    r.storage=persist(path,graph.publication);
    const auto ids=recover(path);
    const auto forest=detokenize_ids(ids,book,false);
    r.exact_wire=forest.is_strict_valid() && wire_bytes==forest.wire.size();
    graph.publication.bytes([&](auto view) {
        if(r.exact_wire) r.exact_wire=std::ranges::equal(view.items,
            Bytes(forest.wire).subspan(view.rank,view.items.size()));
    });
    if(direct) {
        Field observed(s.clock);
        auto coded=measurements(observed,forest);
        audit.measure(observed.layout,events,coded,r.rows);
    } else {
        Blocks source(events);
        for(auto& j:source.jobs) {
            U moving=0;
            for(auto* w:source.view(j)) if(w->tick) moving|=w->mask;
            r.rows+=std::popcount(moving);
        }
    }
    check_replay(s,raw,book,forest,ids,count,events,r,direct);
    std::ostringstream o;
    o<<s.path<<"\tok";
    for (U n:{g.w,g.h,g.n,g.n*g.row_size(),holds,r.changed,r.rows,count.image,count.motion,
              U(count.cuts.size()),count.layers,wire_bytes,r.support,r.values,r.ids,r.exact_clock,
              r.exact_wire,r.exact_ids,r.key_errors,r.wrong,r.exact_changes,U(raw.size()),indices,
              skipped,stats.restored,runs,stats.painted,stats.lifted,stats.packets,count.carry_bytes,
              r.storage,audit.comparisons,r.exact_prefix,events.octets(),r.motion_wire,r.motion_ids,
              r.metadata_ids,r.placement_ids,r.value_ids})
        o<<'\t'<<n;
    const auto [active,prior]=events.tracks();
    o<<'\t'<<std::setprecision(12)<<audit.max_rounding;
    for(U n:{active,prior,count.tracks.first,count.tracks.second,weights,pairs}) o<<'\t'<<n;
    o<<'\t';
    for (auto c:r.cuts) o<<c.stage<<"/"<<c.bytes<<"/"<<c.tokens<<",";
    o<<'\n';
    return o.str();
}
// A cut consumes an actual prefix of saved IDs. Measure after inverse
// temporal lifting and spatial synthesis on each original display.
int cuts(const Vocab& v,const fs::path& tape,const fs::path& original,const char* path) {
    const auto ids=recover(tape);
    const auto f=detokenize_ids(ids,v,false);
    Count spans;
    for (const auto& e:f.enclosures) if (e.parent==0) {
        Bytes m=Bytes(f.wire).subspan(e.meta_lo,e.meta_hi-e.meta_lo);
        auto d=read_int(m)/2;
        if (spans.cuts.empty() || spans.cuts.back().stage!=d) spans.cuts.push_back({d,e.wire_hi});
        else spans.cuts.back().bytes=e.wire_hi;
    }
    Result r;
    U n=0,bytes=0;
    for(auto c:spans.cuts) {
        while(bytes<c.bytes && n<ids.size()) bytes+=v.word(ids[n++]).size();
        if(bytes==c.bytes) r.cuts.push_back({c.stage,bytes,n});
    }
    for (auto boundary:r.cuts) {
        auto prefix=std::span(ids).first(boundary.tokens);
        auto field=detokenize(detokenize_ids(prefix,v,false));
        Displays player(field);
        Buffer reference(field.layout.g.row_size());
        std::ifstream full(original,std::ios::binary);
        full.exceptions(std::ios::badbit|std::ios::failbit);
        U sse=0,diff=0;
        while (player.next()) {
            full.read(reinterpret_cast<char*>(reference.data()),reference.size());
            for (U i=0;i<reference.size();++i) {
                int d=int(player.pixels[i])-reference[i];
                sse+=d*d;
                diff+=d!=0;
            }
        }
        std::cout<<path<<'\t'<<boundary.stage<<'\t'<<boundary.bytes<<'\t'<<boundary.tokens
                 <<'\t'<<field.image<<'\t'<<field.motion<<'\t'<<sse<<'\t'<<diff<<'\t'
                 <<field.layout.g.row_size()*field.layout.g.n<<'\n';
    }
    return 0;
}
int replay(const Vocab& v,const fs::path& path,std::string_view beam) {
    U through=UINT64_MAX,stop=UINT64_MAX;
    if (beam.starts_with("prefix:")) stop=std::stoull(std::string(beam.substr(7)));
    else if (beam=="ids") return present(recover(path),v,beam);
    else if (beam!="full" && beam!="key") through=std::stoull(std::string(beam));
    auto readback=[&]() {
        if (path!="-") return tape::replay(tape::Reader(path),v,stop);
        IDTransducer tx(&v,false);
        IDs buf((ZSTD_DStreamOutSize()+1)/2);
        while (stop && std::cin) {
            std::cin.read(reinterpret_cast<char*>(buf.data()),std::min<U>(buf.size(),stop)*2);
            if (std::cin.gcount()%2) throw invalid_argument("incomplete U16 action");
            little_endian(buf);
            auto n=U(std::cin.gcount()/2);
            tx.push_ids(std::span(buf).first(n));
            stop-=n;
        }
        return std::move(tx).finish();
    };
    Field field=detokenize(readback(),through,beam=="key");
    const auto& c=field.clock;
    std::cerr<<c.width<<" "<<c.height<<" BGRA8 loops="<<c.loops<<" delay_unit="
             <<c.unit_num<<"/"<<c.unit_den<<" delays=";
    for (auto d:c.delay) std::cerr<<d<<" ";
    std::cerr<<"\n";
    Displays player(field);
    while (player.next())
        std::cout.write(reinterpret_cast<const char*>(player.pixels.data()),player.pixels.size());
    return 0;
}
}
int main(int argc,char** argv) {
    if (argc<5) {
        std::cerr<<"hsmotion cuts BOOK INPUT.u16.zst REFERENCE.bgra NAME\n"
                    "hsmotion tokenize BOOK FILE.gif OUT.u16.zst\n"
                    "hsmotion encode BOOK ROSTER GIF_TSV OUT THREADS [direct]\n"
                    "hsmotion replay BOOK INPUT.u16.zst|- full|key|STAGE|prefix:IDS|ids > frames.bgra\n";
        return 2;
    }
    Vocab v;
    if (!v.load_ccv1(read(argv[2]))) throw invalid_argument("CCV1 dictionary");
    if (std::string_view(argv[1])=="replay") return replay(v,argv[3],argv[4]);
    if (std::string_view(argv[1])=="cuts" && argc==6) return cuts(v,argv[3],argv[4],argv[5]);
    if (std::string_view(argv[1])=="tokenize") {
        tape::Mapping input(argv[3]);
        input.prefetch();
        auto raw=input.bytes();
        const auto& p=program::encode({raw,&v},{program::Sink::DictionaryIDs}).publication;
        auto stored=persist(argv[4],p);
        std::cerr<<p.wire_bytes<<" CCC bytes, "<<p.id_count<<" IDs, "<<stored<<" disk bytes\n";
        return 0;
    }
    if (argc<7) return 2;
    auto docs=sources(argv[3],argv[4]);
    const fs::path root=argv[5];
    fs::create_directories(root);
    std::ofstream stats(root/"motion.tsv");
    stats.exceptions(std::ios::failbit|std::ios::badbit);
    stats<<"path\tstatus\twidth\theight\tframes\tbgra_bytes\tholds\tchange_events\tmoving_rows\timage_values\tmotion_values"
           "\tstages\tsections\twire_bytes\tsupport_bytes\tvalue_bytes\tids\texact_clock\texact_wire\texact_ids"
           "\tkey_only_wrong\twrong\texact_changes\tgif_bytes\tindices\ttransparent\trestored\truns"
           "\tpainted\tlifted_quads\toccupied_packets\texcess_bytes\tzstd_id_bytes\tdirect_projections\tverified_cuts\tsparse_update_bytes"
           "\tmotion_wire\tmotion_ids\tmetadata_ids\tplacement_ids\tvalue_ids\tmax_direct_error"
           "\tevent_tracks\tthrough_last_event\tcoefficient_tracks\tthrough_last_coefficient"
           "\tfilter_weights\tancestor_pairs\tstage_wire_id_prefixes\n";
    std::vector<std::string> rows(docs.size());
    tiles::Requests requests(std::stoul(argv[6]));
    struct Active {
        tape::Mapping input;
        const program::Graph* graph;
    };
    auto active=std::make_unique<Active[]>(requests.capacity());
    requests.stream(docs.size(),[&](tiles::Team& team,size_t slot,size_t j){
        auto& a=active[slot];
        a.input.open(docs[j].path);
        a.input.prefetch();
        a.graph=&program::issue({a.input.bytes(),&v,true},{program::Sink::Paired},team);
    },[&](tiles::Team&,size_t slot,size_t j,std::exception_ptr failure) {
        try {
            if(failure) std::rethrow_exception(failure);
            auto& a=active[slot];
            rows[j]=describe(docs[j],v,root,argc>7 && std::string_view(argv[7])=="direct",
                             a.input.bytes(),*a.graph);
        }
        catch (const std::exception& e) {rows[j]=docs[j].path+"\t"+e.what()+"\n";}
    });
    for(const auto& row:rows) stats<<row;
    tiles::devices().pool.report([](const char* field,auto amount) {
        std::cerr<<field<<'\t'<<amount<<'\n';
    });
}
