// Original GIF transport and the composited field are distinct observations.
// Either is replayable without the other. Uses the shared CCA3 writer and CCV1.
#include "homestuck_counts.h"
#include "cca/field_chirplet.h"
#include <atomic>
#include <chrono>
#include <map>
#include <memory>
#include <optional>
#include <mutex>
#include <sstream>
#include <thread>
extern "C" {
#include <libavcodec/avcodec.h>
}

namespace {
using namespace hs;
using namespace cca::field;
using IDs=std::vector<U16>;
struct Clock {
    U width=0,height=0;
    std::vector<U> delay;
    I64 loops=-1;
    bool operator==(const Clock&) const=default;
    Shape shape() const {return Shape(height,width,4,delay.size());}
    Buffer bytes() const {
        Buffer x;
        for (auto v:{width,height,U(delay.size()),U(loops+1)}) append_varint(v,x);
        for (U t:delay) append_varint(t,x);
        return x;
    }
};
U read_int(Bytes& b) {
    U v=0;
    for (U shift=0;shift<64&&!b.empty();shift+=7) {
        U8 x=b.front();
        b=b.subspan(1);
        v|=U(x&127)<<shift;
        if (x<128) return v;
    }
    throw invalid_argument("incomplete source coordinate");
}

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

struct Result {
    cca::field::Counts counts;
    U wire=0,ids=0,stages=0,occ_bytes=0,val_bytes=0,changed_channels=0,different=0,key_errors=0;
    bool clock=false,tiles=false,exact_wire=false;
    std::string cuts;
};
Buffer field_wire(const Source& source,Bytes raw,Result& r,bool compare_direct) {
    const auto g=source.clock.shape();
    Analysis a(g);
    Movie().visit(source,raw,[&](U,Buffer& x){a.push(x);});
    Buffer wire(kMagic,kMagic+4);
    const auto clock=source.clock.bytes();
    const std::array<U8,4> bgra{'B','G','R','A'};
    EnclosureSpec root;
    root.has_extent=true;root.extent=clock.size();root.bit_width=8;
    root.meta=bgra;root.raw_bytes=clock;
    const auto env=append_enclosure(root,{},wire,true);
    U last=UINT64_MAX;
    std::ostringstream cuts;
    auto cut=[&] {
        if (last==UINT64_MAX) return;
        cuts<<(r.stages ? "," : "")<<last<<"/"<<wire.size();
        ++r.stages;
    };
    a.sections([&](const Frontier& f,U stage,bool moving,U k,const Section& b) {
        if (last!=stage) {cut();last=stage;}
        // Only occupied sections appear. The coordinate is ordinary inherited
        // metadata. Titles and clocks never select another vocabulary.
        Buffer role{U8(moving?'M':'I')};
        append_varint(stage,role);
        if (moving) append_varint(k,role);
        EnclosureSpec e;
        e.meta=role;e.has_extent=true;e.extent=f.size;
        e.bit_width=g.width(moving);e.is_signed=true;
        e.sparse_sites=b.sites;e.sparse_values=b.values;
        append_enclosure(e,env,wire);
    },compare_direct);
    cut();
    r.cuts=cuts.str();
    r.counts=a.count;
    wire.push_back(kClose);
    return wire;
}

struct Field {
    Clock clock;
    std::optional<Synthesis> synth;
    // Restrict at the declared frontier. A key-only beam simply omits all M.
    Field(const Forest& f,U through,bool key_only) {
        if (!f.is_strict_valid()) throw invalid_argument("incomplete field");
        Index sites;
        std::vector<I64> q;
        for (const auto& span:f.spans) if (span.kind==SPAN_SUPPORT) {
            const auto& e=f.enclosures.at(span.owner);
            auto m=Bytes(f.wire).subspan(e.meta_lo,e.meta_hi-e.meta_lo);
            sites.clear();
            if (!f.support_words(span,[&](U base,U mask) {
                for (auto v=mask;v;v&=v-1) sites.push_back(base+std::countr_zero(v));
                return true;
            })) throw invalid_argument("invalid support");
            if (sites.size()!=span.data_hi-span.data_lo || !(e.mark&BIT_VALUES))
                throw invalid_argument("missing coefficient");
            q.resize(sites.size());
            unpack_values(f.wire.data()+span.wire_hi,q.size(),e.val_spec,q.data());
            if (span.owner==0) {
                if (m.size()!=4 || std::memcmp(m.data(),"BGRA",4)) throw invalid_argument("field profile");
                Buffer raw(e.extent,0);
                for (size_t i=0;i<sites.size();++i) raw.at(sites[i])=U8(q[i]);
                Bytes b=raw;
                clock.width=read_int(b);clock.height=read_int(b);
                const U n=read_int(b);
                clock.loops=I64(read_int(b))-1;
                for (U i=0;i<n;++i) clock.delay.push_back(read_int(b));
                if (!b.empty()) throw invalid_argument("extra clock data");
                synth.emplace(clock.shape());
            } else {
                if (m.empty() || (m[0]!='M' && m[0]!='I') || e.parent!=0 || !synth)
                    throw invalid_argument("unbound field");
                bool moving=m[0]=='M';
                m=m.subspan(1);
                const U d=read_int(m),k=moving ? read_int(m) : 0;
                const auto& g=synth->g;
                if (!m.empty() || d>=g.depth || k>=Shape::end(g.fs,d) ||
                    e.extent!=g.shell(d,moving,k).size || !spec_is_signed(e.val_spec))
                    throw invalid_argument("field geometry");
                if (d<=through && !(moving && key_only)) synth->apply(d,moving,k,sites,q);
            }
        }
        if (!synth) throw invalid_argument("missing clock");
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

void post(const Source& s, const IDs& ids, const Vocab& v, Result& r,Bytes raw,Bytes wire) {
    auto f=detokenize_ids(ids,v,false);
    r.exact_wire=std::ranges::equal(f.wire,wire);
    r.tiles=encode_ids(f,v)==ids;
    for (const auto& a:f.spans) {
        if (a.kind==SPAN_SUPPORT) r.occ_bytes+=a.wire_hi-a.wire_lo;
        if (a.kind==SPAN_VALUES) r.val_bytes+=a.wire_hi-a.wire_lo;
    }
    Field field(f,UINT64_MAX,false);
    r.clock=field.clock==s.clock;
    const auto& counts=field.synth->count;
    if (r.counts.image!=counts.image || r.counts.motion!=counts.motion)
        throw invalid_argument("coefficient mismatch");
    Buffer actual(s.clock.shape().row_size()),key;
    Movie().visit(s,raw,[&](U t,const Buffer& ref) {
        field.synth->frame(t,actual);
        if (t==0) key=actual;
        for (size_t i=0;i<ref.size();++i) {
            r.different+=actual[i]!=ref[i];
            r.key_errors+=key[i]!=ref[i];
            r.changed_channels+=t && ref[i]!=key[i];
        }
    });
}
std::string encode(const Source& s,const Vocab& book,const fs::path& folder,bool compare_direct) {
    auto raw=read(s.path);
    Result r;
    const auto wire=field_wire(s,raw,r,compare_direct);
    r.wire=wire.size();
    auto make_ids=[&]{
        Transducer p(false);
        p.feed(wire);
        return encode_ids(std::move(p).finish(),book);
    };
    const auto ids=make_ids();
    r.ids=ids.size();
    const auto path=folder/(s.path+".u16");
    fs::create_directories(path.parent_path());
    {
        std::ofstream f(path,std::ios::binary);
        f.exceptions(std::ios::failbit|std::ios::badbit);
        f.write(reinterpret_cast<const char*>(ids.data()),2*ids.size());
        f.close();
    }
    post(s,ids,book,r,raw,wire);
    const auto g=s.clock.shape();
    const auto& c=r.counts;
    std::ostringstream o;
    o<<s.path<<"\tok";
    for (auto n:{g.w,g.h,g.n,g.n*g.row_size(),c.static_holds,c.changed,c.active,c.image,c.motion,
                 r.stages,c.sections,r.wire,r.occ_bytes,r.val_bytes,r.ids,U(r.clock),U(r.exact_wire),U(r.tiles),
                 r.key_errors,r.different})
        o<<'\t'<<n;
    o<<'\t'<<c.coefficient_error<<'\t'<<r.cuts<<'\n';
    return o.str();
}
int replay(const Vocab& v,const fs::path& path,std::string_view beam) {
    auto raw=read(path);
    if (raw.size()%2) throw invalid_argument("truncated U16");
    auto ids=std::span(reinterpret_cast<const U16*>(raw.data()),raw.size()/2);
    const U stage=beam=="full"||beam=="key" ? UINT64_MAX : std::stoull(std::string(beam));
    Field field(detokenize_ids(ids,v,false),stage,beam=="key");
    const auto& g=field.synth->g;
    std::cerr<<g.w<<" "<<g.h<<" BGRA8, loops="<<field.clock.loops<<" delays_cs=";
    for (auto d:field.clock.delay) std::cerr<<d<<" ";
    std::cerr<<"\n";
    Buffer out(g.row_size());
    for (U t=0;t<g.n;++t) {
        field.synth->frame(t,out);
        std::cout.write(reinterpret_cast<const char*>(out.data()),out.size());
    }
    return 0;
}
}
int main(int argc,char** argv) {
    if (argc<5) {
        std::cerr<<"hsmotion encode BOOK ROSTER GIF_TSV OUT THREADS [direct]\n"
                    "hsmotion replay BOOK INPUT.u16 full|key|STAGE > frames.bgra\n";
        return 2;
    }
    Vocab v;
    if (!v.load_ccv1(read(argv[2]))) throw invalid_argument("CCV1 dictionary");
    if (std::string_view(argv[1])=="replay") return replay(v,argv[3],argv[4]);
    if (argc<7) return 2;
    auto docs=sources(argv[3],argv[4]);
    const fs::path root=argv[5];
    fs::create_directories(root);
    std::ofstream stats(root/"motion.tsv");
    stats.exceptions(std::ios::failbit|std::ios::badbit);
    stats<<"path\tstatus\twidth\theight\tframes\tbgra_bytes\tholds\tchange_events\tmoving_rows\timage_values\tmotion_values"
           "\tstages\tsections\twire_bytes\tsupport_bytes\tvalue_bytes\tids\texact_clock\texact_wire\texact_ids"
           "\tkey_only_wrong\twrong\tmax_direct_error\tstage_wire_prefixes\n";
    std::atomic<U> cursor=0;
    std::mutex output;
    std::vector<std::jthread> workers;
    for (size_t i=0;i<std::stoul(argv[6]);++i) workers.emplace_back([&]{
        for (U j;(j=cursor.fetch_add(1))<docs.size();) {
            std::string row;
            try {row=encode(docs[j],v,root,argc>7 && std::string_view(argv[7])=="direct");}
            catch (const std::exception& e) {row=docs[j].path+"\t"+e.what()+"\n";}
            std::lock_guard lock(output);
            stats<<row<<std::flush;
        }
    });
    workers.clear();
}
