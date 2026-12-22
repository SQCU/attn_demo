// End-to-end evaluation over the ordered index of arbitrarily placed
// ranges. No source chart, depth offsets or neighboring document is
// supplied to the ID reader. Reference bytes enter the comparison only.
#include "ccc_files.h"
#include "ccc_codec.h"
#include "enclosure_region.h"
#include "enclosure_restore.h"
#include "enclosure_windows.h"
#include <iomanip>
#include <iostream>
#include <sstream>

namespace fs=std::filesystem;
namespace {
using namespace ccc;
using files::Ranges;
using enclosure::Rectangle;

struct Sources : Ranges {
    Sources(const fs::path& dir):Ranges(dir/"index.tsv",dir/"sources.bin") {}
};
struct Tapes : Ranges {
    Tapes(const fs::path& dir):Ranges(dir/"pack/index.tsv",dir/"pack/tapes.u16") {}
};
void compare(const fs::path& index,const fs::path& data,const fs::path& dir,U lanes) {
    Ranges original(index,data);
    Sources flat(dir/"flat-unpack"),ccc(dir/"unpack");
    if (original.size()!=flat.size() || ccc.size()!=original.size())
        throw std::invalid_argument("different source counts");
    std::vector<std::array<U,3>> records(original.size());
    files::visit(lanes,records.size(),[&](size_t i) {
        auto src=original[i];
        records[i]={src.size(),src==flat[i],src==ccc[i]};
    });
    std::cout<<"ordinal\toctets\tflat_equal\tccc_equal\n";
    for (size_t j=0;j<records.size();++j) {
        auto [n,f,c]=records[j];
        std::cout<<j<<'\t'<<n<<'\t'<<f<<'\t'<<c<<'\n';
    }
}

struct Field {
    U frames=0,h=0,w=0,c=0,step=0;
    explicit Field(const Parsed& doc) {
        auto get=[&](U i){return enclosure::word(doc.layout(i),0,4);};
        bool video=doc.kind()=="video";
        if (!video && doc.kind()!="image") return;
        frames=video?get(0):1;
        h=get(video);
        w=get(video+1);
        c=get(video+2);
        step=!video && doc.layout_size==4?2:1;
    }
    U size() const {return frames*h*w*c;}
    struct Error {
        U sse=0,different=0,kept=0,kept_different=0,sound_same=0;
    };
    // Only image lanes enter the pixel error. Compare a soundtrack by
    // exact bytes, separately, even when it shares the same ID stream.
    Error error(View src,View result,Rectangle r={}) const {
        if (src.size()!=result.size() || src.size()<step*size())
            throw std::invalid_argument("image shape disagreement");
        Error e;
        e.sound_same=src.substr(step*size())==result.substr(step*size());
        auto read=[&](const uint8_t* p){return step==1?int(*p):256*int(*p)+p[1];};
        auto* a=reinterpret_cast<const uint8_t*>(src.data());
        auto* b=reinterpret_cast<const uint8_t*>(result.data());
        for (U t=0;t<frames;++t) for (U y=0;y<h;++y) for (U x=0;x<w;++x) {
            bool inside=r.inside(y,x);
            for (U k=0;k<c;++k) {
                int64_t d=read(a)-read(b);
                e.sse+=U(d*d);
                e.different+=d!=0;
                e.kept+=inside;
                e.kept_different+=inside && d!=0;
                a+=step;
                b+=step;
            }
        }
        return e;
    }
    Rectangle rectangle(U seed) const {
        auto extent=[](U n,U s) {
            U size=std::max<U>(1,n/8)+choose(s,1+n/4);
            U start=choose(s+1,n-size+1);
            return std::pair{start,start+size};
        };
        auto [y0,y1]=extent(h,seed);
        auto [x0,x1]=extent(w,seed+2);
        return {y0,x0,y1,x1};
    }
};

// Measure the original signed PCM and the change of RGB between
// successive polls. Neither measurement feeds back into acquisition.
struct Signal {
    U depth,cut,amplitudes=0,pairs=0;
    long double audio_error=0,delta_error=0;
    Signal(U n,U k):depth(n),cut(k) {}
    void sound(View left,View right,U frames,U channels,U bits,U tail) {
        auto accumulate=[&]<unsigned width>() {
            amplitudes=frames*channels;
            const U before=left.size()-tail-amplitudes*width;
            auto x=enclosure::octet_view(left.substr(before,amplitudes*width));
            auto y=enclosure::octet_view(right.substr(before,amplitudes*width));
            for (U j=0;j<x.size();j+=width) {
                double e=double(enclosure::sample<width>(x.data()+j))-enclosure::sample<width>(y.data()+j);
                audio_error+=e*e;
            }
        };
        switch (bits) {
            case 8: return accumulate.template operator()<1>();
            case 16: return accumulate.template operator()<2>();
            case 24: return accumulate.template operator()<3>();
            case 32: return accumulate.template operator()<4>();
            default: throw std::invalid_argument("unsupported PCM precision");
        }
    }
    void observe(const Parsed& doc,View before) {
        Bytes after=enclosure::restore_source(doc);
        if (after.size()!=before.size()) throw std::invalid_argument("inconsistent field size");
        auto get=[&](U i){return enclosure::word(doc.layout(i),0,4);};
        if (doc.kind()=="video") {
            Field geom(doc);
            U pitch=geom.h*geom.w*geom.c;
            auto x=enclosure::octet_view(before),y=enclosure::octet_view(after);
            U sum=0;
            for (U k=pitch;k<geom.size();++k) {
                int e=(x[k]-x[k-pitch])-(y[k]-y[k-pitch]);
                sum+=e*e;
            }
            pairs=geom.size()-pitch;
            delta_error=sum;
            if (get(6)) sound(before,after,get(6),enclosure::word(doc.metadata(0),0,4),
                              enclosure::word(doc.metadata(1),0,4),0);
        } else if (doc.kind()=="wav" || doc.kind()=="pcm") {
            sound(before,after,get(0),get(1),get(2),doc.kind()=="wav"?doc.metadata(5).size():0);
        } else throw std::invalid_argument("need video or integer audio");
    }
};
void signals(const char* dict,const fs::path& dir,U lanes) {
    Codec codec(dict);
    enclosure::configure_spectral_workers();
    Tapes archive(dir);
    Sources source(dir/"unpack");
    std::vector<std::vector<Signal>> records(archive.size());
    files::visit(lanes,records.size(),[&](size_t i) {
        Receiver rx(codec);
        U n=0;
        for (Word id:archive.ids(i)) {
            ++n;
            rx.push(id);
            if (!rx.at_layer()) continue;
            auto stop=rx.completed();
            auto d=stop?rx.declaration().section(stop-1).depth:0;
            auto& row=records[i].emplace_back(d,n);
            row.observe(rx.done()?rx.finish():rx.view(),source[i]);
        }
        if (!rx.done()) throw std::invalid_argument("incomplete signal");
    });
    std::cout<<"ordinal\tdepth\tids\tamplitudes\tpcm_sse\tpairs\tdelta_sse\n"<<std::setprecision(18);
    for (U i=0;i<records.size();++i) for (auto& r:records[i])
        std::cout<<i<<'\t'<<r.depth<<'\t'<<r.cut<<'\t'<<r.amplitudes<<'\t'<<r.audio_error
                 <<'\t'<<r.pairs<<'\t'<<r.delta_error<<'\n';
}

struct Prefix {
    U stop,sections,rows,depth,appearance=0,motion=0,audio=0;
    Field::Error e;
    Prefix(U end,const Parsed& doc,size_t first,std::span<const enclosure::Rows> visible)
        :stop(end),sections(visible.size()),rows(0),depth(sections?doc.section(sections-1).depth:0) {
        for (U j=first;j<sections;++j) {
            auto n=visible[j]->entries.size();
            auto& p=doc.chart.roots[doc.section(j).root];
            rows+=n;
            if (p.family=="I") appearance+=n;
            if (p.family=="M") motion+=n;
            if (p.family=="A") audio+=n;
        }

    }
};

void inspect(const Codec& codec,U index,Ids ids,View reference,Ids motion,U seed,std::ostream& out) {
    Receiver cursor(codec);
    Tape roles;
    std::vector<Prefix> cuts;
    size_t n=0;
    for (auto id:ids) {
        roles.mark(++n,cursor.scope());
        cursor.push(id);
        if (cursor.at_layer() && !cursor.done()) {
            const auto& header=cursor.declaration();
            // Endpoints are discovered by the receiver itself. Multiple
            // forced layers at one ID cut form a single observation.
            const auto first=cuts.empty()?0:cuts.back().sections;
            cuts.emplace_back(n,header,first,cursor.visible());
            Field field(header);
            if (field.frames)
                cuts.back().e=field.error(reference,enclosure::restore_source(cursor.view()));
        }
    }
    Accounting info;
    Tape proof;
    auto doc=cursor.finish(&info,&proof);
    Tape declared;
    for (auto r:proof.runs) declared.mark(r.stop,r.scope);
    bool same=declared.runs.size()==roles.runs.size() &&
        std::equal(roles.runs.begin(),roles.runs.end(),declared.runs.begin(),
                   [](auto u,auto v){return u.scope==v.scope && u.stop==v.stop;});
    cuts.emplace_back(n,doc,cuts.empty()?0:cuts.back().sections,doc.body);
    Field geometry(doc);
    if (geometry.frames) cuts.back().e=geometry.error(reference,enclosure::restore_source(doc));
    // One strict close certifies all its ID prefixes. In particular a
    // long prerequisite chain requires no quadratic re-spelling of the
    // received prefix just to report the newly arrived sparse rows.
    auto stage=info.layers.begin();
    for (auto& r:cuts) {
        while (stage!=info.layers.end() && stage->stop<r.sections) ++stage;
        if (stage==info.layers.end() || stage->stop!=r.sections || stage->end!=r.stop)
            throw std::invalid_argument("inconsistent canonical cut");
        ++stage;
    }
    for (auto& r:cuts) {
        auto& e=r.e;
        out<<"prefix\t"<<index<<'\t'<<doc.kind()<<'\t'<<r.depth<<'\t'<<r.stop<<'\t'<<r.sections
           <<'\t'<<r.rows<<'\t'<<r.appearance<<'\t'<<r.motion<<'\t'<<r.audio
           <<'\t'<<geometry.size()<<'\t'<<e.sse<<'\t'<<e.different<<'\t'<<e.sound_same<<'\n';
    }
    out<<"close\t"<<index<<'\t'<<doc.kind()<<'\t'<<n<<'\t'<<cursor.bytes()<<'\t'
       <<info.layers.size()<<'\t'<<cuts.size()<<'\t'<<same<<'\t'<<roles.runs.size()<<'\n';
    if (geometry.frames && cuts.size()>=2) {
        Rectangle box=geometry.rectangle(seed);
        auto& base=cuts[choose(seed+4,cuts.size()-1)];
        auto selected=doc;
        enclosure::retain_region(selected,base.depth,box);
        auto tape=codec.encode(std::move(selected));
        auto visible=codec.decode(tape.ids);
        auto e=geometry.error(reference,enclosure::restore_source(visible),box);
        auto common=std::ranges::mismatch(ids,tape.ids).in1-ids.begin();
        U occupied=0;
        for (auto& r:visible.body) occupied+=r->entries.size();
        out<<"beam\t"<<index<<'\t'<<doc.kind()<<'\t'<<base.depth<<'\t'<<box.y0<<'\t'
           <<box.x0<<'\t'<<box.y1<<'\t'<<box.x1<<'\t'<<base.stop<<'\t'<<common<<'\t'
           <<ids.size()<<'\t'<<tape.ids.size()<<'\t'<<occupied<<'\t'<<e.kept<<'\t'
           <<e.kept_different<<'\t'<<e.different<<'\t'<<e.sse<<'\t'<<e.sound_same<<'\n';
    }
    if (!motion.empty()) {
        U rows=0;
        for (U j=0;j<doc.body.size();++j) {
            auto& p=doc.chart.roots[doc.chart.sections[j].root];
            if (p.family=="M") rows+=doc.body[j]->entries.size();
            else doc.body[j]=std::make_shared<enclosure::Relation>();
        }
        auto projected=codec.encode(std::move(doc));
        out<<"motion\t"<<index<<'\t'<<rows<<'\t'<<projected.ids.size()<<'\t'
           <<motion.size()<<'\t'<<std::ranges::equal(motion,projected.ids)<<'\n';
    }
}
void layers(const char* dict,const fs::path& dir,U lanes,U seed,const char* movement) {
    Codec codec(dict);
    enclosure::configure_spectral_workers();
    Tapes archive(dir);
    std::optional<Tapes> motion;
    if (movement) motion.emplace(movement);
    Sources source(dir/"unpack");
    std::vector<Bytes> records(archive.size());
    files::visit(lanes,archive.size(),[&](size_t i) {
        std::ostringstream out;
        inspect(codec,i,archive.ids(i),source[i],motion?motion->ids(i):Ids{},seed+5*i,out);
        records[i]=std::move(out).str();
    });
    std::cout<<"#prefix\tordinal\tkind\tdepth\tid_cut\tsections\tnew_rows\tI\tM\tA\tspatial_scalars\tSSE\tchanged\taudio_equal\n"
             <<"#close\tordinal\tkind\tids\twire\tlayers\tcuts\texact_roles\truns\n"
             <<"#beam\tordinal\tkind\tbase\ty0\tx0\ty1\tx1\tbase_cut\tcommon_ids\tids\tbeam_ids\toccupied\tprotected\tprotected_changed\tchanged\tSSE\taudio_equal\n"
             <<"#motion\tordinal\trows\tprojected_ids\tindependent_ids\tequal\n";
    for (auto& record:records) std::cout<<record;
}
} // namespace

int main(int argc,char** argv) try {
    if (argc==6 && ccc::View(argv[1])=="compare")
        compare(argv[2],argv[3],argv[4],ccc::natural(argv[5]));
    else if (argc==5 && ccc::View(argv[1])=="fields")
        signals(argv[2],argv[3],ccc::natural(argv[4]));
    else if ((argc==6 || argc==7) && ccc::View(argv[1])=="cuts")
        layers(argv[2],argv[3],ccc::natural(argv[4]),ccc::natural(argv[5]),argc==7?argv[6]:nullptr);
    else throw std::invalid_argument(
        "ccc_views compare ORIGINAL_INDEX ORIGINAL_BYTES VOLUME LANES | fields DICT VOLUME LANES | cuts DICT VOLUME LANES SEED [MOTION_VOLUME]");
    if (!std::cout.flush()) throw std::runtime_error("incomplete observations");
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
