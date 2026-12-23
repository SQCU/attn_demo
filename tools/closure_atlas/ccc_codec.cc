// File boundaries are for the transport. CL3 itself determines the end
// of the declaration, each sparse layer and the complete publication.
#include "ccc_catalog.h"
#include "ccc_codec.h"
#include "ccc_tokenizer.h"
#include "enclosure_restore.h"
#include "enclosure_region.h"
#include <filesystem>
#include <iostream>

namespace {
using namespace ccc;
Bytes read(const char* name) {
    std::ifstream f(name,std::ios::binary|std::ios::ate);
    if (!f) throw std::invalid_argument("cannot open input");
    Bytes bytes(f.tellg(),0);
    f.seekg(0);
    if (!f.read(bytes.data(),bytes.size())) throw std::runtime_error("short input");
    return bytes;
}
void write(const char* name,const void* p,size_t n) {
    std::ofstream f(name,std::ios::binary);
    if (!f.write(static_cast<const char*>(p),n) || !f.flush()) throw std::runtime_error("short output");
}
void write_ids(const char* name,const Words& ids,bool compact) {
    if (compact) write(name,ids.data(),ids.size()*sizeof(Word));
    else {
        std::vector<uint32_t> transport(ids.begin(),ids.end());
        write(name,transport.data(),transport.size()*sizeof(uint32_t));
    }
}
void report(const Accounting& info) {
    std::cout<<"expanded_bytes\theader_support\theader_values\tcontrols\tcompounds\n"
             <<info.expanded<<'\t'<<info.header_support<<'\t'<<info.header_values<<'\t'
             <<info.controls<<'\t'<<info.compounds<<"\n"
             <<"depth\tsection_start\tsection_stop\tstart\tvalues\tstop\tsites\toccupied\tforced\n";
    for (auto& l:info.layers)
        std::cout<<l.depth<<'\t'<<l.first<<'\t'<<l.stop<<'\t'<<l.start<<'\t'<<l.values<<'\t'
                 <<l.end<<'\t'<<l.sites<<'\t'<<l.occupied<<'\t'<<l.forced<<'\n';
}
}

int main(int argc,char** argv) try {
    using namespace ccc;

    // Literal CCC byte interface. The only input to the inverse is the
    // wire. A caller may deliver the very same wire in smaller fragments.
    if (argc>=2 && std::string_view(argv[1])=="tokenize") {
        if (argc!=4 && argc!=6) throw std::invalid_argument("ccc_codec tokenize INPUT OUTPUT [SOURCE SPANS.tsv]");
        auto source=read(argv[2]);
        Bytes wire;
        if (argc==4) wire=enclosure::tokenize(source);
        else {
            Member m;
            m.size=source.size();
            m.source_kind=argv[4];
            m.chart(argv[5]);
            wire=enclosure::tokenize(m.parse(source,{}));
        }
        write(argv[3],wire.data(),wire.size());
        return 0;
    }
    if (argc>=2 && std::string_view(argv[1])=="detokenize") {
        if (argc!=4 && argc!=5) throw std::invalid_argument("ccc_codec detokenize WIRE OUTPUT [FRAGMENT_BYTES]");
        auto wire=read(argv[2]);
        auto split=argc==5?natural(argv[4]):wire.size();
        enclosure::Detokenizer reader;
        if (split) for (U i=0;i<wire.size();i+=std::min<U>(split,wire.size()-i))
            reader.feed(View(wire).substr(i,split));
        auto result=split?std::move(reader).finish():enclosure::detokenize(wire);
        auto outer=enclosure::outer_bytes(result);
        constexpr U none=enclosure::Cursor::none;
        auto index=[](U x){return x==enclosure::Cursor::none?"-":std::to_string(x);};
        std::cout<<"form\trecord\tspace\tfirst\tstop\towner\tanchor\tquestion\tpayload\tend\tparents\n";
        auto term=[&](View form,U r,const enclosure::LiteralTerm& t) {
            std::cout<<form<<'\t'<<index(r)<<"\twire\t"<<t.first<<'\t'<<t.stop<<'\t'
                <<index(t.owner)<<'\t'<<index(t.anchor)<<'\t'<<t.scope<<'.'<<t.question
                <<'\t'<<index(t.payload)<<'\t'<<index(t.end)<<"\t-\n";
        };
        for (U r=0;r<result.records.size();++r) {
            const auto& rec=result.records[r];
            std::cout<<"record\t"<<r<<"\twire\t"<<rec.start<<'\t'<<rec.stop<<"\t-\t-\t"
                 <<(rec.intact()?"bound":rec.ended?"partial":"open")<<"\t-\t-\t-\n";
            for (auto& t:rec.lifted) term("lift",r,t);
        }
        if (result.pending) term("pending",none,*result.pending);
        if (!result.tail().empty()) std::cout<<"literal\t-\twire\t"<<result.exterior<<'\t'<<wire.size()<<"\t-\t-\t-\t-\t-\t-\n";
        if (!outer) {
            // This command has no spectral or executable file renderer.
            // Name the retained representation explicitly in the report.
            std::cout<<"retained\t-\twire\t0\t"<<result.wire.size()<<"\t-\t-\t-\t-\t-\t-\n";
            write(argv[3],result.wire.data(),result.wire.size());
            return 0;
        }
        for (auto& c:outer->closures) {
            std::cout<<"closure\t"<<c.record<<"\touter\t"<<c.first<<'\t'<<c.stop<<'\t'
                <<c.root<<"\t-\t-\t-\t-\t";
            if (c.parents.empty()) std::cout<<'-';
            for (U i=0;i<c.parents.size();++i) std::cout<<(i?",":"")<<c.parents[i];
            std::cout<<'\n';
        }
        write(argv[3],outer->bytes.data(),outer->bytes.size());
        return 0;
    }
    const bool compact=argc>1 && View(argv[1])=="--u16";
    if (compact) {--argc; ++argv;}
    if (argc==4 && View(argv[1])=="retie") {
        Codec source(argv[2]);
        if (source.longest_last() || View(argv[2])=="-")
            throw std::invalid_argument("retie requires a scored CCV1 MinGram book");
        if (std::filesystem::exists(argv[3]) && std::filesystem::equivalent(argv[2],argv[3]))
            throw std::invalid_argument("use a separate output for the longest-last book");
        for (U i=0;i<source.size();++i)
            if (source.word(Word(i)).size()>16) throw std::invalid_argument("PathPiece width exceeds 16");
        auto book=read(argv[2]);
        book.at(4)=1; // CCV1 PathPiece-L. Keep the exact ID order and score bits.
        write(argv[3],book.data(),book.size());
        return 0;
    }
    if (argc<5) throw std::invalid_argument(
        "ccc_codec retie MINGRAM.ccv LONGEST_LAST.ccv\n"
        "ccc_codec [--u16] flat|unflat|encode|decode|live|prefix|choices|beam DICT|- INPUT OUTPUT [KIND [parameters]]\n"
        "Little-endian uint32 IDs by default. Use - for the input of live, prefix or choices to read stdin.\n"
        "choices takes a longest-last prefix suspended at a free value and writes all legal next IDs.\n"
        "beam takes an ID input and writes IDs. Append BASE Y0 X0 Y1 X1 [LOW_BITS_TO_DROP].\n"
        "Encoder parameters: stack STRIDE [PARENTS], llvm-bc CHART, image W H [8|16 (big endian)], video W H FRAMES FPS HZ [FPS_DEN],\n"
        "pcm CHANNELS BITS HZ, f32le CHANNELS HZ, chp TEMPORAL_RANK LAW, or any custom span label followed by a partition TSV.");
    View op=argv[1];
    Codec codec(argv[2]);
    enclosure::configure_spectral_workers();
    Accounting accounting;
    if (op=="encode" || op=="flat") {
        auto src=read(argv[3]);
        Words ids;
        if (op=="flat") ids=codec.flat(src);
        else {
            if (argc<6) throw std::invalid_argument("declare a source kind");
            Member m;
            m.size=src.size();
            View kind=argv[5];
            auto take=[&](int i) {
                if (argc<=i) throw std::invalid_argument("missing source parameter");
                return natural(argv[i]);
            };
            if (kind=="chp") {m.temporal=take(6);m.law=take(7);}
            else if (kind=="stack") {
                m.stride=take(6);
                if (argc>7) m.activations(argv[7]);
            }
            else if (kind=="image" || kind=="video" || kind=="motion") {
                m.width=take(6);m.height=take(7);
                if (kind=="image" && argc>8) m.bits=take(8);
                if (kind!="image") {m.frames=take(8);m.fps=take(9);m.rate=take(10);if (argc>11) m.fps_den=take(11);}
            } else if (kind=="pcm") {m.channels=take(6);m.bits=take(7);m.rate=take(8);}
            else if (kind=="f32le") {m.channels=take(6);m.bits=32;m.rate=take(7);}
            else if (argc==7) m.chart(argv[6]);
            m.source_kind=kind;
            ids=codec.encode(m.parse(src,{}),&accounting).ids;
            report(accounting);
        }
        write_ids(argv[4],ids,compact);
    } else {
        const bool beam=op=="beam";
        if (beam && argc!=10 && argc!=11) throw std::invalid_argument("beam needs a base and a rectangle");
        if (!beam && argc!=5) throw std::invalid_argument("decoder takes only dictionary and ID file");
        std::ifstream file;
        if (View(argv[3])!="-") {
            file.open(argv[3],std::ios::binary);
            if (!file) throw std::invalid_argument("cannot open ID input");
        }
        auto& input=file.is_open()?static_cast<std::istream&>(file):std::cin;
        const bool live=op=="live" || op=="prefix" || op=="choices";
        Receiver cursor(codec);
        Words ids;
        uint32_t v=0;
        while (input.read(reinterpret_cast<char*>(&v),compact?sizeof(Word):sizeof(v))) {
            if (v>=codec.size()) throw std::invalid_argument("unknown ID");
            if (live) cursor.push(Word(v));
            else ids.push_back(Word(v));
        }
        if (!input.eof() || input.gcount()) throw std::invalid_argument("partial ID");
        if (op=="choices") {
            auto row=cursor.value_choices();
            if (row.empty()) throw std::invalid_argument("need a longest-last prefix at a declared free value");
            for (U i=0;i<codec.size();++i) if ((row[i/64]>>(i%64))&1) ids.push_back(Word(i));
            auto [section,site,digit]=*cursor.anchor();
            std::cout<<"section\tsite\tdigit\tchoices\n"<<section<<'\t'<<site<<'\t'<<digit<<'\t'<<ids.size()<<'\n';
            write_ids(argv[4],ids,compact);
            return 0;
        }
        Bytes data;
        if (beam) {
            auto doc=codec.decode(ids);
            auto take=[&](int i){return natural(argv[i]);};
            std::optional<unsigned> drop;
            if (argc==11) drop=unsigned(std::min<U>(64,take(10)));
            enclosure::retain_region(doc,take(5),{take(6),take(7),take(8),take(9)},drop);
            auto result=codec.encode(std::move(doc),&accounting);
            write_ids(argv[4],result.ids,compact);
            report(accounting);
            return 0;
        }
        if (op=="unflat") {
            data=codec.expand(ids);
            if (codec.flat(data)!=ids) throw std::invalid_argument("noncanonical flat spelling");
        } else {
            if (op=="decode") cursor.feed(ids);
            else if (!live) throw std::invalid_argument("unknown command");
            if (op=="prefix" && !cursor.done()) {
                auto view=cursor.view();
                data=enclosure::restore_source(view);
                std::cout<<"completed_layers\t"<<cursor.layers()<<'\n';
            } else {
                auto doc=cursor.finish(&accounting);
                data=enclosure::restore_source(doc);
                report(accounting);
            }
        }
        write(argv[4],data.data(),data.size());
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
