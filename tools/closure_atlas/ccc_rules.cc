// Observe the actual scored MinGram recurrence, for the original bytes
// and then for every string still owed after the CL3 placement decisions.
#include "ccc_files.h"
#include "ccc_spelling.h"
#include <iomanip>
#include <iostream>
#include <sstream>

namespace ccc {
namespace {
Bytes hex(View s) {
    Bytes result;
    for (unsigned char x:s) {
        constexpr auto digits="0123456789abcdef";
        result+=digits[x>>4];
        result+=digits[x&15];
    }
    return result;
}
struct Ledger {
    U leaves=0,bytes=0,atoms=0,compounds=0;
    std::array<U,5> events{};
    std::array<Bytes,5> witness{};
    void apply(const Pieces& pieces,View x) {
        ++leaves;
        bytes+=x.size();
        auto compare=[&](size_t at,Id before,Cost a,Id candidate,Cost b) {
            // The trie visits longer leading pieces later. A final tie
            // therefore admits the longer edge. No n-gram crosses a cut.
            U r=b.count<a.count?0:b.count>a.count?1:b.score>a.score?2:b.score<a.score?3:4;
            if (events[r]++) return;
            std::ostringstream f;
            f<<std::setprecision(17)<<leaves-1<<'\t'<<at<<'\t'<<before<<'\t'
             <<hex(pieces.word(before))<<'\t'<<a.count<<'\t'<<a.score<<'\t'<<candidate<<'\t'
             <<hex(pieces.word(candidate))<<'\t'<<b.count<<'\t'<<b.score;
            witness[r]=std::move(f).str();
        };
        auto chosen=pieces.path<false,true,false>(x,compare);
        for (auto k:chosen) {
            auto word=pieces.word(k);
            if (!x.starts_with(word)) throw std::invalid_argument("inconsistent expansion");
            x.remove_prefix(word.size());
            atoms+=k<256;
            compounds+=k>=256;
        }
        if (!x.empty()) throw std::invalid_argument("short path");
    }
    void print(std::ostream& out,U ordinal,View mode) const {
        out<<"path\t"<<ordinal<<'\t'<<mode<<'\t'<<leaves<<'\t'<<bytes<<'\t'<<atoms<<'\t'<<compounds;
        for (auto n:events) out<<'\t'<<n;
        out<<'\n';
        constexpr const char* decision[]={"shorter","longer","higher","lower","longest_leading"};
        for (U i=0;i<events.size();++i) if (events[i])
            out<<"decision\t"<<ordinal<<'\t'<<mode<<'\t'<<decision[i]<<'\t'<<witness[i]<<'\n';
    }
};

Bytes observe(const Pieces& pieces,View kind,const Member& member,U ordinal,View bytes) {
    Ledger flat,body;
    flat.apply(pieces,bytes);
    auto doc=member.parse(kind,bytes,{});
    enclosure::Session io(true,true);
    doc.encode(io);
    U controls=0,headers=io.stages.front()[2],reserved=0,entered=0,empty=0,forced=0;
    io.fragments(io.wire,[&](U j,U,View input) {
        if (j==enclosure::Cursor::none) controls+=input.size();
        else body.apply(pieces,input);
    });
    for (U j=0;j<io.shape.size();++j) {
        auto [n,p,m,k,d]=io.shape[j];
        reserved+=n;
        entered+=io.masks[j].size;
        empty+=!io.masks[j].size;
        if (!k && p+m==1) forced+=io.masks[j].size;
    }
    std::ostringstream out;
    flat.print(out,ordinal,"flat");
    body.print(out,ordinal,"sections");
    out<<"grammar\t"<<ordinal<<'\t'<<doc.chart.roots.size()<<'\t'<<io.shape.size()<<'\t'<<io.stages.size();
    for (auto n:io.header_counts) out<<'\t'<<n;
    out<<'\t'<<headers<<'\t'<<headers-io.meta_end<<'\t'<<controls-headers<<'\t'<<reserved<<'\t'
       <<entered<<'\t'<<empty<<'\t'<<forced<<'\t'<<io.octets<<'\n';
    return std::move(out).str();
}
} // namespace

void report(const char* dictionary_path,View kind,const char* index,const char* data,U lanes) {
    enclosure::configure_spectral_workers();
    auto model=dictionary(dictionary_path);
    files::Ranges source(index,data);
    std::vector<Bytes> records(source.size());
    files::visit(lanes,source.size(),[&](size_t i) {
        records[i]=observe(*model,kind,source.index.items[i],i,source[i]);
    });
    std::cout<<"#path\tordinal\tmode\tstrings\tbytes\tatoms\tcompounds\tshorter\tlonger\thigher\tlower\tlongest_leading\n"
             <<"#decision\tordinal\tmode\treason\tleaf\tbyte\told_id\told_hex\told_count\told_score\tnew_id\tnew_hex\tnew_count\tnew_score\n"
             <<"#grammar\tordinal\troots\tsections\tstages\tfields\tchanged\tambient_header\tedits\tresizes\theader_ids\theader_values\tbody_controls\tsites\tpresent\tempty_sections\tforced_values\twire\n";
    for (auto& row:records) std::cout<<row;
}
} // namespace ccc

int main(int argc,char** argv) try {
    if (argc!=6) throw std::invalid_argument("ccc_rules DICT KIND INDEX DATA LANES");
    ccc::report(argv[1],argv[2],argv[3],argv[4],ccc::natural(argv[5]));
    if (!std::cout.flush()) throw std::runtime_error("incomplete observation");
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
