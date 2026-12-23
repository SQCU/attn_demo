// Native publication and independent consumption. The index retained
// with a tape contains only its document ordinal and transport extents.
#include "ccc_catalog.h"
#include "ccc_codec.h"
#include "ccc_neighborhood.h"
#include "ccc_integrity.h"
#include "enclosure_restore.h"
#include <atomic>
#include <fcntl.h>
#include <iostream>
#include <sys/resource.h>
#include <unistd.h>

namespace fs=std::filesystem;
namespace {
using namespace ccc;
struct Payload {
    int fd=-1;
    std::atomic<U> cursor=0;
    explicit Payload(const fs::path& file,bool publish) {
        if (!publish) return;
        fd=::open(file.c_str(),O_CREAT|O_EXCL|O_WRONLY,0600);
        if (fd<0) throw std::runtime_error("use a fresh destination");
    }
    ~Payload() {if (fd>=0) ::close(fd);}
    U put(const void* data,size_t n) {
        if (fd<0) return 0;
        U at=cursor.fetch_add(n,std::memory_order_relaxed);
        for (size_t k=0;k<n;) {
            auto r=::pwrite(fd,static_cast<const char*>(data)+k,n-k,at+k);
            if (r<0 && errno==EINTR) continue;
            if (r<=0) throw std::runtime_error("short payload write");
            k+=r;
        }
        return at;
    }
};

struct Observation {
    U count=0,runs=0;
    Suffix suffix;
    Word prior=0;
    std::array<U,3> fingerprint{};
    void consume(Word role,Word id) {
        runs+=!count || prior!=role;
        ++count;
        prior=role;
        auto k=suffix.receive(role,id);
        fingerprint[0]=fingerprint[0]*0x9e3779b97f4a7c15ULL+k.serial;
        fingerprint[1]=fingerprint[1]*0xd6e8feb86659fd93ULL+k.enclosure;
        fingerprint[2]=fingerprint[2]*0x94d049bb133111ebULL+k.mixed;
    }
    void batch(const Tape& tape) {
        for (auto r:tape.runs)
            while (count<r.stop) consume(r.scope,tape.ids[count]);
    }
};

struct Record {
    U ordinal=0,draw=0,start=0,source=0,ids=0,compounds=0,wire=0,controls=0,
      sites=0,occupied=0,forced=0,depths=0,offset=0,reads=0,work=0;
    U split=0,role=0,target=0;
    bool exact=false;
    Bytes raw_hash,id_hash;
    std::vector<Tape::Run> scopes;
    Observation addresses;
    std::vector<Layer> cuts;
    void identify(Ids tape) {
        ids=tape.size();
        id_hash=identity(tape);
    }
    void detail(Accounting& a) {
        controls=a.controls;
        wire=a.expanded;
        compounds=a.compounds;
        depths=a.layers.size();
        for (auto& l:a.layers) {
            sites+=l.sites;
            occupied+=l.occupied;
            forced+=l.forced;
        }
        cuts=std::move(a.layers);
    }
    void write(std::ostream& f) const {
        f<<draw<<'\t'<<ordinal<<'\t'<<source<<'\t'<<ids<<'\t'<<compounds<<'\t'<<wire<<'\t'
         <<controls<<'\t'<<sites<<'\t'<<occupied<<'\t'<<forced<<'\t'<<depths<<'\t'
         <<raw_hash<<'\t'<<id_hash<<'\t'<<addresses.count<<'\t'<<addresses.runs;
        for (auto x:addresses.fingerprint) f<<'\t'<<x;
        f<<'\t'<<reads<<'\t'<<work<<'\n';
    }
};

struct Operation {
    View mode;
    bool encode,flat,live,materialize,measure;
    U seed;
    Payload& dst;
};

struct Lane final:PublicationConsumer {
    const Operation& op;
    Record* result=nullptr;
    Receipt timing;
    explicit Lane(const Operation& o):op(o) {}
    void accept(const Codec& codec,const Member& member,View input,const Tape& tape,Accounting& info) override {
        auto& rec=*result;
        if (op.encode) {
            rec.source=input.size();
            rec.work=clock_ns()-timing.started;
            if (!op.measure) {
                rec.raw_hash=digest(input.data(),input.size());
                if (!member.hash.empty() && member.hash!=rec.raw_hash)
                    throw std::runtime_error("source identity changed");
                rec.identify(tape.ids);
                rec.addresses.batch(tape);
                if (op.materialize && !op.flat) rec.scopes=tape.runs;
                if (op.flat) for (auto id:tape.ids) info.compounds+=id>=256;
                rec.offset=op.dst.put(tape.ids.data(),tape.ids.size()*sizeof(Word));
            } else {
                rec.ids=tape.ids.size();
                rec.start=crc32_z(0,reinterpret_cast<const Bytef*>(tape.ids.data()),rec.ids*sizeof(Word));
            }
        } else {
            if (input.size()%sizeof(Word)) throw std::invalid_argument("partial ID");
            Ids ids(reinterpret_cast<const Word*>(input.data()),input.size()/sizeof(Word));
            Bytes out;
            if (op.flat) {
                out=codec.expand(ids);
                info.expanded=out.size();
                {
                    auto proof=codec.flat(out);
                    if (!std::ranges::equal(proof,ids)) throw std::invalid_argument("noncanonical flat tape");
                    for (auto id:ids) info.compounds+=id>=256;
                }
            } else {
                Receiver receiver(codec);
                Tape canonical,actual;
                const bool resume=op.mode=="resume";
                if (resume) {
                    // Bulk prefill stops on an arbitrary ID boundary.
                    // No chart, role, future token or leaf offset is passed.
                    if (ids.size()<2) throw std::invalid_argument("missing continuation");
                    rec.split=1+choose(random_word(op.seed)+rec.draw,ids.size()-1);
                    receiver.feed(ids.first(rec.split));
                    for (auto id:ids.first(rec.split).last(std::min<U>(2,rec.split)))
                        rec.addresses.suffix.receive(0,id);
                    for (U j=rec.split;j<ids.size();++j) {
                        auto scope=receiver.scope();
                        if (j==rec.split) {rec.role=scope;rec.target=ids[j];}
                        actual.mark(j+1,scope);
                        receiver.push(ids[j]);
                        rec.addresses.consume(scope,ids[j]);
                    }
                } else if (op.live) {
                    for (auto id:ids) {
                        auto scope=receiver.scope();
                        receiver.push(id);
                        rec.addresses.consume(scope,id);
                    }
                } else receiver.feed(ids);
                auto doc=receiver.finish(&info,resume?&canonical:nullptr);
                if (resume) {
                    Tape expected;
                    for (auto r:canonical.runs)
                        if (r.stop>rec.split) expected.mark(r.stop,r.scope);
                    rec.exact=actual.runs.size()==expected.runs.size() &&
                        std::equal(actual.runs.begin(),actual.runs.end(),expected.runs.begin(),
                                   [](auto a,auto b){return a.scope==b.scope && a.stop==b.stop;});
                }
                out=enclosure::restore_source(doc);
            }
            rec.work=clock_ns()-timing.started;
            rec.ids=ids.size();
            rec.source=out.size();
            if (!op.measure) {
                rec.raw_hash=digest(out.data(),out.size());
                rec.identify(ids);
                rec.offset=op.dst.put(out.data(),out.size());
            } else rec.start=crc32_z(0,reinterpret_cast<const Bytef*>(out.data()),out.size());
        }
        rec.detail(info);
    }
};

double cpu() {
    rusage r{};
    getrusage(RUSAGE_SELF,&r);
    return r.ru_utime.tv_sec+r.ru_stime.tv_sec+1.e-6*(r.ru_utime.tv_usec+r.ru_stime.tv_usec);
}
Index ordering(U n,U seed,U draws) {
    Index ids(draws?draws:n);
    if (!draws) {
        std::iota(ids.begin(),ids.end(),0);
        for (U i=n;i>1;--i) std::swap(ids[i-1],ids[choose(seed+i,i)]);
    } else for (U i=0;i<draws;++i) ids[i]=choose(seed+i,n);
    return ids;
}
}

int main(int argc,char** argv) try {
    using namespace ccc;
    if (argc<9 || argc>10) throw std::invalid_argument(
        "ccc_volume pack|unpack|live|read|write|audit|resume|flat-pack|flat-unpack|flat-read|flat-write "
        "KIND|- DICT INDEX DATA OUT LANES SEED [DRAWS]");
    View mode=argv[1],kind=argv[2];
    const bool flat=mode.starts_with("flat-");
    auto verb=mode.substr(flat?5:0);
    bool audit=mode=="audit",resume=mode=="resume";
    bool encode=audit || verb=="pack" || verb=="write",live=verb=="live" || resume;
    bool measure=verb=="read" || verb=="write";
    if (!encode && verb!="unpack" && verb!="read" && !(live && !flat))
        throw std::invalid_argument("unknown operation");
    if (!encode && kind!="-") throw std::invalid_argument("no source kind on receive");
    U workers=natural(argv[7]),seed=natural(argv[8]),draws=argc==10?natural(argv[9]):0;
    fs::path dir=argv[6];
    fs::create_directories(dir);
    bool save=!measure && !live && !audit;
    Payload output(dir/(encode?"tapes.u16":"sources.bin"),save);
    Operation op{mode,encode,flat,live,save,measure,seed,output};
    const auto route=encode?(flat?Route::flat:Route::publish):Route::receive;
    unsigned capacity=std::min<U>(64,workers*2);
    std::vector<Lane> lanes;
    for (unsigned i=0;i<capacity;++i) lanes.emplace_back(op);
    std::vector<Record> log;
    Service reader({{Bytes(kind),argv[4],argv[5]}},argv[3],workers,capacity);
    U n=reader.size(0);
    if (!n) throw std::invalid_argument("empty dataset");
    auto order=ordering(n,seed,draws);
    log.resize(order.size());

    auto begin=clock_ns();
    double used=cpu();
    size_t issued=0,done=0;
    while (done<order.size()) {
        for (unsigned i=0;i<capacity;++i) {
            auto& lane=lanes[i];
            if (lane.result) {
                if (!reader.take(i)) continue;
                lane.result->reads=lane.timing.loaded-lane.timing.offered;
                lane.result=nullptr;
                ++done;
            }
            if (issued<order.size()) {
                auto& row=log[issued];
                row.draw=issued;
                row.ordinal=order[issued++];
                lane.result=&row;
                reader.submit(i,{0,row.ordinal,{},&lane.timing,nullptr,&lane},route);
            }
        }
    }
    used=cpu()-used;
    auto elapsed=clock_ns()-begin;
    rusage r{};
    getrusage(RUSAGE_SELF,&r);

    std::ofstream rows(dir/"records.tsv"),cuts(dir/"layers.tsv"),index,stats(dir/"rates.tsv");
    if (resume) {
        std::ofstream seams(dir/"continuations.tsv");
        seams<<"draw\tordinal\tprefill\tremaining\tpre_action_scope\tnext_id\texact_suffix_roles\n";
        for (auto& r:log)
            seams<<r.draw<<'\t'<<r.ordinal<<'\t'<<r.split<<'\t'<<r.ids-r.split<<'\t'
                 <<r.role<<'\t'<<r.target<<'\t'<<r.exact<<'\n';
        if (!seams.flush()) throw std::runtime_error("incomplete continuation ledger");
    }
    if (op.materialize) {
        index.open(dir/"index.tsv");
        index<<"file\tphysical_offset\tphysical_bytes\n";
    }
    bool indexed=op.materialize && encode && !flat;
    std::ofstream locations;
    Bytes dictionary;
    if (indexed) {
        dictionary=spelling_identity(argv[3]);
        locations.open(dir/"published.tsv");
        locations<<"file\tphysical_offset\tphysical_bytes\tsource_sha256\tids_sha256\tvocabulary"
                   "\tset\tordinal\tlabel\tkind\tsplit\twire\tcontrols\tscope_ends\n";
    }
    cuts<<"ordinal\tdepth\tfirst\tstop\tstart\tvalues\tend\tsites\toccupied\tforced\n";
    rows<<"draw\tordinal\tsource_bytes\tids\tcompounds\twire\tcontrols\tsites\toccupied\tforced\t"
          "layers\tsource_sha256\tids_sha256\tkeys\truns\tserial\tenclosure\tmixed\tio_ns\twork_ns\n";
    if (!draws) std::sort(log.begin(),log.end(),[](auto& a,auto& b){return a.ordinal<b.ordinal;});
    U bytes=0,ids=0,work=0,check=0;
    for (auto& row:log) {
        bytes+=row.source;ids+=row.ids;work+=row.work;check+=row.start;
        row.write(rows);
        if (op.materialize)
            index<<row.ordinal<<'\t'<<row.offset<<'\t'<<(encode?row.ids*sizeof(Word):row.source)<<'\n';
        if (indexed) {
            auto origin=reader.origin(0,row.ordinal);
            locations<<origin.name<<'\t'<<row.offset<<'\t'<<row.ids*sizeof(Word)<<'\t'<<row.raw_hash
                     <<'\t'<<row.id_hash<<'\t'<<dictionary<<'\t'<<origin.set<<'\t'<<origin.ordinal
                     <<'\t'<<origin.label<<'\t'<<origin.kind<<'\t'<<origin.split<<'\t'<<row.wire
                     <<'\t'<<row.controls<<'\t';
            char sep=0;
            for (auto r:row.scopes) {
                if (sep) locations<<sep;
                locations<<r.stop<<'/'<<(2*U(r.scope)+r.motion);
                sep=',';
            }
            locations<<'\n';
        }
        for (const auto& l:row.cuts)
            cuts<<row.ordinal<<'\t'<<l.depth<<'\t'<<l.first<<'\t'<<l.stop<<'\t'<<l.start<<'\t'
                <<l.values<<'\t'<<l.end<<'\t'<<l.sites<<'\t'<<l.occupied<<'\t'<<l.forced<<'\n';
    }
    stats<<"operation\tinput\tlanes\tseed\tdocuments\tsource_bytes\tids\twall_ns\tlane_ns\t"
           "cpu_s\tpeak_bytes\tcore_average\tMB_per_s\tMIDs_per_s\tcrc_sum\n";
    stats<<mode<<'\t'<<kind<<'\t'<<workers<<'\t'<<seed<<'\t'<<log.size()<<'\t'<<bytes<<'\t'
         <<ids<<'\t'<<elapsed<<'\t'<<work<<'\t'<<used<<'\t'<<r.ru_maxrss<<'\t'<<used*1e9/elapsed
         <<'\t'<<1000.*bytes/elapsed<<'\t'<<1000.*ids/elapsed<<'\t'<<check<<'\n';
    if (!rows.flush() || !cuts.flush() || !stats.flush() || (indexed && !locations.flush()) || (op.materialize && !index.flush()))
        throw std::runtime_error("incomplete volume receipts");
    std::cout<<mode<<' '<<kind<<" documents "<<log.size()<<" IDs "<<ids<<" seconds "<<elapsed*1e-9<<'\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
