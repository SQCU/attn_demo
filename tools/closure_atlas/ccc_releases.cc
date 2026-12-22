// Mixed, unframed CL3 traffic. The receiver sees a dictionary and a pipe
// of little-endian 16-bit IDs. All placement decisions stay inside CL3.
#include "ccc_files.h"
#include "ccc_integrity.h"
#include "ccc_neighborhood.h"
#include "ccc_releases.h"
#include "enclosure_restore.h"
#include <iostream>

namespace fs=std::filesystem;
namespace {
using namespace ccc;
void write(const fs::path& path,View data) {
    std::ofstream file(path,std::ios::binary);
    if (!file.write(data.data(),data.size()) || !file.flush()) throw std::runtime_error("short output");
}
void extract(const fs::path& pack,U i,const fs::path& out) {
    files::Ranges input(pack/"index.tsv",pack/"tapes.u16");
    write(out,input[i]);
}
void file(U i,View raw,View key) {
    std::cout<<"file\t"<<i<<'\t'<<raw.size()<<'\t'<<digest(raw.data(),raw.size());
    if (!key.empty()) std::cout<<'\t'<<key;
    std::cout<<'\n';
}

// Exercise the same two shared embedding tables on both sides. Dyadic
// entries make every sum exact. There are no weights fitted to these files.
struct Lookups {
    using Memory=AdditiveMemory<4>;
    using Row=Memory::Row;
    std::vector<Row> serial,enclosure;
    Memory memory;
    Suffix suffix;
    U n=0,both=0;
    std::array<Row,1024> block;
    Digest rows;
    Lookups():serial(4096),enclosure(4096),memory{serial,enclosure} {
        U counter=0;
        for (auto* weights:{&serial,&enclosure}) {
            for (auto& r:*weights) for (float& x:r)
                x=(int(random_word(++counter)&1023)-512)/512.f;
        }
    }
    void add(Word role,Word id) {
        auto key=suffix.receive(role,id);
        block[n%block.size()]=memory.read(key);
        both=both*0xd1342543de82ef95ULL+key.mixed;
        if (++n%block.size()==0) rows.append(block.data(),sizeof(block));
    }
    void report() {
        rows.append(block.data(),n%block.size()*sizeof(Row));
        std::cout<<"lookups\t"<<n<<'\t'<<rows.finish()<<'\t'<<both<<'\n';
    }
};

void release(U i,U count,const Parsed& doc,const Accounting& a) {
    std::cout<<"part\t"<<i<<'\t'<<count<<'\t'<<doc.kind()<<'\t'<<doc.key<<'\t'<<doc.first<<'\t'
             <<(doc.first+doc.body.size())<<'\t'<<a.header_support<<'\t'<<a.header_values<<'\t'
             <<a.controls<<'\t'<<a.compounds<<'\n';
}

Parsed load(const Codec& codec,const fs::path& input) {
    files::Map map(input);
    if (map.size%2) throw std::invalid_argument("partial ID");
    auto doc=codec.decode({reinterpret_cast<const Word*>(map.p),map.size/2});
    if (doc.partial()) throw std::invalid_argument("supply standalone tapes");
    return doc;
}

void compose(const Codec& codec,const char* dst,std::span<char*> inputs,bool interleave) {
    ReleaseWriter tx(codec);
    Lookups lookups;
    std::ofstream output(dst,std::ios::binary);
    U ordinal=0;
    auto send=[&](const Tape& tape) {
        U j=0;
        for (auto run:tape.runs)
            while (j<run.stop) lookups.add(run.scope,tape.ids[j++]);
        if (!output.write(reinterpret_cast<const char*>(tape.ids.data()),2*tape.ids.size()))
            throw std::runtime_error("short write");
    };
    auto publish=[&](const Parsed& part) {
        Accounting a;
        auto tape=tx.publish(part,&a);
        send(tape);
        release(ordinal++,tape.ids.size(),part,a);
    };
    if (interleave) {
        // The publisher explicitly chooses a key and a release at every
        // joint depth. No future occupancy determines the schedule.
        std::vector<Parsed> docs;
        Index at(inputs.size());
        for (auto path:inputs) docs.push_back(load(codec,path));
        for (bool more=true;more;) {
            more=false;
            for (size_t i=0;i<docs.size();++i) {
                auto& doc=docs[i];
                U& first=at[i];
                const auto n=doc.body.size();
                if (!n && !first) {
                    publish(doc);
                    file(i,enclosure::restore_source(doc),"");
                    ++first;
                }
                if (first>=n) continue;
                auto key=std::to_string(i);
                auto stop=first+1;
                while (stop<n && doc.section(stop).depth==doc.section(first).depth) ++stop;
                publish(doc.interval(key,first,stop));
                first=stop;
                if (first<n) more=true;
                else file(i,enclosure::restore_source(doc),key);
            }
        }
    } else for (size_t i=0;i<inputs.size();++i) {
        auto doc=load(codec,inputs[i]);
        publish(doc);
        file(i,enclosure::restore_source(doc),"");
    }
    send(tx.finish());
    if (!output.flush()) throw std::runtime_error("incomplete output");
    lookups.report();
}

void read(const Codec& codec,const char* source,const fs::path& dir) {
    fs::create_directories(dir);
    int input=View(source)=="-"?STDIN_FILENO : ::open(source,O_RDONLY);
    if (input<0) throw std::runtime_error("no input");
    ReleaseReader rx(codec);
    Lookups lookups;
    Assembly assembly;
    Accounting a;
    U ordinal=0,delivered=0,first=0;
    std::array<Word,8191> transport;
    auto* buffer=reinterpret_cast<char*>(transport.data());
    U pending=0;
    for (;;) {
        auto received=::read(input,buffer+pending,sizeof(transport)-pending);
        if (received<0 && errno==EINTR) continue;
        if (received<0) throw std::runtime_error("input error");
        if (!received) break;
        U bytes=received+pending;
        for (U j=0;j<U(bytes)/2;++j) {
            Word id=transport[j];
            auto role=rx.cursor().scope();
            auto part=rx.push(id,&a);
            lookups.add(role,id);
            if (!part) continue;
            release(ordinal++,lookups.n-first,*part,a);
            first=lookups.n;
            Bytes key=part->key;
            if (auto complete=assembly.take(std::move(*part))) {
                auto raw=enclosure::restore_source(*complete);
                write(dir/(std::to_string(delivered)+".bin"),raw);
                file(delivered++,raw,key);
            }
        }
        pending=bytes%2;
        if (pending) buffer[0]=buffer[bytes-1];
    }
    if (input!=STDIN_FILENO) ::close(input);
    if (pending || !rx.closed()) throw std::invalid_argument("no complete stream close");
    lookups.report();
}
} // namespace

int main(int argc,char** argv) try {
    if (argc<4) throw std::invalid_argument(
        "ccc_releases extract PACK ORDINAL OUT | compose|interleave DICT OUT [TAPES...] | read DICT INPUT|- DIR");
    View op=argv[1];
    if (op=="extract" && argc==5) extract(argv[2],natural(argv[3]),argv[4]);
    else {
        Codec codec(argv[2]);
        enclosure::configure_spectral_workers();
        if (op=="compose" || op=="interleave")
            compose(codec,argv[3],std::span(argv+4,argc-4),op=="interleave");
        else if (op=="read" && argc==5) read(codec,argv[3],argv[4]);
        else throw std::invalid_argument("invalid operation");
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
