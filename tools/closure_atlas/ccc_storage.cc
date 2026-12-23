// Measure the logical and physical cost of varying only the negative
// space of the published sparse meter. This executable records requests
// to replaceable C++ allocation functions on its own calling thread.
#include <cstdlib>
#include <new>
#include "ccc_files.h"
#include "ccc_codec.h"
#include "enclosure_restore.h"
#include "ccc_observations.h"

namespace requests {
struct Counter {
    size_t calls=0,requested=0,largest=0;
};
static thread_local Counter* current;
struct Interval {
    Counter* previous=current;
    explicit Interval(Counter& c) {current=&c;}
    ~Interval() {current=previous;}
};
void* allocate(size_t n,size_t alignment=0) {
    if (current) {
        ++current->calls;
        current->requested+=n;
        current->largest=std::max(current->largest,n);
    }
    void* value=nullptr;
    if (alignment) {
        if (posix_memalign(&value,alignment,std::max<size_t>(n,1))) throw std::bad_alloc();
    } else value=std::malloc(n?n:1);
    if (!value) throw std::bad_alloc();
    return value;
}
}
void* operator new(size_t n) {return requests::allocate(n);}
void* operator new[](size_t n) {return requests::allocate(n);}
void* operator new(size_t n,std::align_val_t a) {return requests::allocate(n,size_t(a));}
void* operator new[](size_t n,std::align_val_t a) {return requests::allocate(n,size_t(a));}
void operator delete(void* p) noexcept {std::free(p);}
void operator delete[](void* p) noexcept {std::free(p);}
void operator delete(void* p,size_t) noexcept {std::free(p);}
void operator delete[](void* p,size_t) noexcept {std::free(p);}
void operator delete(void* p,std::align_val_t) noexcept {std::free(p);}
void operator delete[](void* p,std::align_val_t) noexcept {std::free(p);}
void operator delete(void* p,size_t,std::align_val_t) noexcept {std::free(p);}
void operator delete[](void* p,size_t,std::align_val_t) noexcept {std::free(p);}

namespace observations {
using ccc::Codec;
using ccc::Receiver;
using ccc::Ids;
using ccc::Tape;
using ccc::Accounting;
using enclosure::Parsed;

Parsed read_meter(const Codec& literals,const fs::path& path) {
    ccc::files::Map file(path);
    auto raw=file.part(0,file.size);
    ccc::Words ids;
    for (unsigned char b:raw) ids.push_back(b);
    return literals.decode(ids);
}

// Keep the four reading sites and their values. The two indexed metadata
// edits keep their meanings (fixed offset, final offset). Vary one domain
// at a time, then vary the number of occupied rows at fixed extent.
Parsed stretch(const Parsed& a,U n,U h,U repetitions=1) {
    auto roots=a.chart.roots;
    roots.at(0).axes.at(0).ends={n};
    Parsed b(a.kind(),{a.layout(0)},std::move(roots));
    auto extra=std::make_shared<enclosure::Relation>();
    auto& src=enclosure::bindings(a.fields.at(5));
    extra->entries.emplace_back(src[0].site,src[0].value);
    extra->entries.emplace_back(h-1,src[1].value);
    b.fields.emplace_back(enclosure::Indexed{h,extra});
    auto readings=std::make_shared<enclosure::Relation>();
    for (U i=0;i<repetitions;++i) for (auto e:a.body.at(0)->entries)
        readings->entries.emplace_back(8*i+e.site,e.value);
    b.assign(0,readings);
    return b;
}
void storage(const Codec& book,const Codec& literals,const Parsed& source,
             Bytes series,Table& table) {
    requests::Counter encoder,decoder;
    Accounting a;
    Tape ids;
    {
        requests::Interval capture(encoder);
        ids=book.encode(source,&a);
    }
    auto restored=[&] {
        requests::Interval capture(decoder);
        Receiver rx(book);
        for (auto id:ids.ids) rx.push(id);
        return rx.finish();
    }();
    auto& meta=std::get<enclosure::Indexed>(source.fields.at(5));
    const auto& body=a.layers.at(0);
    auto& recovered=std::get<enclosure::Indexed>(restored.fields.at(5));
    auto expected=literals.encode(source);
    auto actual=literals.encode(restored);
    table(series,meta.first,meta.second->entries.size(),body.sites,body.occupied,
          body.forced,a.header_support,a.header_values,body.values-body.start,body.end-body.values,
          ids.ids.size(),ids.runs.size(),recovered.second->entries.size(),restored.body[0]->entries.size(),
          encoder.calls,encoder.requested,encoder.largest,decoder.calls,decoder.requested,
          decoder.largest,expected.ids!=actual.ids);
}
void meters(const Codec& book,const fs::path& dir,const fs::path& out) {
    Table table(out/"storage.tsv","series\tmetadata_extent\tmetadata_edits\tbody_extent\toccupied\tforced_values\theader_support\theader_xors\tbody_placement\tbody_values\tids\tscope_runs\tdecoded_edits\tdecoded_occupied\tencode_requests\tencode_bytes\tencode_largest\tdecode_requests\tdecode_bytes\tdecode_largest\tliteral_differences");
    Codec literals("-");
    auto a=read_meter(literals,dir/"meter.cl");
    for (auto name:{"meter","reordered","silent","measured","changed","updated"})
        storage(book,literals,read_meter(literals,dir/(string(name)+".cl")),name,table);
    constexpr U keep=1000000000;
    for (unsigned k:{8,12,16,20,24,28,32,36,40,44,48,52,56}) {
        U size=(U(1)<<k)-1;
        storage(book,literals,stretch(a,size,keep),"body",table);
        storage(book,literals,stretch(a,keep,size),"header",table);
        storage(book,literals,stretch(a,size,size),"both",table);
    }
    for (U scale:{1,16,256,4096,16384}) {
        auto full=stretch(a,keep,keep,scale);
        storage(book,literals,full,"occupied",table);
        auto flags=full.presence();
        auto roots=flags.chart.roots;
        Parsed instance(full.kind(),{full.layout(0)},std::move(roots));
        instance.fields.push_back(full.fields.at(5));
        instance.body=std::move(flags.body);
        storage(book,literals,instance,"singleton",table);
    }
}

// The physical language of byte strings through length two is finite.
// At width two the only competing spellings are two atoms and the
// unique compound, if present. A zero is omitted only at a byte site.
struct Short {
    U possible=0,observed=0,unavailable=0,lost=0,live=0,placed=0,values=0;
    U wrong_support=0,wrong_values=0,wrong_scope=0,merged=0,aliases=0,push=0,accepted=0;
    string first,detail;
};
void words(const Codec& book,const fs::path& out) {
    Table table(out/"short.tsv","width\toccupancy\tphysical_cases\tobserved\tunavailable\twrong_inverse\toccupied\tplacement_ids\tvalue_ids\twrong_support\twrong_values\twrong_scope\tcompounds\tequal_expansion_aliases\tpushed_before_close\taccepted_after_close\tfirst_alias\treason");
    std::map<Bytes,ccc::Word> compounds;
    for (U i=256;i<book.size();++i) if (book.word(i).size()==2) compounds.emplace(book.word(i),i);
    for (U width:{0,1,2}) {
        ccc::Member m;
        m.source_kind="bytes";m.size=width;
        array<Short,4> summary{};
        for (U i=0;i<(U(1)<<(width*8));++i) {
            auto src=enclosure::le(i,width);
            U mask=0;
            ccc::Words required;
            for (U j=0;j<width;++j) if (src[j]) {
                mask|=1u<<j;
                required.push_back(uint8_t(src[j]));
            }
            auto& a=summary[mask];
            ++a.possible;
            try {
                Accounting info;
                auto tx=book.encode(m.parse(src,{}),&info);
                auto& l=info.layers.at(0);
                auto support=Ids(tx.ids).subspan(l.start,l.values-l.start);
                ccc::Words expected;
                if (width) expected.push_back(required.size());
                if (width==2 && required.size()==1) expected.push_back(mask==2);
                a.wrong_support+=!std::equal(support.begin(),support.end(),expected.begin(),expected.end());
                a.live+=required.size();
                a.placed+=support.size();
                a.values+=l.end-l.values;
                auto e=compounds.find(src);
                const bool alias=required.size()==2 && e!=compounds.end();
                auto best=alias?ccc::Words{e->second}:required;
                a.merged+=alias;
                a.wrong_values+=!std::equal(tx.ids.begin()+l.values,tx.ids.end(),best.begin(),best.end());
                Receiver rx(book);
                for (U t=0;t<tx.ids.size();++t) {
                    auto site=rx.anchor();
                    if (t<l.values) a.wrong_scope+=site.has_value();
                    else {
                        U location=mask==2?1:t-l.values;
                        a.wrong_scope+=!site || *site!=Receiver::Anchor{0,location,0};
                    }
                    rx.push(tx.ids[t]);
                }
                a.lost+=enclosure::restore_source(rx.finish())!=src;
                a.lost+=enclosure::restore_source(book.decode(tx.ids))!=src;
                if (alias) {
                    auto wrong=tx.ids;
                    wrong.resize(l.values);
                    wrong.insert(wrong.end(),required.begin(),required.end());
                    if (book.expand(wrong)==book.expand(tx.ids) && wrong!=tx.ids) {
                        ++a.aliases;
                        if (a.first.empty()) a.first=show(required)+"->"+show(best);
                        try {
                            Receiver candidate(book);
                            for (auto token:wrong) candidate.push(token);
                            ++a.push;
                            candidate.finish();
                            ++a.accepted;
                        } catch(const invalid_argument&) {}
                    }
                }
                ++a.observed;
            } catch(const std::exception& e) {++a.unavailable;a.detail=e.what();}
        }
        for (U j=0;j<(U(1)<<width);++j) {
            auto& a=summary[j];
            table(width,j,a.possible,a.observed,a.unavailable,a.lost,a.live,a.placed,a.values,
                  a.wrong_support,a.wrong_values,a.wrong_scope,a.merged,a.aliases,a.push,a.accepted,
                  a.first.empty()?"-":a.first,a.detail.empty()?"-":a.detail);
        }
    }
}

// The same physical bytes under two declarations. The stack declares
// inheritance from the preceding snapshot. For ordinary bytes the
// default is always zero. Input storage and the required final physical
// output are outside the three allocation observations.
void snapshots(const Codec& book,const fs::path& out) {
    Table table(out/"snapshots.tsv","source\tvariant\tbytes\tsnapshots\texpected_entries\tobserved_entries\tentry_differences\tpayload_octets\tplacement_ids\tvalue_ids\tids\tparse_bytes\tparse_largest\tencode_bytes\tencode_largest\tdecode_bytes\tdecode_largest\twrong_recovered_entries\twrong_file");
    constexpr U stride=1024;
    for (U n:{1,4,16,64}) {
        const U count=n*1024;
        string raw(count*stride,0);
        for (string pattern:{"empty","repeat","clear"}) {
            constexpr array<U,4> sites{0,1,5,6};
            constexpr array<unsigned char,4> samples{1,168,128,1};
            if (pattern=="repeat") {
                for (U i=0;i<count;++i) for (U j=0;j<4;++j)
                    raw[i*stride+sites[j]]=char(samples[j]);
            }
            if (pattern=="clear") raw[(count-1)*stride+sites[2]]=0;
            for (bool stack:{true,false}) {
                ccc::Member m;
                m.source_kind=stack?"stack":"bytes";
                m.size=raw.size();
                if (stack) m.stride=stride;
                requests::Counter parse,encode,decode;
                auto observed=[&] {
                    requests::Interval capture(parse);
                    return m.parse(raw,{});
                }();
                U owed=pattern=="empty"?0:stack?4+(pattern=="clear"):4*count-(pattern=="clear");
                auto& row=observed.body.at(0)->entries;
                U offsets=0,wrong=0;
                auto expect=[&](U i,U j) {
                    wrong+=offsets>=row.size() || row[offsets].site!=stride*i+sites[j] ||
                           uint8_t(row[offsets].value)!=samples[j];
                    ++offsets;
                };
                if (pattern!="empty") {
                    for (U i=0;i<(stack?1:count);++i) for (U j=0;j<4;++j) {
                        if (!stack && pattern=="clear" && i==count-1 && j==2) continue;
                        expect(i,j);
                    }
                    if (stack && pattern=="clear") expect(count-1,2);
                }
                wrong+=offsets!=owed || row.size()!=owed;
                Accounting info;
                Tape tape;
                {
                    requests::Interval capture(encode);
                    tape=book.encode(observed,&info);
                }
                auto received=[&] {
                    requests::Interval capture(decode);
                    Receiver r(book);
                    for (auto id:tape.ids) r.push(id);
                    return r.finish();
                }();
                auto& layer=info.layers.at(0);
                auto payload=book.expand(Ids(tape.ids).subspan(layer.values));
                wrong+=payload.size()!=owed || info.layers.size()!=1 || layer.occupied!=owed;
                for (U k=0;k<std::min(payload.size(),row.size());++k)
                    wrong+=uint8_t(payload[k])!=uint8_t(row[k].value);
                table(m.source_kind,pattern,raw.size(),count,owed,row.size(),wrong,payload.size(),
                      layer.values-layer.start,layer.end-layer.values,tape.ids.size(),
                      parse.requested,parse.largest,encode.requested,encode.largest,
                      decode.requested,decode.largest,row!=received.body.at(0)->entries,
                      enclosure::restore_source(received)!=raw);
            }
        }
    }
}

#include "ccc_physical.h"
} // namespace observations

int main(int argc,char** argv) {
    if (argc!=4) {
        std::cerr<<"usage: ccc_storage MINGRAM.CCV|- METER_DIRECTORY OUTPUT_DIRECTORY\n";
        return 2;
    }
    try {
        std::filesystem::create_directories(argv[3]);
        const ccc::Codec book(argv[1]);
        observations::meters(book,argv[2],argv[3]);
        observations::words(book,argv[3]);
        observations::snapshots(book,argv[3]);
        observations::physical::enumerate(book,argv[3]);
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
