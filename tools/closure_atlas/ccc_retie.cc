// Finite publications with known domains. Rank all partitions of each
// value string independently of the writer and the forward recognizer.
#include "ccc_files.h"
#include "ccc_releases.h"
#include "ccc_spelling.h"
#include "enclosure_restore.h"
#include "ccc_observations.h"

namespace retie {
using namespace ccc;
using observations::Table;
using observations::show;
using std::string;
namespace fs=std::filesystem;

struct Book {
    Codec scored,last;
    std::map<View,Word> lookup;
    Book(const fs::path& a,const fs::path& b):scored(a),last(b) {
        for (U i=0;i<scored.size();++i) lookup.emplace(scored.word(i),Word(i));
    }
    bool better(const Words& a,const Words& b) const {
        if (a.size()!=b.size()) return a.size()<b.size();
        auto longer=[&](Word x,Word y){return scored.word(x).size()>scored.word(y).size();};
        return std::lexicographical_compare(a.rbegin(),a.rend(),b.rbegin(),b.rend(),longer);
    }
    std::vector<Words> partitions(View s) const {
        if (s.empty()) return {Words{}};
        std::vector<Words> paths;
        for (size_t cuts=0;cuts<(size_t(1)<<(s.size()-1));++cuts) {
            Words path;
            size_t start=0;
            for (size_t i=1;i<=s.size();++i) {
                if (i<s.size() && !(cuts&(size_t(1)<<(i-1)))) continue;
                auto k=lookup.find(s.substr(start,i-start));
                if (k==lookup.end()) break;
                path.push_back(k->second);
                start=i;
            }
            if (start==s.size()) paths.emplace_back(std::move(path));
        }
        std::sort(paths.begin(),paths.end(),[&](auto& a,auto& b){return better(a,b);});
        return paths;
    }
};

bool has(std::span<const U> row,Word id) {
    return id/64<row.size() && ((row[id/64]>>(id%64))&1);
}

struct Node {
    std::set<Word> next;
    std::optional<U> source;
};

struct Domain {
    string name;
    U count,radix;
    bool octets=false,observed=false;
    U size() const {
        U n=1;
        for (U i=0;i<count;++i) n*=radix;
        return n;
    }
    // Nonzero octets, positive signed ranks, or observed {0,1}.
    // Up to 257 ranks, the high quotient is forced except for the
    // residue shared by ranks 128 and 256 in the 257-way case.
    Parsed source(U index,string& leaf) const {
        auto r=std::make_shared<enclosure::Relation>();
        for (U i=0;i<count;++i,index/=radix) {
            U k=index%radix;
            if (octets) leaf+=char(k+1);
            else if (radix>1) {
                leaf+=char(k<128?k:128+(k%128));
                if (radix==257 && (k==128 || k==256)) leaf+=char(k/128);
            }
            r->entries.emplace_back(i,enclosure::I(k+!observed));
        }
        if (octets) {
            Member member;
            member.source_kind="bytes";member.size=count;
            return member.parse(leaf,{});
        }
        Product p{"rank",{enclosure::Axis::fixed("site",count)},1,{"answer"},radix-observed};
        if (observed) p.encoding="observed";
        Parsed d("relation",{},{p});
        d.assign(0,r);
        return d;
    }
};

struct Metrics {
    U tilings=0,ties=0,changed=0,scored_ids=0,last_ids=0,wrong_count=0,wrong_winner=0;
    U wrong_placement=0,collisions=0,rows=0,legal=0,missing=0,extra=0,stops=0,wrong_end=0;
    U wrong_source=0,wrong_replay=0,longer=0,equal=0,bad_push=0,bad_feed=0,bad_resume=0;
    U rejected=0,accepted=0,moved=0;
    U no_tiling=0,no_minimum=0,tie_only=0;
    U unreadable=0;
    string reason;
};

struct Family {
    const Book& book;
    Domain domain;
    Words head;
    std::map<Words,Node> reference;
    // For losing paths remember whether each edge has any shortest
    // witness. A winning witness for the same edge takes precedence.
    std::map<Words,std::map<Word,bool>> competing;
    std::vector<Words> aliases;
    Metrics m;
    void enter(U x) {
        string leaf;
        auto doc=domain.source(x,leaf);
        auto all=book.partitions(leaf);
        const auto& winner=all.at(0);
        m.tilings+=all.size();
        m.ties+=all.size()>1 && all[1].size()==winner.size();
        Accounting sa,la;
        auto a=book.scored.encode(doc,&sa),b=book.last.encode(doc,&la);
        auto i=sa.layers.at(0).values,j=la.layers.at(0).values;
        if (!x) head.assign(a.ids.begin(),a.ids.begin()+i);
        m.wrong_placement+=!std::equal(head.begin(),head.end(),a.ids.begin(),a.ids.begin()+i)
                         || !std::equal(head.begin(),head.end(),b.ids.begin(),b.ids.begin()+j);
        m.changed+=a.ids!=b.ids;
        m.scored_ids+=a.ids.size()-i;
        m.last_ids+=b.ids.size()-j;
        m.wrong_count+=a.ids.size()-i!=winner.size() || b.ids.size()-j!=winner.size();
        m.wrong_winner+=!std::equal(winner.begin(),winner.end(),b.ids.begin()+j,b.ids.end())
                     || book.scored.expand(Ids(a.ids).subspan(i))!=leaf;
        Words prefix;
        for (auto id:winner) {
            reference[prefix].next.insert(id);
            prefix.push_back(id);
        }
        auto& stop=reference[prefix].source;
        m.collisions+=stop.has_value();
        stop=x;
        for (size_t i=1;i<all.size();++i) {
            const bool shortest=all[i].size()==winner.size();
            if (shortest) ++m.equal; else ++m.longer;
            prefix.clear();
            for (Word k:all[i]) {
                competing[prefix][k]|=shortest;
                prefix.push_back(k);
            }
            aliases.emplace_back(std::move(all[i]));
        }
    }

    // Each row is obtained by replaying just that prefix. Its expected
    // support is the union over *all* independent completing witnesses.
    void observe(const Words& path,const Node& expected) {
        Receiver rx(book.last);
        rx.feed(head);
        for (auto id:path) rx.push(id);
        auto row=rx.value_choices();
        m.wrong_end+=rx.done()!=expected.source.has_value();
        if (!expected.next.empty() || !row.empty()) {
            ++m.rows;
            // Partition prefix/ID pairs, rather than counting how many
            // complete losing paths happen to contain a given edge.
            U longer=0,tied=0;
            if (auto it=competing.find(path);it!=competing.end())
                for (auto [id,shortest]:it->second) if (!expected.next.contains(id)) {
                    if (shortest) ++tied; else ++longer;
                }
            m.no_tiling+=book.last.size()-expected.next.size()-longer-tied;
            m.no_minimum+=longer;
            m.tie_only+=tied;
            for (U k=0;k<book.last.size();++k) {
                bool ok=expected.next.contains(Word(k)),live=has(row,Word(k));
                m.legal+=ok;
                m.missing+=ok && !live;
                m.extra+=!ok && live;
            }
            // Exercise the actual one-ID transition independently of
            // reading the bitset. Each positive edge is replayed at the
            // child prefix. All excluded IDs must leave this cursor open.
            auto anchor=rx.anchor();
            auto offset=rx.bytes();
            for (U k=0;k<book.last.size();++k) if (!expected.next.contains(Word(k))) {
                try {rx.push(Word(k));++m.accepted;break;}
                catch (const std::invalid_argument&) {++m.rejected;}
                if (rx.anchor()!=anchor || rx.bytes()!=offset) {++m.moved;break;}
            }
        }
        if (expected.source && rx.done()) {
            ++m.stops;
            string leaf;
            auto doc=domain.source(*expected.source,leaf);
            auto got=rx.finish();
            m.wrong_source+=doc.fields!=got.fields || doc.column(0)->entries!=got.column(0)->entries ||
                            (domain.octets && enclosure::restore_source(got)!=leaf);
            auto tape=book.last.encode(got);
            m.wrong_replay+=tape.ids.size()!=head.size()+path.size() ||
                !std::equal(head.begin(),head.end(),tape.ids.begin()) ||
                !std::equal(path.begin(),path.end(),tape.ids.begin()+head.size());
        }
    }

    // Locate the first impossible ID from the independent tree. Try it
    // through both receiver entry points, then take a valid continuation
    // from that very receiver, without a restart or a prefix rewrite.
    void alternative(const Words& path,bool batch) {
        Words prefix;
        for (auto k:path) {
            if (!reference.at(prefix).next.contains(k)) break;
            prefix.push_back(k);
        }
        Receiver rx(book.last);
        rx.feed(head);
        bool rejected=false;
        try {
            if (batch) rx.feed(path);
            else for (Word k:path) rx.push(k);
        } catch (const std::invalid_argument&) {rejected=true;}
        auto& failures=batch?m.bad_feed:m.bad_push;
        if (!rejected || rx.bytes()!=head.size()+book.last.expand(prefix).size()) {
            ++failures;
            return;
        }
        try {
            while (!reference.at(prefix).source) {
                Word k=*reference.at(prefix).next.begin();
                if (!has(rx.value_choices(),k)) {++m.bad_resume;return;}
                rx.push(k);
                prefix.push_back(k);
            }
            auto got=rx.finish();
            string leaf;
            auto doc=domain.source(*reference.at(prefix).source,leaf);
            m.bad_resume+=got.column(0)->entries!=doc.column(0)->entries;
        } catch (const std::exception&) {++m.bad_resume;}
    }
    void measure(Table& cases,Table& live) {
        for (U x=0;x<domain.size();++x) enter(x);
        for (auto& [p,node]:reference) {
            try {observe(p,node);}
            catch (const std::exception& e) {++m.unreadable;if (m.reason.empty()) m.reason=e.what();}
        }
        for (auto& p:aliases) {
            alternative(p,false);
            alternative(p,true);
        }
        auto& n=reference.at({});
        cases(domain.name,domain.size(),m.tilings,m.ties,m.changed,m.scored_ids,m.last_ids,
              m.wrong_count,m.wrong_winner,m.wrong_placement,m.collisions,m.stops,
              m.wrong_source,m.wrong_replay,m.unreadable,m.reason.empty()?"-":m.reason);
        live(domain.name,book.last.size(),n.next.size(),m.rows,m.rows*book.last.size(),m.legal,
             m.missing,m.extra,m.wrong_end,m.longer,m.equal,m.bad_push,m.bad_feed,m.bad_resume,
             m.rejected,m.accepted,m.moved,m.no_tiling,m.no_minimum,m.tie_only);
    }
};

// A tiny adversarial dictionary from the earlier finite atlas. Every
// adjacent binary pair is a word. A locally winning literal can leave
// no way to finish a field with an even number of outstanding values.
void pairs(const fs::path& path,uint8_t method) {
    observations::Lexicon lex("pairs",{});
    std::ofstream file(path,std::ios::binary);
    file.exceptions(std::ios::badbit|std::ios::failbit);
    auto emit=[&](auto x){file.write(reinterpret_cast<const char*>(&x),sizeof(x));};
    file.write("CCV1",4);
    emit(method);
    emit(uint32_t(lex.word.size()));
    for (auto& w:lex.word) {
        emit(uint32_t(w.size()));emit(0.0);
        file.write(w.data(),w.size());
    }
}

void populations(const Book& book,const fs::path& out) {
    Table cases(out/"partitions.tsv","domain\tanswers\ttilings\tmultiple_minima\tchanged_paths\tscored_value_ids\tlast_value_ids\tnonminimal\twrong_tiling\twrong_controls\tcollisions\tcompleted\twrong_source\twrong_retokenized\tunreadable\treason");
    Table live(out/"actions.tsv","domain\tvocabulary\tinitial_choices\topen_prefixes\tcandidate_ids\tlive_ids\tmissing\textra\twrong_stop\tlonger_aliases\ttied_aliases\twrong_push\twrong_feed\twrong_resume\trejected_ids\taccepted_forbidden\tmoved_on_rejection\tno_valid_tiling\tonly_longer_tilings\tonly_losing_minima");
    for (auto domain:{Domain{"octets",2,255,true},Domain{"rank47",3,47},Domain{"rank11",4,11},
                      Domain{"rank257",2,257},Domain{"forced",4,1}})
        Family{book,domain}.measure(cases,live);
    pairs(out/"pairs-scored.ccv",2);
    pairs(out/"pairs-last.ccv",1);
    Book binary(out/"pairs-scored.ccv",out/"pairs-last.ccv");
    for (U n=1;n<=6;++n)
        Family{binary,{"binary"+std::to_string(n),n,2,false,true}}.measure(cases,live);
}

// Every single dictionary ID has a witness, including literal zero.
// In a 256-way rank the high digit of 128..255 is implied, so all
// 256 octets have a one-digit interpretation. No fill symbol is needed.
void vocabulary(const Book& book,const fs::path& out) {
    struct Width {U ids=0,changed=0,wrong=0,missing=0,failed=0,longer=0,through=0;};
    std::map<size_t,Width> widths;
    for (U i=0;i<book.scored.size();++i) {
        auto s=book.scored.word(i);
        auto& m=widths[s.size()];
        ++m.ids;
        m.changed+=book.last.word(i)!=s;
        Parsed doc("relation",{},{{"rank",{enclosure::Axis::fixed("site",s.size())},1,{"answer"},256}});
        auto row=std::make_shared<enclosure::Relation>();
        for (U j=0;j<s.size();++j) row->entries.emplace_back(j,1+uint8_t(s[j]));
        doc.assign(0,row);
        Accounting a;
        auto tx=book.last.encode(doc,&a);
        auto head=Ids(tx.ids).first(a.layers.at(0).values);
        m.wrong+=tx.ids.size()!=head.size()+1 || tx.ids.back()!=i;
        Receiver rx(book.last);
        rx.feed(head);
        m.missing+=!has(rx.value_choices(),Word(i));
        rx.push(Word(i));
        m.failed+=rx.finish().column(0)->entries!=row->entries;
        for (auto& path:book.partitions(s)) if (path.size()>1) {
            ++m.longer;
            Receiver other(book.last);
            other.feed(head);
            try {other.feed(path);++m.through;} catch (const std::invalid_argument&) {}
        }
    }
    Table table(out/"words.tsv","width\tids\tchanged_word\twrong_id\tmissing\twrong_source\tlonger_aliases\tpushed_before_close");
    for (auto& [w,m]:widths) table(w,m.ids,m.changed,m.wrong,m.missing,m.failed,m.longer,m.through);
}

U differences(Ids a,Ids b) {
    U n=std::min(a.size(),b.size()),d=(a.size()-n)+(b.size()-n);
    for (U i=0;i<n;++i) d+=a[i]!=b[i];
    return d;
}
U layer_changes(const Accounting& a,const Accounting& b) {
    if (a.layers.size()!=b.layers.size()) return 1;
    U changed=0;
    for (size_t i=0;i<a.layers.size();++i) {
        auto& l=a.layers[i];
        auto& r=b.layers[i];
        changed+=l.start!=r.start || l.values!=r.values || l.end!=r.end || l.depth!=r.depth ||
            l.first!=r.first || l.stop!=r.stop || l.occupied!=r.occupied || l.forced!=r.forced;
    }
    return changed;
}

void panel(const Book& book,const fs::path& input,const fs::path& out) {
    files::Ranges sources(input,"-","collection");
    Table report(out/"sources.tsv","source\tkind\tbytes\tscored_ids\tlast_ids\tchanged_ids\twrong_length\twrong_expansion\tchanged_layers\twrong_controls\tvalue_rows\tmasked_targets\tcompounds\twrong_compounds\twindows\twrong_window_words\twrong_gather_account\twrong_retokenized\twrong_physical\tfile_reparse_id_differences");
    for (U j=0;j<sources.size();++j) {
        auto& member=sources.index.items.at(j);
        auto bytes=sources[j];
        auto doc=member.parse(bytes,{});
        Accounting a,b,c;
        auto old=book.scored.encode(doc,&a);
        auto now=book.last.encode(doc,&b);
        auto& ids=now.ids;
        U controls=0,rows=0,masked=0,compounds=0;
        Receiver rx(book.last);
        for (U i=0;i<ids.size();++i) {
            auto row=rx.value_choices();
            if (rx.anchor()) {
                ++rows;
                masked+=!has(row,ids[i]);
            } else controls+=!row.empty() || i>=old.ids.size() || ids[i]!=old.ids[i];
            compounds+=ids[i]>=256;
            rx.push(ids[i]);
        }
        auto recovered=rx.finish();
        auto rebuilt=book.last.encode(recovered);
        auto file=enclosure::restore_source(recovered);
        // Read the same ID and pre-action scope windows without materializing
        // the full output tape. Include both edges and six interior draws.
        std::array<Window,8> draws;
        std::array<Words,8> buffers;
        for (size_t i=0;i<draws.size();++i) {
            auto width=std::min<size_t>(ids.size()-1,63);
            buffers[i].resize(stride(width));
            draws[i]={i,buffers[i],i==0?1:i==1?ids.size()-width:0,i?&draws[i-1]:nullptr};
        }
        Tape partial;
        book.last.write(doc,{partial,&c,nullptr,&draws.back(),false});
        U wrong=0;
        for (auto& draw:draws) {
            auto [first,width]=draw.interval(ids.size());
            Words want(stride(width));
            now.read(first,want);
            wrong+=differences(want,draw.window);
        }
        report(member.name,member.source_kind,bytes.size(),old.ids.size(),ids.size(),differences(old.ids,ids),
               old.ids.size()!=ids.size(),book.scored.expand(old.ids)!=book.last.expand(ids),layer_changes(a,b),
               controls,rows,masked,compounds,compounds!=b.compounds,draws.size(),wrong,
               layer_changes(b,c)+(b.compounds!=c.compounds)+!partial.ids.empty(),
               differences(ids,rebuilt.ids),file!=bytes,
               differences(ids,book.last.encode(member.parse(file,{})).ids));
    }
}

// No inferred cuts. One octet leaf may span omitted sites. A separate
// publication or a second declared product cannot share its last word.
void witnesses(const Book& book,const fs::path& out) {
    Table examples(out/"witnesses.tsv","source\tsupport\tscored_values\tlast_values\tfirst_choices\tafter_first\twrong_bytes");
    for (Words data:{Words{128,1},Words{128,2},Words{128,0,1},Words{128,1,168},Words{46,10,36},Words{10,10,10}}) {
        string src(data.begin(),data.end());
        Member m;
        m.source_kind="bytes";m.size=src.size();
        auto d=m.parse(src,{});
        Accounting a,b;
        auto old=book.scored.encode(d,&a);
        auto tape=book.last.encode(d,&b);
        auto& layer=b.layers.at(0);
        Ids ids(tape.ids);
        Receiver rx(book.last);
        rx.feed(ids.first(layer.values));
        auto choices=[&] {
            U n=0;
            for (U word:rx.value_choices()) n+=std::popcount(word);
            return n;
        };
        U before=choices();
        rx.push(ids[layer.values]);
        U next=choices();
        rx.feed(ids.subspan(layer.values+1));
        examples(show(data),show(ids.subspan(layer.start,layer.values-layer.start)),
                 show(Ids(old.ids).subspan(a.layers[0].values)),show(ids.subspan(layer.values)),
                 before,next,enclosure::restore_source(rx.finish())!=src);
    }
}


// Hold the first byte fixed and vary every possible answer for the
// second, including absence. Only the first experiment licenses a word
// which spans both answers. All three restore the identical source.
void cuts(const Codec& codec,const fs::path& out) {
    Table table(out/"cuts.tsv","declaration\tsecond_byte\tcases\tfirst_value_choices\tfirst_value_id\tprefix_ids\tprefix_forms\taccepted_crossing\twrong_view\twrong_bytes");
    for (string mode:{"one-leaf","two-depths","two-releases"}) {
        Member member;
        member.size=2;
        member.source_kind=mode=="one-leaf"?"bytes":"spans";
        if (mode!="one-leaf") {
            member.spans={{"outside",0,1,{}},{"inside",1,2,{0}}};
            member.bind_spans();
        }
        struct Group {U n=0,choices=0,id=0,cut=0,crossed=0,bad_view=0,bad_file=0;};
        std::map<string,Group> groups;
        std::set<Words> prefixes;
        for (U b=0;b<256;++b) {
            string raw{char(128),char(b)};
            auto doc=member.parse(raw,{});
            auto& g=groups[b==0?"absent":b==1?"1":b==3?"3":"other-present"];
            ++g.n;
            const bool released=mode=="two-releases";
            ReleaseWriter writer(codec);
            Accounting a;
            auto tx=writer.publish(released?doc.interval("bytes",0,1):doc,&a);
            const auto& layer=a.layers.front();
            auto first=layer.values;
            auto cut=first+1;
            g.id=tx.ids[first]; g.cut=cut;
            prefixes.emplace(tx.ids.begin(),tx.ids.begin()+cut);
            ReleaseReader rx(codec);
            Assembly join;
            std::optional<Parsed> file;
            auto receive=[&](Ids ids) {
                for (auto id:ids) if (auto x=rx.push(id)) file=join.take(std::move(*x));
            };
            receive(Ids(tx.ids).first(first));
            auto row=rx.value_choices();
            g.choices=0;
            for (U w:row) g.choices+=std::popcount(w);
            if (mode!="one-leaf") {
                // Try an actual pair rather than inferring rejection from
                // the mask. The valid first byte must still work afterwards.
                Word pair=codec.flat(string{char(128),char(1)}).at(0);
                g.crossed+=has(row,pair);
                try {rx.push(pair);++g.crossed;} catch (const std::invalid_argument&) {}
            }
            receive(Ids(tx.ids).subspan(first,1));
            if (mode=="two-depths") {
                g.bad_view+=!rx.cursor().at_layer() ||
                            enclosure::restore_source(rx.cursor().view())!=string{char(128),0};
            }
            if (released) g.bad_view+=file.has_value() || cut!=tx.ids.size();
            receive(Ids(tx.ids).subspan(cut));
            if (released) receive(writer.publish(doc.interval("bytes",1,2)).ids);
            receive(writer.finish().ids);
            g.bad_file+=!rx.closed() || !file || enclosure::restore_source(*file)!=raw;
        }
        for (auto& [b,g]:groups)
            table(mode,b,g.n,g.choices,g.id,g.cut,prefixes.size(),g.crossed,g.bad_view,g.bad_file);
    }
}

// Keep one public placement, discard the template's entire value tail.
// Select real actions from only the prefix and a counter. Replay compares
// complete choice sets, not just the chosen ID or its normalizer.
void generate(const Codec& codec,const fs::path& out) {
    Table table(out/"generated.tsv","counter\tchoice_counts\tdrawn_ids\tphysical_octets\twrong_rows\twrong_ids");
    Member member;
    member.source_kind="bytes";
    member.size=4;
    Accounting a;
    auto tape=codec.encode(member.parse(string{1,0,1,1},{}),&a);
    tape.ids.resize(a.layers.at(0).values);
    for (U seed=0;seed<16;++seed) {
        Receiver rx(codec);
        rx.feed(tape.ids);
        std::vector<Words> rows;
        Words selected,counts;
        while (!rx.done()) {
            auto mask=rx.value_choices();
            auto& live=rows.emplace_back();
            for (U id=0;id<codec.size();++id) if (has(mask,id)) live.push_back(Word(id));
            counts.push_back(Word(live.size()));
            auto k=live.at(choose(4*seed+selected.size(),live.size()));
            selected.push_back(k);
            rx.push(k);
        }
        auto raw=enclosure::restore_source(rx.finish());
        auto actual=codec.encode(member.parse(raw,{}));
        auto given=tape.ids;
        given.insert(given.end(),selected.begin(),selected.end());
        U wrong=0;
        for (U i=0;i<selected.size();++i) {
            Receiver replay(codec);
            replay.feed(Ids(given).first(tape.ids.size()+i));
            auto mask=replay.value_choices();
            Words live;
            for (U id=0;id<codec.size();++id) if (has(mask,id)) live.push_back(Word(id));
            wrong+=live!=rows[i];
        }
        table(seed,show(counts),show(selected),show(enclosure::octet_view(raw)),
              wrong,differences(given,actual.ids));
    }
}

// Trace the boundary between a suggested ID and the committed prefix.
// The template contributes only a declaration and a placement.
void proposals(const Codec& codec,const fs::path& out) {
    Table log(out/"proposals.tsv","occupied\tcommitted_values\tcandidate\tword\tavailable\tconsumed\tvalue_bytes_before\tvalue_bytes_after\tsite_before\tsite_after\trestored_octets");
    auto step=[&](U count,Words prefix,Word id) {
        Member member;
        member.source_kind="bytes";
        member.size=count;
        Accounting a;
        auto tape=codec.encode(member.parse(string(count,1),{}),&a);
        U head=a.layers[0].values;
        Receiver rx(codec);
        rx.feed(Ids(tape.ids).first(head));
        rx.feed(prefix);
        auto at=rx.anchor().value();
        U before=rx.bytes()-head;
        bool offered=has(rx.value_choices(),id),accepted=true;
        try {rx.push(id);} catch (const std::invalid_argument&) {accepted=false;}
        auto next=rx.anchor();
        auto after=rx.bytes()-head;
        auto file=rx.done()?show(enclosure::octet_view(enclosure::restore_source(rx.finish()))):"-";
        log(count,show(prefix),id,show(enclosure::octet_view(codec.word(id))),offered,accepted,
            before,after,at.site,next?std::to_string(next->site):"done",file);
    };
    step(2,{},518);
    for (Word k:{0,1,2,3,399}) step(2,{128},k);
    step(3,{128},399);
    step(3,{355},36);
    step(3,{46},729);
}

// Compare the existing product with two independent lookups. This is
// an observation about the retied book, never a rule for foreign books.
void factor(const Book& book,const fs::path& last,const fs::path& out) {
    auto p=ccc::dictionary(last.string());
    auto& check=p->actions().verifier();
    if (!check.count) throw std::invalid_argument("no complete spelling quotient");
    auto [edges,valid,mismatch]=check.agreement(*p);
    auto next=[&](U q,Word k){return check.links[k*(check.count+1)+q];};
    std::vector<U> close(check.count,128);
    U raw=0,rank=0,bridge=0,high=0,wrong=0;
    Word carry=book.lookup.at(string{1,char(168)});
    for (U q=0;q<check.count;++q) {
        raw+=next(q,7)==check.count;
        rank+=next(q,0)==check.count;
        bridge+=next(next(q,carry),2)==check.count;
        for (Word y=1;y<128;++y)
            if (next(q,y)!=check.count) {close[q]=y;break;}
    }
    // Can the minimum closing digit after any word ending in z be
    // looked up by z alone? Check every legal predecessor and word.
    std::array<U,256> first{};
    std::map<U,U> histogram;
    for (unsigned z=128;z<256;++z) {
        U y=1;
        while (y<128 && book.lookup.contains(string{char(z),char(y)})) ++y;
        first[z]=y;
        ++histogram[y];
    }
    for (U q=0;q<check.count;++q) for (U k=0;k<p->size();++k) {
        U z=check.last[k],dest=next(q,k);
        if (z<128 || dest==check.count) continue;
        ++high;
        wrong+=first[z]>=128 || first[z]!=close[dest];
    }
    Table stats(out/"factor.tsv","full_states\tclasses\ttransitions\taccepted\twrong_transition\tmissing_7\tmissing_0\tmissing_bridge\thigh_edges\twrong_closing_digit\tfirst_2\tfirst_3\tfirst_4");
    stats(check.group.size(),check.count,edges,valid,mismatch,raw,rank,bridge,
          high,wrong,histogram[2],histogram[3],histogram[4]);

    Table rows(out/"threshold.tsv","kind\tceiling\tvalues\tprefixes\tcandidate_ids\tlive\twrong_row\twrong_single\tatom_141_at_start");
    for (U ceiling:std::array<U,11>{0,1,127,128,255,256,269,397,525,65535,UINT64_MAX-1}) {
        bool octets=ceiling==0;
        enclosure::Interval initial=octets?enclosure::Interval{1,255}:enclosure::Interval{0,ceiling};
        for (U n:std::array<U,6>{1,2,3,12,13,U(1)<<48}) {
            U compared=0,live=0,bits=0,single=0,atom=0;
            for (Words prefix:{Words{},Words{128},Words{141},Words{168},Words{141,399}}) {
                Actions a(*p,n,initial,octets);
                U q=0;
                for (Word k:prefix) {
                    if (!a.allows(k)) {q=check.count;break;}
                    a.take(k);
                    q=next(q,k);
                }
                if (q==check.count || !a.remaining) continue;
                auto& row=a.row();
                if (prefix.empty()) atom=row.has(141);
                for (U k=0;k<p->size();++k) {
                    auto h=a.current.digit;
                    size_t paid=0;
                    bool fits=consume_word(p->word(k),octets,initial,h,paid);
                    U need=paid;
                    if (fits && h!=initial) need+=1+(h.hi<first[check.last[k]]);
                    bool ok=next(q,k)!=check.count && fits && a.remaining>=need;
                    ++compared;
                    live+=ok;
                    bits+=ok!=row.has(k);
                    single+=ok!=a.allows(k);
                }
            }
            rows(octets?"octet":"rank",initial.hi,n,compared/p->size(),compared,live,bits,single,atom);
        }
    }
}

} // namespace retie
int main(int argc,char** argv) try {
    if (argc!=5) throw std::invalid_argument("usage: ccc_retie SCORED.CCV LAST.CCV SOURCES.TSV OUT");
    namespace fs=std::filesystem;
    fs::path out=argv[4];
    fs::create_directories(out);
    retie::Book book(argv[1],argv[2]);
    retie::factor(book,argv[2],out);
    retie::proposals(book.last,out);
    retie::vocabulary(book,out);
    retie::populations(book,out);
    retie::witnesses(book,out);
    retie::cuts(book.last,out);
    retie::generate(book.last,out);
    retie::panel(book,argv[3],out);
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
