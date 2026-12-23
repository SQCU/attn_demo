#pragma once

// This family starts at physical files. Its expected tokens are written
// directly from three bytes, without consulting the parser or the chart.
// The first publication is shared history. It is decoded before any of
// the 3*256*256 possible independent following publications is opened.
namespace physical {
using ccc::Words;
using ccc::Word;
using Slice=ccc::Ids;

string atom(unsigned m,unsigned high,unsigned low) {
    // <4sBBBBIff>, u32 extent, six lower and six upper binary32 limits,
    // then the six FSQ8 bytes of one rank-one, single-channel atom.
    using enclosure::le;
    string s="CHP1";
    s+=string{1,1,8,0}+le(1,4)+le(0x3e000000,4)+le(0,4); // sigma=1/8, t=0
    s+=le(256+m,4)+string(24,0);
    for (unsigned j=0;j<6;++j) s+=le(0x3f800000,4);
    s+=char((high&240)|(low>>4));
    s+=string(4,0);
    s+=char((high<<4)|(low&15));
    return s;
}

// The first and fifth sections can be occupied. The first has one
// site. The fifth has two sites of which only site one can be present.
unsigned mask(unsigned pair) {return unsigned(pair>=16)+2*unsigned(pair%16!=0);}
const array<Words,4> support{{{0},{1,0},{1,4,1,1},{2,0,0,2,1,1}}};
Words values(unsigned pair) {
    Words v;
    if (pair>=16) v.push_back(pair/16-1);
    if (pair%16) v.push_back(pair%16-1);
    return v;
}
bool same(Slice x,Slice y) {return std::equal(x.begin(),x.end(),y.begin(),y.end());}

struct Counts {
    U possible=0,seen=0,wrong[6]{},roles=0,view=0,bytes=0,bulk=0,control=0;
    U changed_coarse=0,changed_whole=0;
    string error;
};
struct Family {
    const Codec& book;
    ccc::Member source;
    enclosure::Fields prior;
    Table examples;
    explicit Family(const Codec& codec,const fs::path& out)
        :book(codec),examples(out/"examples.tsv","extent\tcenter\timag\tmetadata_placement\tmetadata_xor\thigh_placement\thigh_ranks\tlow_placement\tlow_ranks\twhole_placement") {
        auto first=atom(1,0,0);
        source.source_kind="chp";
        source.size=first.size();
        auto previous=book.decode(book.encode(source.parse(first,{})).ids);
        if (enclosure::restore_source(previous)!=first) throw invalid_argument("preceding physical file");
        prior=std::move(previous.fields);
    }
    void observe(Counts& a,unsigned m,unsigned h,unsigned l,Words& reference,Words& control) {
        ++a.possible;
        try {
            auto raw=atom(m,h,l);
            auto doc=source.parse(raw,{});
            Accounting plan;
            auto tape=book.encode(doc,&plan,true,prior);
            // A continuation of 9 fields. The 4-byte extent is field 6.
            // Its first octet changes exactly when m differs from 1.
            const auto& high=plan.layers.at(0);
            const auto& low=plan.layers.at(1);
            const array<U,7> edges{0,plan.header_support,high.start,high.values,
                                   high.end,low.values,tape.ids.size()};
            const array<Words,6> expect{
                m==1 ? Words{2,9,0} : Words{2,9,1,6,4,1,0},
                m==1 ? Words{} : Words{Word(m^1)},
                support[mask(h)],values(h),support[mask(l)],values(l)};
            Slice t(tape.ids);
            auto slice=[&](U j){return t.subspan(edges[j],edges[j+1]-edges[j]);};
            for (U j=0;j<6;++j) a.wrong[j]+=!same(slice(j),expect[j]);
            a.wrong[4]+=high.end!=low.start || plan.layers.size()!=2 || low.end!=t.size();
            if (!l) reference.assign(t.begin(),t.begin()+high.end);
            else a.changed_coarse+=!same(reference,t.first(high.end));

            // Every comparison is made with a reader seeing only this
            // prefix and the previous *received* declaration.
            Receiver online(book,prior),batch(book,prior);
            Words page(ccc::stride(t.size()-1));
            tape.read(0,page);
            for (U j=0;j<t.size();++j) {
                auto scope=online.scope();
                auto site=online.anchor();
                if (j+1<t.size()) a.roles+=scope!=page[t.size()+j] ||
                    t[j]!=page[j] || t[j+1]!=page[j+1];
                if (j<high.start) a.roles+=site || scope!=(j<edges[1]?0:1);
                else {
                    bool fine=j>=low.start;
                    auto start=fine?low.values:high.values;
                    if (j<start) a.roles+=site || scope!=2;
                    else {
                        bool first=(fine?l:h)>=16 && j==start;
                        Receiver::Anchor address{U(fine?5:0)+U(first?0:4),U(!first),0};
                        a.roles+=!site || *site!=address;
                    }
                }
                online.push(t[j]);
                if (j+1==high.end) {
                    batch.feed(t.first(high.end));
                    auto coarse=atom(m,h,0);
                    a.view+=online.done() || online.visible().size()!=5 ||
                        !online.at_layer() || !batch.at_layer() || batch.done() ||
                        batch.visible().size()!=5 || batch.scope()!=online.scope() ||
                        enclosure::restore_source(online.view())!=coarse ||
                        enclosure::restore_source(batch.view())!=coarse;
                }
            }
            batch.feed(t.subspan(low.start));
            a.bytes+=enclosure::restore_source(online.finish())!=raw;
            a.bulk+=enclosure::restore_source(batch.finish())!=raw;

            // Negative control. Whole placement discloses the occupancy
            // of both nibbles, while still being an exact file inverse.
            Accounting whole;
            auto flat=book.encode(doc,&whole,false,prior);
            Receiver all(book,prior);
            all.feed(flat.ids);
            a.control+=enclosure::restore_source(all.finish())!=raw;
            const auto& both=whole.layers.at(0);
            Slice prefix=Slice(flat.ids).first(both.values+expect[3].size());
            if (!l) control.assign(prefix.begin(),prefix.end());
            else a.changed_whole+=!same(control,prefix);
            if ((h==0 || h==16 || h==18) && (l==0 || l==3 || l==37))
                examples(256+m,unsigned(uint8_t(raw[72])),unsigned(uint8_t(raw[77])),
                         show(slice(0)),show(slice(1)),show(slice(2)),show(slice(3)),
                         show(slice(4)),show(slice(5)),show(prefix.subspan(both.start,both.values-both.start)));
            ++a.seen;
        } catch (const std::exception& ex) {
            if (a.error.empty()) a.error=ex.what();
        }
    }
};

void enumerate(const Codec& book,const fs::path& out) {
    Family file(book,out);
    Table table(out/"physical.tsv","extent\thigh_support\tlow_support\tpossible\tobserved\twrong_meta_placement\twrong_xor\twrong_high_placement\twrong_high_rank\twrong_low_placement\twrong_low_rank\twrong_role_or_site\twrong_open_view\twrong_online_bytes\twrong_prefill_bytes\twrong_whole_bytes\tstaged_changed_with_low\twhole_changed_with_low\treason");
    for (unsigned m:{0,1,2}) {
        Counts counts[4][4]{};
        for (unsigned h=0;h<256;++h) {
            Words reference,control;
            for (unsigned l=0;l<256;++l)
                file.observe(counts[mask(h)][mask(l)],m,h,l,reference,control);
        }
        for (unsigned h=0;h<4;++h) for (unsigned l=0;l<4;++l) {
            auto& a=counts[h][l];
            table(256+m,h,l,a.possible,a.seen,a.wrong[0],a.wrong[1],a.wrong[2],
                  a.wrong[3],a.wrong[4],a.wrong[5],a.roles,a.view,a.bytes,a.bulk,
                  a.control,a.changed_coarse,a.changed_whole,a.error.empty()?"-":a.error);
        }
    }
}
} // namespace physical
