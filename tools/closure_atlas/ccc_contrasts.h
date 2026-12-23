#pragma once

// Compare the actual prefix, including the scopes of its input positions.
// Run ends are a batching index. Neither those ends nor the final length
// of the record belongs to the network's evidence at a cut.
inline bool same_prefix(const Tape& a,U k,const Tape& b,U n) {
    if (k!=n || a.ids.size()<k || b.ids.size()<k ||
        !std::equal(a.ids.begin(),a.ids.begin()+k,b.ids.begin())) return false;
    for (U pos=0,i=0,j=0;pos<k;) {
        auto& u=a.runs.at(i);
        auto& v=b.runs.at(j);
        if (u.scope!=v.scope) return false;
        pos=std::min(u.stop,v.stop);
        i+=pos==u.stop;
        j+=pos==v.stop;
    }
    return true;
}
struct Pair {
    U layer,section,depth,n,live;
    bool placement;
    U before,protected_ids,different_at,earlier_changes,unresponsive;
    U coarse() const {return before>0;}
};
struct Counterfactual {
    vector<Pair> pairs;
    U opportunities=0,values=0,placement=0,earlier=0,lost=0,missed=0;
    U high=0,low=0,recovered=0,prior=0,inherited=0;
    void single(const Codec& codec,const Parsed& doc,const Accounting& plan,
                const Tape& original,U i,U j,std::optional<enclosure::I> value,bool change_support) {
        const auto& layer=plan.layers[i];
        auto modified=doc;
        auto& a=doc.body[j]->entries;
        modified.body[j]=std::make_shared<enclosure::Relation>();
        auto& b=modified.body[j]->entries;
        if (change_support) {
            if (a.empty()) b.emplace_back(0,value.value());
            ++placement;
        } else {
            b.reserve(a.size());
            for (auto e:a) b.emplace_back(e.site,b.empty()?value.value():e.value);
            ++values;
        }
        Accounting second;
        auto after=codec.encode(modified,&second);
        auto& right=second.layers.at(i);
        auto leftcut=change_support?layer.start:layer.values;
        auto rightcut=change_support?right.start:right.values;
        bool leak=!same_prefix(original,leftcut,after,rightcut);
        // The site set determines the support spelling bijectively,
        // and a non-forced rank determines its value string bijectively.
        auto span=[](const Tape& x,const ccc::Layer& l,bool support) {
            return Ids(x.ids).subspan(support?l.start:l.values,
                                     support?l.values-l.start:l.end-l.values);
        };
        auto x=span(original,layer,change_support),y=span(after,right,change_support);
        auto split=std::mismatch(x.begin(),x.end(),y.begin(),y.end());
        bool missed_change=split.first==x.end() && split.second==y.end();
        auto delta=std::distance(x.begin(),split.first);
        lost+=leak; missed+=missed_change;
        earlier+=i!=0;
        pairs.push_back({i,j,layer.depth,std::get<0>(doc.chart.shape[j]),a.size(),change_support,
                         i,leftcut,leftcut+delta,U(leak),U(missed_change)});
    }
    void compare(const Codec& codec,const Parsed& doc,const Accounting& plan,const Tape& original,U seed) {
        // A deterministic, payload-independent first section per layer.
        // Search cyclically for a site admitting a different value.
        for (U i=0;i<plan.layers.size();++i) {
            const auto& l=plan.layers[i];
            auto n=l.stop-l.first;
            bool site=false,placed=false;
            for (U r=0;r<n && (!site || !placed);++r) {
                U j=l.first+(ccc::choose(seed+i,n)+r)%n;
                auto& a=doc.body[j]->entries;
                auto [size,p,m,mode,d]=doc.chart.shape[j];
                if (!size) continue;
                std::optional<enclosure::I> v;
                if (p && (a.empty() || a[0].value!=1)) v=1;
                else if (m && (a.empty() || a[0].value!=-1)) v=-1;
                else if (mode==1 && (a.empty() || a[0].value)) v=0;
                else if (p>=2) v=2;
                else if (m>=2) v=-2;
                if (!placed && (!a.empty() || v)) {
                    ++opportunities;
                    single(codec,doc,plan,original,i,j,v,true);
                    placed=true;
                }
                if (!site && !a.empty() && v) {
                    ++opportunities;
                    single(codec,doc,plan,original,i,j,v,false);
                    site=true;
                }
            }
        }
    }

    // A real raw-source contrast on the historical CHP1 parameter table.
    // Change a low nibble without changing its high nibble or the
    // acquisition metadata. Reparse and compare every original byte.
    void precision(const Codec& codec,const ccc::Member& m,Bytes raw,const Parsed& a,
                   const Accounting& plan,const Tape& original) {
        enclosure::AtomTable table(a.layout(0),a.layout(1));
        U first=table.header;
        for (auto n:table.sizes()) first+=n;
        if (raw.size()==first) return;
        auto& early=plan.layers.at(0);
        auto& late=plan.layers.at(1);
        for (bool support:{true,false}) {
            U k=first;
            while (k<raw.size() && !(raw[k]&15) && !support) ++k;
            if (k==raw.size()) continue;
            string changed(raw);
            auto mask=uint8_t(raw[k])&15;
            changed[k]=char((uint8_t(raw[k])&240)|(support?(mask?0:1):(mask==1?2:1)));
            auto b=m.parse(changed,{});
            Accounting info;
            auto after=codec.encode(b,&info);
            auto restored=enclosure::restore_source(codec.decode(after.ids));
            ++low;
            recovered+=restored==changed;
            high+=same_prefix(original,early.end,after,info.layers.at(0).end) &&
                  (support || same_prefix(original,late.values,after,info.layers.at(1).values)) &&
                  after.ids!=original.ids;
        }
    }

    // Independently inherit the preceding complete declaration. The entire
    // next header after the tag is the field count and the empty support.
    void carry(const Codec& codec,const Parsed& doc,const Tape& initial,const Accounting& plan) {
        Accounting later;
        auto repeated=codec.encode(doc,&later,true,doc.fields);
        U end=later.header_support+later.header_values;
        auto header=codec.expand(Ids(repeated.ids).first(end));
        Questions q;
        q.tape=header;
        q.literal(Questions::frame,2);
        q.bounded(Questions::fields,4,UINT64_MAX,doc.fields.size());
        q.bounded(Questions::fields,0,doc.fields.size(),0);
        ++prior;
        U edits=0;
        for (auto& c:q.count) edits+=c.different;
        auto start=plan.header_support+plan.header_values;
        Receiver rx(codec,codec.decode(initial.ids).fields);
        rx.feed(repeated.ids);
        inherited+=q.pos==header.size() && !edits && !later.header_values &&
            std::equal(initial.ids.begin()+start,initial.ids.end(),
                       repeated.ids.begin()+end,repeated.ids.end()) &&
            !different_facts(doc,rx.finish());
    }
};


// Feed one ID into a new reader as each is published. The next publication
// is constructed only once the preceding one has already been consumed.
// Counts are declared sections per release. They are not time samples.
struct Releases {
    U count=0,ids=0,scope_errors=0,early=0,read=0,min=gap,max=0;
    Difference difference;
    void perform(const Codec& codec,const Parsed& doc,Bytes physical,U seed,bool small) {
        ccc::ReleaseWriter tx(codec);
        ccc::ReleaseReader rx(codec);
        ccc::Assembly join;
        std::optional<Parsed> assembled;
        auto deliver=[&](Tape tape,bool close) {
            size_t k=0;
            for (auto& run:tape.runs) while (k<run.stop) {
                auto scope=rx.cursor().scope();
                scope_errors+=scope!=run.scope;
                auto got=rx.push(tape.ids[k++]);
                ++ids;
                if (got) {
                    ++read;
                    early+=close || k!=tape.ids.size();
                    auto piece=join.take(std::move(*got));
                    if (piece) {
                        early+=assembled.has_value();
                        assembled=std::move(piece);
                    }
                }
            }
            early+=k!=tape.ids.size();
        };
        auto n=doc.body.size();
        for (U begin=0;begin<n || (!n && !count);) {
            auto want=small?3+ccc::choose(seed+count,5):63+ccc::choose(seed+count,66);
            U end=std::min<U>(n,begin+want);
            min=std::min(min,end-begin);max=std::max(max,end-begin);
            deliver(tx.publish(n?doc.interval("X",begin,end):doc),false);
            ++count;
            early+=read!=count || assembled.has_value()!=(end==n);
            begin=end;
        }
        deliver(tx.finish(),true);
        early+=!rx.closed();
        difference.compare(physical,enclosure::restore_source(assembled.value()));
    }
    void write(Table& out,const Input& x,Bytes schedule) const {
        out(x.label,x.ordinal,x.kind,schedule,count,min,max,ids,read,scope_errors,early,
            difference.examined,difference.changed,difference.lost,difference.extra);
    }
};


// A reader stopped at a real token cut has to expose exactly the
// announced sections and remain resumable. The optional baseline in
// view() must not make those unread relations visible on the cursor.
struct Disclosure {
    U layer,end,expected,visible,open,hidden,wrong_cut,wrong_facts,wrong_resume;
};
vector<Disclosure> disclosures(const Codec& codec,const Parsed& source,
                              const Tape& t,const Accounting& a,Bytes raw) {
    vector<Disclosure> results;
    Receiver rx(codec);
    auto expected=source;
    auto absent=std::make_shared<enclosure::Relation>();
    std::fill(expected.body.begin(),expected.body.end(),absent);
    U hidden=0;
    for (auto& relation:source.body) hidden+=relation->entries.size();
    U pos=0;
    for (auto& l:a.layers) {
        for (U i=l.first;i<l.stop;++i) {
            expected.body[i]=source.body.at(i);
            hidden-=source.body[i]->entries.size();
        }
        rx.feed(Ids(t.ids).subspan(pos,l.end-pos));
        pos=l.end;
        U visible=rx.visible().size();
        U wrong=!rx.at_layer() || rx.layers()!=results.size()+1 || visible!=l.stop ||
                rx.done()!=(l.stop==source.body.size());
        U rows=0;
        if (rx.at_layer()) rows=different_facts(expected,rx.view());
        auto read=rx.visible();
        for (U i=l.first;i<l.stop;++i)
            rows+=i>=read.size() || read[i]->entries!=source.body[i]->entries;
        results.push_back({results.size(),l.end,l.stop,visible,!rx.done(),hidden,wrong,rows,
                           read.size()!=visible});
    }
    results.back().wrong_resume+=pos!=t.ids.size() || enclosure::restore_source(rx.finish())!=raw;
    return results;
}

struct Contrasts {
    vector<Disclosure> cuts;
    Counterfactual changes;
    Releases small,large;
    string detail,phase="parse";
    U layers=0;
    void run(const Codec& codec,const ccc::Member& m,Bytes raw,U seed) {
        try {
            auto doc=m.parse(raw,{});
            phase="encode";
            Accounting plan;
            auto original=codec.encode(doc,&plan);
            layers=plan.layers.size();
            phase="prefix replay";
            cuts=disclosures(codec,doc,original,plan,raw);
            phase="intervention";
            changes.compare(codec,doc,plan,original,seed);
            phase="physical";
            if (doc.kind()=="chp") changes.precision(codec,m,raw,doc,plan,original);
            phase="prior";
            changes.carry(codec,doc,original,plan);
            phase="small";
            small.perform(codec,doc,raw,seed,true);
            phase="large";
            large.perform(codec,doc,raw,seed,false);
            phase="complete";
        } catch(const std::exception& e) {detail=e.what();}
    }
    void write(const Input& x,Table& report,Table& pairs,Table& streams,Table& views) const {
        for (auto& v:cuts)
            views(x.label,x.ordinal,x.kind,v.layer,v.end,v.expected,v.visible,v.open,v.hidden,
                  v.wrong_cut,v.wrong_facts,v.wrong_resume);
        auto& c=changes;
        report(x.label,x.ordinal,x.kind,phase,detail.empty()?"-":detail,layers,c.opportunities,
               c.pairs.size(),c.placement,c.values,c.earlier,c.lost,c.missed,c.prior,c.inherited,
               c.low,c.high,c.recovered);
        for (auto& p:c.pairs)
            pairs(x.label,x.ordinal,x.kind,p.layer,p.section,p.depth,p.n,p.live,
                  p.placement?"support":"value",p.protected_ids,p.different_at,
                  p.earlier_changes,p.unresponsive);
        if (phase=="complete" || phase=="large") small.write(streams,x,"3..7");
        if (phase=="complete") large.write(streams,x,"63..128");
    }
};

void contrasts(const Codec& codec,const ccc::files::Ranges& panel,const fs::path& out,U workers) {
    Table views(out/"views.tsv","source\tordinal\tkind\tlayer\tprefix_ids\texpected_sections\tvisible_sections\topen\tpending_entries\twrong_cut\twrong_facts\twrong_resume");
    Table report(out/"contrasts.tsv","source\tordinal\tkind\tphase\treason\tlayers\topportunities\tobserved\tsupport\tvalue\twith_earlier_layers\tchanged_prefixes\tmissed_changes\trepeated\tinherited\tlow_nibble_changes\tprotected_high\tphysical_equality");
    Table pairs(out/"changes.tsv","source\tordinal\tkind\tlayer\tsection\tdepth\tsites\toccupied\tchange\tprotected_ids\tfirst_changed_in_field\tearlier_changes\tmissed_change");
    Table streams(out/"releases.tsv","source\tordinal\tkind\tsections_per_release\tpublications\tmin\tmax\tids\treceived\twrong_scope\twrong_stop\tbytes_compared\tchanged\tlost\textra");
    // Chunks only govern reporting. The input list supplies every row,
    // including observations which fail before reaching a decoder.
    for (U off=0;off<panel.size();off+=workers) {
        vector<Contrasts> rows(std::min<U>(workers,panel.size()-off));
        ccc::files::visit(workers,rows.size(),[&](U k) {
            auto i=k+off;
            rows[k].run(codec,panel.index.items[i],panel[i],ccc::random_word(i));
        });
        for (U k=0;k<rows.size();++k) {
            const auto& m=panel.index.items[off+k];
            rows[k].write({panel.index.blobs[m.set].label,m.source_kind,m.ordinal},report,pairs,streams,views);
        }
        report.file.flush();pairs.file.flush();streams.file.flush();views.file.flush();
    }
}
