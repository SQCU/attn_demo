#pragma once

// A second finite population, independent of the atlas and of corpus
// sampling. Enumerate *all* two-piece inputs under the published book.
// Every such flat input has a spelling of length at most two. Hence all
// competing minima are obtained by splitting at each byte, with no DP.
struct WordPairs {
    const Lexicon& l;
    const Pieces& model;
    std::map<Bytes,Id,std::less<>> index;
    array<array<string,25>,2> placements;
    struct Counts {
        size_t n=0,miss=0,control=0,wrong=0,read=0,cut=0,silent=0,merged=0;
        size_t tied=0,score=0,width=0,changed=0,different=0;
        std::set<Id> selected;
        std::map<string,string> examples;
        void combine(const Counts& c) {
            n+=c.n; miss+=c.miss; control+=c.control; wrong+=c.wrong;
            read+=c.read; cut+=c.cut; silent+=c.silent; merged+=c.merged;
            tied+=c.tied; score+=c.score; width+=c.width; changed+=c.changed;
            different+=c.different;
            selected.insert(c.selected.begin(),c.selected.end());
            examples.insert(c.examples.begin(),c.examples.end());
        }
    };
    WordPairs(const Lexicon& dict,const Pieces& pieces,const fs::path& file)
        :l(dict),model(pieces) {
        for (Id i=0;i<l.word.size();++i) {
            auto& w=l.word[i];
            if (w.size()>12 || (i && w.find('\0')!=string::npos))
                throw invalid_argument("octet populations require the published nonzero compounds");
            index.emplace(w,i);
        }
        std::ifstream in(file);
        string line;
        std::getline(in,line);
        unsigned first,n;
        while (in>>first>>n>>line) {
            std::istringstream parts(line);
            string digit;
            while (std::getline(parts,digit,','))
                placements.at(first).at(n).push_back(char(std::stoul(digit)));
        }
    }

    struct Minimum {
        Words ids;
        bool tied=false,score=false,width=false;
    };
    Minimum minimum(Bytes raw) const {
        if (auto whole=index.find(raw);whole!=index.end()) return {{whole->second}};
        Minimum best;
        double high=0;
        for (size_t i=1;i<raw.size();++i) {
            auto a=index.find(raw.substr(0,i));
            if (a==index.end()) continue;
            auto b=index.find(raw.substr(i));
            if (b==index.end()) continue;
            double value=l.logp[a->second]+l.logp[b->second];
            if (!best.ids.empty()) {
                best.tied=true;
                best.score|=value!=high;
                if (value<high) continue;
                best.width=value==high;
            }
            high=value;
            best.ids={a->second,b->second};
        }
        return best;
    }
    static void observed(Counts& k,Id i,Id j,const Minimum& best,const Words& got) {
        k.wrong+=got!=best.ids;
        k.selected.insert(got.begin(),got.end());
        auto example=[&](const char* why) {
            if (!k.examples.count(why))
                k.examples.emplace(why,show(Words{i,j})+"\t"+show(best.ids)+"\t"+show(got));
        };
        if (best.ids.size()==1 && i && j) {++k.merged;example("compound");}
        if (best.tied) ++k.tied;
        if (best.score) {++k.score;example("score");}
        if (best.width) {++k.width;example("width");}
        if (best.ids.size()==2 && (best.ids[0]!=i || best.ids[1]!=j)) {
            ++k.changed;example("new-boundary");
        }
        if (got!=best.ids) example("wrong-ids");
    }

    // Only the sparse source relation is constructed here. The production
    // Session and Spelling own all emitted cuts and IDs, including controls.
    void observe(Counts& k,Id i,Id j,const Minimum& rawBest,bool split,
                 std::optional<Words>& prior) const {
        Session tx(true,true);
        Words expected,tags,values;
        size_t firstCut=0;
        auto part=[&](Bytes s,const Words& ids) {
            tx.shape.emplace_back(47,127,128,2,tx.shape.size());
            auto row=std::make_shared<enclosure::Relation>();
            for (size_t t=0;t<s.size();++t)
                if (s[t]) row->entries.push_back({t*2,int8_t(s[t])});
            auto& mask=placements.at(s.front()==0).at(row->entries.size());
            if (mask.empty()) throw invalid_argument("missing reference support");
            for (uint8_t b:mask) {expected.push_back(b);tags.push_back(b);}
            expected.insert(expected.end(),ids.begin(),ids.end());
            tx.rows.push_back(std::move(row));
        };
        Minimum want;
        if (i && j) want=split?Minimum{{i,j}}:rawBest;
        else {
            if (i || j) want.ids={i?i:j};
            k.silent+=(!i)+(!j);
        }
        if (split) {
            part(l.word[i],i?Words{i}:Words{});
            firstCut=expected.size();
            part(l.word[j],j?Words{j}:Words{});
        } else part(l.word[i]+l.word[j],want.ids);
        tx.run(tx.body());
        Spelling layout;
        layout.prepare<Id>(model,tx,{},false,1,0,tx.wire);
        Words sent(layout.total/sizeof(Id)),control;
        for (auto& job:layout.jobs) {
            job.write<Id>(reinterpret_cast<char*>(sent.data()));
            auto begin=sent.begin()+job.offset/sizeof(Id);
            auto& dst=job.controls?control:values;
            dst.insert(dst.end(),begin,begin+job.size());
        }
        observed(k,i,j,want,values);
        k.control+=control!=tags;
        k.different+=sent!=expected;
        if (split) {
            Words prefix;
            size_t used=0;
            const auto limit=tx.stages.at(0)[4];
            for (Id a:sent) {
                if (used>=limit) break;
                prefix.push_back(a);
                used+=l.word.at(a).size();
            }
            if (!prior) prior=prefix;
            k.cut+=used!=limit || prefix!=*prior || prefix.size()!=firstCut ||
                   !std::equal(prefix.begin(),prefix.end(),expected.begin());
        }
        Session rx(false,true);
        rx.shape=tx.shape;
        rx.run(rx.body());
        auto raw=expand(model,sent);
        bool ok=rx.read(bytes(raw+"\xf1\x73"))==raw.size() && rx.ready() &&
                rx.rows.size()==tx.rows.size();
        for (size_t t=0;ok && t<tx.rows.size();++t)
            ok=rx.rows[t]->entries==tx.rows[t]->entries;
        k.read+=!ok;
    }

    void report(const fs::path& dir) const {
        Table counts(dir/"word-pairs.tsv","path\tpopulation\tobserved\tselected_ids\tselected_compounds\tomitted_nuls\tone_id_for_nonzero_pair\tmultiple_shortest\tscore_matters\tleading_width_matters\tnew_two_piece_boundary\tid_errors\tcontrol_errors\twhole_spelling_errors\tcut_errors\tinverse_errors");
        Table examples(dir/"word-examples.tsv","path\tdecision\tinput_ids\treference_value_ids\tobserved_value_ids");
        vector<array<Counts,3>> byFirst(l.word.size());
        distribute(byFirst.size(),0,[&](size_t i) {
            std::optional<Words> prefix;
            for (Id j=0;j<l.word.size();++j) {
                auto text=l.word[i]+l.word[j];
                auto best=minimum(text);
                for (unsigned route=0;route<3;++route) {
                    auto& k=byFirst[i][route];
                    ++k.n;
                    try {
                        if (!route) {
                            auto got=model.encode(text);
                            observed(k,i,j,best,got);
                            k.read+=expand(model,got)!=text;
                        } else observe(k,i,j,best,route==2,prefix);
                    } catch (const std::exception& e) {
                        ++k.miss;
                        k.examples.emplace("exception",show(Words{Id(i),j})+"\t-\t"+e.what());
                    }
                }
            }
        });
        for (unsigned route=0;route<3;++route) {
            Counts k;
            for (auto& rows:byFirst) k.combine(rows[route]);
            const string name=route==0?"flat":route==1?"one-section":"two-stages";
            auto compounds=std::count_if(k.selected.begin(),k.selected.end(),[](Id v){return v>=256;});
            counts(name,k.n,k.n-k.miss,k.selected.size(),compounds,route?std::to_string(k.silent):"-",
                   k.merged,k.tied,k.score,k.width,k.changed,k.wrong,
                   route?std::to_string(k.control):"-",route?std::to_string(k.different):"-",
                   route==2?std::to_string(k.cut):"-",k.read);
            for (auto& [reason,row]:k.examples) examples(name,reason,row);
        }
    }
};
