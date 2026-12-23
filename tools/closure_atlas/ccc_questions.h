#pragma once

// Compare the order and dimensionality against the declared products.
// The population includes empty sections and roots with no payload.
struct Order {
    U roots=0,edges=0,sections=0,multiaxis=0,empty=0,capacity=0,occupied=0,errors=0;
    explicit Order(const enclosure::Parsed& doc) {
        const auto& table=doc.chart;
        roots=table.roots.size();
        vector<U> last(roots);
        vector<std::tuple<U,U,U,U>> expected;
        for (U j=0;j<roots;++j) {
            const auto& p=table.roots[j];
            U start=0,levels=0,previous=0;
            for (auto parent:p.parents) {
                ++edges;
                start=std::max(start,last.at(parent)+1);
            }
            for (const auto& a:p.axes) levels=std::max<U>(levels,a.ends.size());
            multiaxis+=p.temporal>0 && p.axes.size()>p.temporal;
            for (U d=0;d<levels;++d) {
                U size=p.components.size()*p.channels;
                for (const auto& a:p.axes) {
                    const U top=a.stop?a.stop:a.ends.back();
                    const U n=std::min(top,a.ends[std::min<U>(d,a.ends.size()-1)]);
                    size*=n>a.first?n-a.first:0;
                }
                if (size>previous) {
                    expected.emplace_back(start+d,j,d,size-previous);
                    last[j]=start+d;
                }
                previous=size;
            }
        }
        std::sort(expected.begin(),expected.end());
        sections=expected.size();
        errors+=sections!=table.sections.size();
        for (U j=0;j<sections;++j) {
            auto [d,r,local,width]=expected[j];
            const auto& s=table.sections.at(j);
            errors+=s.depth!=d || s.root!=r || s.local!=local ||
                    std::get<0>(table.shape.at(j))!=width || std::get<4>(table.shape.at(j))!=d;
            auto n=doc.body.at(j)->entries.size();
            empty+=n==0;
            occupied+=n;
            capacity+=width;
        }
    }
};

// Read-only witnesses from metadata-file-tokenizer.md. The receiver sees
// only the decoded envelope. The source products appear in comparisons,
// never in the construction of the shape. This is an offline observation.
struct ChartRead {
    Bytes remaining;
    U changed=0,inherited=0,axis_changed=0,axis_inherited=0;
    Bytes take(U n) {
        auto s=remaining.substr(0,n);
        if (s.size()!=n) throw invalid_argument("short description");
        remaining.remove_prefix(n);
        return s;
    }
    uint8_t mask() {return uint8_t(take(1).front());}
    U integer() {
        U n=0;
        for (unsigned k=0;k<64;k+=7) {
            U b=mask();
            if (k==63 && b>1) break;
            n|=(b&127)<<k;
            if (b<128) {
                if (k && !b) break;
                return n;
            }
        }
        throw invalid_argument("nonminimal declaration integer");
    }
    string blob() {return string(take(integer()));}
    enclosure::Index series() {
        enclosure::Index out;
        for (U n=integer();n;--n) out.push_back(integer());
        return out;
    }
    void axes(enclosure::Axes& a) {
        U j=0;
        for (;;) {
            if (j==a.size()) a.emplace_back();
            auto& v=a[j++];
            unsigned x=mask();
            axis_changed+=std::popcount(x&63u);
            axis_inherited+=6-std::popcount(x&63u);
            if (x&1) v.name=blob();
            if (x&2) v.law=blob();
            if (x&4) v.first=integer();
            if (x&8) v.stop=integer();
            if (x&16) v.ends=x&128?series():enclosure::Index{integer()};
            if (x&32) v.links=series();
            if (x&64) break;
        }
        a.resize(j);
    }
    vector<enclosure::Product> products() {
        const auto masks=take(integer());
        vector<enclosure::Product> roots;
        enclosure::Product q;
        for (unsigned char x:masks) {
            changed+=std::popcount(x);
            inherited+=8-std::popcount(x);
            if (x&1) q.family=blob();
            q.instance=(x&2)?integer():roots.size();
            if (x&4) {
                q.parents=series();
                for (auto& n:q.parents) n=roots.size()-n;
            }
            if (x&8) {
                q.encoding=blob();
                q.positive=integer();
                q.negative=integer();
            }
            if (x&16) q.channels=integer();
            if (x&32) {
                q.components.clear();
                for (U n=integer();n;--n) q.components.push_back(blob());
            }
            if (x&64) q.temporal=integer();
            if (x&128) axes(q.axes);
            roots.push_back(q);
        }
        if (!remaining.empty()) throw invalid_argument("description suffix");
        return roots;
    }
};

// Compare the implied sequence of questions to the *actual expansion*.
// No re-encoding, source mask, dense domain or second tape is constructed.
struct Questions {
    struct Counts {
        U scopes=0,domain=0,placed=0,runs=0;
        U silent_count=0,silent_gap=0,silent_length=0,silent_rank=0;
        U integers=0,implied_tail=0,octets=0,different=0,first=gap;
    };
    enum Role {frame,fields,edits,xors,sections,sites,octets,ranks,total};
    Counts count[total];
    Bytes tape;
    // Optional synchronous observer at the next required byte. Each
    // value introduces a fresh site and resets the digit index.
    struct Consumer {
        virtual void before(U,Role,U,U,U)=0;
    };
    Consumer* consumer=nullptr;
    U owner=gap,site=gap,digit=0,header_limit=0;
    vector<enclosure::Stage> stages;
    U pos=0,boundary_errors=0,chart_errors=0;
    U declared=0,derived=0,axis_declared=0,axis_derived=0;
    U roots=0,num_stages=0;
    vector<enclosure::Boundary> limits;

    void literal(Role r,uint8_t want) {
        auto& c=count[r];
        if (consumer) consumer->before(pos,r,owner,site,digit++);
        ++c.octets;
        if (pos>=tape.size() || uint8_t(tape[pos])!=want) {
            if (!c.different++) c.first=pos;
        }
        ++pos;
    }
    // At a continuation prefix with residue a mod m, all possible answers
    // are a+m*q with 1 <= q <= floor((hi-a)/m). Every initial lo used
    // here is <=4, so a positive q already satisfies it. Work from the
    // original interval, independently of the cursor's quotient updates.
    void bounded(Role r,U lo,U hi,U n) {
        if (n<lo || n>hi || lo>4) throw invalid_argument("unavailable integer");
        auto& c=count[r];
        ++c.integers;
        if (lo==hi) return;
        for (unsigned k=0;;k+=7) {
            U t=n>>k;
            if (t<128) {literal(r,uint8_t(t));return;}
            literal(r,uint8_t(128|(t&127)));
            U m=U(1)<<(k+7),a=n&(m-1);
            if ((hi-a)/m==1) {++c.implied_tail;return;}
        }
    }
    // scan yields just the increasing occupied addresses. A run is seen
    // once, at its end, with the obligatory unoccupied separator charged.
    template<class Scan>
    void support(Role r,U lo,U n,U k,Scan scan) {
        auto& c=count[r];
        ++c.scopes;
        c.domain+=n;
        c.placed+=k;
        c.silent_count+=lo==n;
        bounded(r,lo,n,k);
        U base=0,start=0,len=0,left=k;
        auto finish=[&] {
            ++c.runs;
            if (start<base || n-base<left || len>left)
                throw invalid_argument("invalid run");
            U slack=n-base-left,hole=start-base;
            c.silent_gap+=!slack;
            bounded(r,0,slack,hole);
            if (hole==slack || left==1) {
                ++c.silent_length;
                if (len!=left) throw invalid_argument("inconsistent forced run");
            } else bounded(r,0,left-1,len-1);
            left-=len;
            if (left) base=start+len+1;
        };
        scan([&](U i) {
            if (i>=n) throw invalid_argument("address outside declared support");
            if (len && i==start+len) {++len;return;}
            if (len) finish();
            start=i;len=1;
        });
        if (len) finish();
        if (left) throw invalid_argument("incomplete support");
    }
    template<class F> static void exceptions(const enclosure::Meta& field,F f) {
        if (auto s=std::get_if<string>(&field)) {
            for (U j=0;j<s->size();++j) if ((*s)[j]) f(j,uint8_t((*s)[j]));
        } else for (auto e:std::get<enclosure::Indexed>(field).second->entries)
            f(e.site,uint8_t(e.value));
    }
    void envelope(const enclosure::Fields& header) {
        // Standalone staged publication. Each initial field inherits
        // an ordinary empty string, so a nonzero tag alone selects it.
        literal(frame,'C');literal(frame,'L');literal(frame,3);literal(frame,2);
        bounded(frame,4,UINT64_MAX,header.size());
        enclosure::Index live;
        for (U j=0;j<header.size();++j)
            if (enclosure::extent(header[j])) live.push_back(j);
        support(fields,0,header.size(),live.size(),[&](auto f){for (U j:live) f(j);});
        for (U j:live) {
            auto& m=header[j];
            U tag=enclosure::extent(m),n=tag&~enclosure::indexed;
            bounded(fields,1,j<4?enclosure::indexed-1:UINT64_MAX,tag);
            U selected=0;
            exceptions(m,[&](U,uint8_t){++selected;});
            support(edits,0,n,selected,[&](auto f){exceptions(m,[&](U a,uint8_t){f(a);});});
        }
        header_limit=pos;
        for (U j:live) exceptions(header[j],[&](U,uint8_t x){literal(xors,x);});
    }
    void values(const enclosure::List& row,U p,U m,unsigned mode) {
        if (mode==2) {
            for (auto e:row) {
                site=e.site; digit=0;
                if (!e.value || e.value>127 || e.value< -128) throw invalid_argument("bad octet");
                ++count[octets].placed;
                literal(octets,uint8_t(e.value));
            }
            return;
        }
        // Count alternatives preceding v directly in the signed order.
        U size=p+m+(mode==1);
        for (auto e:row) {
            site=e.site; digit=0;
            auto v=e.value;
            U x=v<0?U(0)-U(v):U(v),rank=0;
            if ((!v && mode!=1) || x>(v<0?m:p)) throw invalid_argument("bad scalar");
            if (x) rank=(mode==1)+std::min(x-1,p)+std::min(x-1,m)+(v<0 && x<=p);
            ++count[ranks].placed;
            count[ranks].silent_rank+=size==1;
            bounded(ranks,0,size-1,rank);
        }
    }
    void body(const Shape& shape,const enclosure::Sections& rows) {
        U first=0;
        do {
            U end=first;
            while (end<shape.size() && std::get<4>(shape[end])==std::get<4>(shape[first])) ++end;
            const U start=pos,n=end-first;
            if (n!=1) {
                U used=0;
                for (U i=first;i<end;++i) used+=!rows.at(i)->entries.empty();
                support(sections,0,n,used,[&](auto f) {
                    for (U i=first;i<end;++i) if (!rows[i]->entries.empty()) f(i-first);
                });
            }
            for (U i=first;i<end;++i) {
                auto& row=rows.at(i)->entries;
                if (n>1 && row.empty()) continue;
                support(sites,n!=1,std::get<0>(shape[i]),row.size(),[&](auto f) {
                    for (auto e:row) f(e.site);
                });
            }
            const U cut=pos;
            limits.emplace_back(shape.size(),pos);
            for (U i=first;i<end;++i) {
                const auto& [capacity,p,m,kind,depth]=shape[i];
                owner=i;
                values(rows.at(i)->entries,p,m,kind);
                limits.emplace_back(i,pos);
            }
            stages.push_back({first,end,start,cut,pos});
            ++num_stages;
            first=end;
        } while (first<shape.size());
        boundary_errors+=pos!=tape.size();
    }
    void compare(const Session& tx,const Shape& shape,const Spelling& spelling) {
        boundary_errors+=tx.meta_end!=header_limit;
        boundary_errors+=stages!=tx.stages;
        boundary_errors+=limits!=tx.published;
        // Each scored nonempty value interval is a single dictionary
        // problem. Only controls can be divided into jobs in this book.
        U off=0,j=0;
        for (const auto& job:spelling.jobs) {
            while (j<limits.size() && limits[j].second<=off) ++j;
            U end=off+job.input.size();
            if (j>=limits.size()) {++boundary_errors;break;}
            auto [section,stop]=limits[j];
            boundary_errors+=section==shape.size()?(!job.controls || end>stop):
                (job.controls || job.owner!=section || end!=stop);
            off=end;
        }
        boundary_errors+=off!=pos;
    }
    Shape recover(const enclosure::Declaration& expected,const Session& tx,
                  const enclosure::Fields& decoded,const Spelling& spelling,Bytes expanded) {
        auto& chart=std::get<string>(decoded.at(1));
        ChartRead read{chart};
        enclosure::Declaration result(read.products());
        declared=read.changed; derived=read.inherited;
        axis_declared=read.axis_changed; axis_derived=read.axis_inherited;
        roots=result.roots.size();
        chart_errors+=result.field!=chart;
        chart_errors+=result.shape!=tx.shape;
        chart_errors+=roots!=expected.roots.size();
        auto descriptors=[](const enclosure::Product& p) {
            return std::tie(p.family,p.axes,p.channels,p.components,p.positive,p.negative,
                            p.temporal,p.instance,p.parents,p.encoding);
        };
        for (U j=0;j<roots;++j)
            chart_errors+=descriptors(result.roots[j])!=descriptors(expected.roots.at(j));
        tape=expanded;
        envelope(tx.fields);
        body(result.shape,tx.rows);
        compare(tx,result.shape,spelling);
        tape={};
        return std::move(result.shape);
    }
    void record(Table& wire,Table& declaration,const Input& row) const {
        const char* name[total]={"frame","field","edit","xor","section","site","octet","rank"};
        for (U i=0;i<total;++i) {
            auto& m=count[i];
            wire(row.label,row.ordinal,row.kind,name[i],m.scopes,m.domain,m.placed,m.runs,
                 m.silent_count,m.silent_gap,m.silent_length,m.silent_rank,m.integers,
                 m.implied_tail,m.octets,m.different,m.first==gap?"-":std::to_string(m.first));
        }
        declaration(row.label,row.ordinal,row.kind,roots,declared,derived,axis_declared,
                    axis_derived,num_stages,pos,chart_errors,boundary_errors);
    }
};
