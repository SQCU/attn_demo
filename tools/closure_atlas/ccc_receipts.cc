// Reduce retained observations by ordinal. Runs after acquisition and
// measurement, without access to any source pack, model or decoder.
#include "ccc_catalog.h"
#include "ccc_capacity.h"
#include <iomanip>
#include <iostream>
#include <map>
#include <set>

namespace fs=std::filesystem;
namespace {
using namespace ccc;
using Row=std::vector<View>;

template<class F>
void lines(const fs::path& path,F visit) {
    gzFile input=gzopen(path.c_str(),"rb");
    if (!input) throw std::runtime_error("cannot read "+path.string());
    char line[16384];
    while (gzgets(input,line,sizeof(line))) {
        View v=line;
        if (!v.ends_with('\n')) throw std::runtime_error("incomplete receipt "+path.string());
        v.remove_suffix(1);
        if (!v.empty() && v.front()!='#') visit(split(v));
    }
    if (gzclose(input)!=Z_OK) throw std::runtime_error("bad gzip file");
}
U n(const Row& r,U k) {return natural(r.at(k-1));}
double number(const Row& r,U k) {return std::stod(Bytes(r.at(k-1)));}
struct Table {
    std::ofstream out;
    explicit Table(fs::path path,View heading):out(path) {
        out.exceptions(std::ios::badbit|std::ios::failbit);
        out<<std::setprecision(12)<<heading<<'\n';
    }
    template<class A,class... B> void operator()(const A& a,const B&... b) {
        out<<a;
        ((out<<'\t'<<b),...);
        out<<'\n';
    }
};
struct Record {
    U draw,bytes,ids,compounds,wire,controls,sites,present,forced,layers,keys;
    Bytes source,hash;
    std::array<Bytes,3> fingerprints;
    explicit Record(const Row& r)
        :draw(n(r,1)),bytes(n(r,3)),ids(n(r,4)),compounds(n(r,5)),wire(n(r,6)),
         controls(n(r,7)),sites(n(r,8)),present(n(r,9)),forced(n(r,10)),layers(n(r,11)),
         keys(n(r,14)),source(r[11]),hash(r[12]),fingerprints{Bytes(r[15]),Bytes(r[16]),Bytes(r[17])} {}
    bool same(const Record& b) const {
        return source==b.source && hash==b.hash && ids==b.ids && bytes==b.bytes;
    }
    bool addresses(const Record& b) const {
        return keys==ids && b.keys==ids && fingerprints==b.fingerprints;
    }
};
using Records=std::map<U,Record>;
Records records(const fs::path& dir,const Bytes& mode) {
    Records rows;
    lines(dir/(mode+(mode=="resumed"?".tsv.gz":"-records.tsv.gz")),[&](const Row& r){
        if (r[0]!="draw") rows.emplace(n(r,2),Record(r));
    });
    return rows;
}
struct Profile {
    U count=0,ids=0,rows=0,area=0;
    long double energy=0;
};
struct Report {
    fs::path root;
    Table totals,equality,atoms,rules,grammar,throughput,budget,frontier,beams,draws,seeds,continuations,reruns,mapping,signals,projection,conditional;
    std::map<Bytes,capacity::Model> models;
    Report(fs::path origin,const fs::path& dest,const fs::path& config):root(origin),
      totals(dest/"volumes.tsv","set\tdocs\tdistinct_sources\tsource_bytes\tflat_ids\twire_bytes\tccc_ids\tcontrols\tcompounds\tsites\toccupied\tforced\tstages"),
      equality(dest/"equality.tsv","set\tdocs\tflat_source_ids\tccc_source_ids\tincremental_source_ids\tflat_cmp\tccc_cmp\tkey_digests\texact_role_runs\tdifferent_draw_position\tterminal_cuts\tverified_cuts"),
      atoms(dest/"atoms.tsv","set\tdocs\tids\tliteral_source_ids\tkey_digests\tcontrols_and_wire_equal"),
      rules(dest/"decisions.tsv","set\tpath\tleaves\toctets\tatoms\tcompounds\tshorter\tlonger\thigher\tlower\tlongest_leading"),
      grammar(dest/"grammar.tsv","set\tdeclarations\troots\tsections\tempty_sections\tfields\tchanged_fields\theader_domain\txor_sites\theader_controls\theader_values\tbody_controls\tflat_count_matches\tccc_count_matches"),
      throughput(dest/"rates.tsv","set\toperation\tlanes\tdocs\tsource_bytes\tids\tseconds\tcpu_equivalent\tMB_per_s\tMIDs_per_s\tpeak_bytes"),
      budget(dest/"budget.tsv","set\tspelling\tmodel\tpredictions\tforward_s\tupdate_s\tfull_pass_supply_per_s\tfull_pass_cost_s\tone_window_supply_per_s\tone_window_cost_s\tone_window_contexts_per_file_for_forward"),
      frontier(dest/"cuts.tsv","set\tkind\tdepth\tobservations\tid_cuts_sum\tnew_rows_sum\tspatial_scalars\tpixel_squared_error\tMSE"),
      beams(dest/"beams.tsv","set\texamples\tbase_prefix_exact\tids\tbeam_ids\tspatial_scalars_kept\tchanged_inside\tchanged_anywhere\texamples_changed\tsound_equal"),
      draws(dest/"redraws.tsv","set\tdraws\tdistinct_ordinals\tsource_ids\tkey_digests\tids"),
      seeds(dest/"windows.tsv","split\tkind\tdocs\tbytes\tids\treplayed\tkeys"),
      continuations(dest/"continuations.tsv","set\tdocs\tprefill_ids\tcontinuation_ids\tfirst_compound\tfirst_control\tcomplete_ids\tcollected_suffix\troles_exact\tbytes_ids_exact"),
      reruns(dest/"reordered.tsv","set\tdraws\tdistinct_ordinals\tmatched_source_ids\tmatched_keys"),
      mapping(dest/"mapping.tsv","set\tdocs\tunchanged_input\tidentical_ids\tbulk_sha256\tlive_sha256\trole_fingerprints\tbulk_cmp\twrite_s\tread_s"),
      signals(dest/"signals.tsv","set\tdepth\tdocs\tids\tamplitudes\tpcm_squared_error\tpcm_mse\tchannel_pairs\tchange_squared_error\tchange_mse"),
      projection(dest/"motion.tsv","set\tdocs\toccupied_M\tprojected_ids\tindependent_ids\texact_streams"),
      conditional(dest/"conditional.tsv","set\tspelling\tdraws\tdistinct\trestored\tforks\tedges\tcontrol_forks\tvalue_forks\tcompound_edges\tmax_shared_prefix\tscope_observations\tscope_disagreement\tbits_per_draw\tmax_abs_bits_error") {
        lines(config,[&](const Row& r){
            if (r.front()!="name")
                models[Bytes(r[0])]={number(r,2),number(r,3),number(r,4),number(r,5),
                                     n(r,6),n(r,7),number(r,8)};
        });
    }
    // Each leaf's physical hash is joined by ordinal, independently of
    // prefix sorting, scheduling, or the scope observed at any fork.
    void branches(const Bytes& name,const Bytes& method,
                  const std::map<U,Bytes>& hashes,const fs::path& path) {
        if (!fs::exists(path)) return;
        U sources=0;
        lines(path,[&](const Row& r){
            if (r[0]=="leaf") sources+=hashes.at(n(r,2))==r[6];
            if (r[0]=="support")
                conditional(name,method,n(r,2),n(r,3),sources,n(r,4),n(r,5),n(r,6),n(r,7),
                            n(r,8),n(r,9),n(r,10),n(r,11),r[11],r[12]);
        });
    }
    struct Feed {
        std::map<U,Bytes> files;
        std::vector<std::vector<Bytes>> parts;
        Bytes vectors,mixed;
        U ids=0,header_control=0,header_payload=0,controls=0;
        explicit Feed(const fs::path& path) {
            lines(path,[&](const Row& r) {
                if (r[0]=="part") {
                    parts.emplace_back(r.begin(),r.end());
                    header_control+=n(r,8);
                    header_payload+=n(r,9);
                    controls+=n(r,10);
                } else if (r[0]=="file") {
                    files[n(r,r.size()>4 && !r[4].empty()?5:2)]=r[3];
                } else if (r[0]=="lookups") {
                    ids=n(r,2);
                    vectors=r[2];
                    mixed=r[3];
                }
            });
        }
    };
    void streams(const fs::path& dest) {
        Table transport(dest/"streams.tsv","schedule\tinput\tdocuments\tparts\tids\theader_controls\theader_payload\tpart_controls\tmatching_sources\tmatching_parts\tsame_additive_rows\tsame_mixed_keys");
        auto mix=root/"streams/mix";
        std::map<U,Bytes> hashes;
        lines(mix/"manifest.tsv",[&](const Row& r){
            if (r[0]!="ordinal") hashes[n(r,1)]=r[2];
        });
        branches("mixed","mingram",hashes,root/"forks/mixed.tsv");
        for (Bytes m:{"compose","interleave"}) {
            auto region=[&](const Bytes& dir) {
                return mix/(m+"-"+dir+".tsv"+(m=="compose"?".gz":""));
            };
            Feed sender(region("write"));
            auto compare=[&](View source,const Feed& x) {
                U count=0,parts=0;
                for (auto& [i,h]:x.files) count+=hashes.at(i)==h;
                for (U j=0;j<x.parts.size();++j) parts+=sender.parts.at(j)==x.parts[j];
                transport(m,source,x.files.size(),x.parts.size(),x.ids,x.header_control,x.header_payload,
                          x.controls,count,parts,x.ids==sender.ids && sender.vectors==x.vectors,
                          x.ids==sender.ids && sender.mixed==x.mixed);
            };
            compare("file",Feed(region("read")));
            compare("pipe",Feed(root/"fragment/mix"/(m+"-pipe.tsv")));
        }
        auto clip=root/"clip/clip.tsv";
        if (fs::exists(clip)) {
            hashes.clear();
            lines(clip,[&](const Row& r){
                if (r[0]=="9") hashes[0]=r[4];
                if (r[0]=="beam") hashes[1]=r[4];
            });
            branches("clip","mingram",hashes,root/"forks/pair.tsv");
        }
        Table arrivals(dest/"arrivals.tsv","schedule\tcaptures\tpolls\tbytes\treleases\tmin_polls\tmax_polls\tM\tcontrols\tids_with_close\trgb_matches\tpcm_matches");
        struct Arrangement {
            U captures=0,polls=0,bytes=0,releases=0,min=UINT64_MAX,max=0,m=0,controls=0,ids=0,rgb=0,pcm=0;
        };
        std::map<Bytes,Arrangement> by;
        lines(root/"arrivals/releases.tsv",[&](const Row& r){
            if (r[0]=="scene") return;
            auto& a=by[Bytes(r[1])];
            ++a.releases;
            a.polls+=n(r,5);a.bytes+=n(r,6);a.m+=n(r,12);a.controls+=n(r,8);
            a.min=std::min(a.min,n(r,5));a.max=std::max(a.max,n(r,5));
        });
        lines(root/"arrivals/channels.tsv",[&](const Row& r){
            if (r[0]=="scene") return;
            auto& a=by.at(Bytes(r[1]));
            ++a.captures;
            a.ids+=n(r,11);
            a.rgb+=n(r,4)==n(r,5) && r[6]==r[7];
            a.pcm+=n(r,4)==n(r,6) && r[8]==r[9];
        });
        for (auto& [k,a]:by)
            arrivals(k,a.captures,a.polls,a.bytes,a.releases,a.min,a.max,a.m,a.controls,a.ids,a.rgb,a.pcm);
    }
    void rates(const fs::path& dir,const Bytes& name) {
        for (Bytes mode:{"flat-write","flat-read","write","read","live",
                         "flat-pack","flat-unpack","pack","unpack"}) {
            auto mapped=root/"mapped"/name;
            auto path=(!mode.starts_with("flat-") && fs::is_directory(mapped)?mapped:dir)/(mode+"-rates.tsv");
            if (!fs::exists(path)) continue;
            lines(path,[&](const Row& r) {
                if (r[0]=="operation" || n(r,5)<1000 || n(r,6)<(1<<20)) return;
                U docs=n(r,5),bytes=n(r,6),ids=n(r,7);
                double seconds=1.e-9*n(r,8);
                throughput(name,mode,n(r,3),docs,bytes,ids,seconds,number(r,12),1.e-6*bytes/seconds,
                           1.e-6*ids/seconds,n(r,11));
                if (mode!="write" && mode!="flat-write") return;
                capacity::Supply full{bytes,ids-docs,seconds};
                for (const auto& [key,m]:models) {
                    capacity::Supply fresh{bytes,docs*m.length,seconds};
                    const auto a=capacity::evaluate(m,full,2),b=capacity::evaluate(m,fresh,2);
                    budget(name,mode=="write"?"ccc":"flat",key,m.batch(),a.seconds_per_update,
                           capacity::evaluate(m,full,6).seconds_per_update,full.targets_s(),
                           m.batch()/full.targets_s(),fresh.targets_s(),m.batch()/fresh.targets_s(),
                           b.source_engines);
                }
            });
        }
    }
    void fold(const fs::path& dir) {
        auto name=dir.filename().string();
        rates(dir,name);
        if (name=="motion") return; // Projection has its own equality relation.
        auto raw=records(dir,"flat-pack"),raw_out=records(dir,"flat-unpack");
        auto pub=records(dir,"pack"),out=records(dir,"unpack"),live=records(dir,"live");
        U bytes=0,flat=0,wire=0,ids=0,controls=0,compounds=0,sites=0,occupied=0,forced=0,layers=0;
        U fc=0,cc=0,lc=0,keys=0,other=0,flat_cmp=0,ccc_cmp=0;
        std::set<Bytes> distinct;
        for (const auto& [i,p]:pub) {
            auto& f=raw.at(i);
            distinct.insert(p.source);
            bytes+=p.bytes;flat+=f.ids;wire+=p.wire;ids+=p.ids;controls+=p.controls;
            compounds+=p.compounds;sites+=p.sites;occupied+=p.present;forced+=p.forced;layers+=p.layers;
            fc+=p.source==f.source && f.same(raw_out.at(i));
            cc+=p.same(out.at(i));
            lc+=p.same(live.at(i));
            keys+=p.addresses(live.at(i));
            other+=p.draw!=live.at(i).draw;
        }
        totals(name,pub.size(),distinct.size(),bytes,flat,wire,ids,controls,compounds,sites,occupied,forced,layers);
        std::map<U,Bytes> source;
        for (auto& [i,x]:pub) source[i]=x.source;
        branches(name,"mingram",source,root/"forks"/(name+".tsv.gz"));
        branches(name,"atoms",source,root/"forks"/(name+"-atoms.tsv.gz"));
        auto mapped=root/"mapped"/name;
        if (fs::is_directory(mapped)) {
            auto a=records(mapped,"pack"),b=records(mapped,"unpack"),c=records(mapped,"live");
            U physical=0,matched=0,bulk=0,step=0,contexts=0,compared=0;
            for (const auto& [i,p]:pub) {
                physical+=p.source==a.at(i).source;
                matched+=p.same(a.at(i));
                bulk+=p.same(b.at(i));
                step+=p.same(c.at(i));
                contexts+=p.addresses(c.at(i));
            }
            lines(mapped/"equality.tsv",[&](const Row& r){
                if (r[0]!="ordinal") compared+=n(r,4);
            });
            auto seconds=[&](const Bytes& mode) {
                double elapsed=0;
                lines(mapped/(mode+"-rates.tsv"),[&](const Row& r){
                    if (r[0]==mode) elapsed=1.e-9*n(r,8);
                });
                return elapsed;
            };
            mapping(name,pub.size(),physical,matched,bulk,step,contexts,compared,seconds("write"),seconds("read"));
        }
        auto adir=root/"atoms"/name;
        if (fs::exists(adir)) {
            auto literal=records(adir,"pack"),again=records(adir,"live");
            U length=0,same=0,k=0,c=0;
            for (const auto& [i,p]:literal) {
                length+=p.ids;
                same+=p.same(again.at(i)) && p.source==pub.at(i).source;
                k+=p.addresses(again.at(i));
                c+=p.ids==p.wire && p.wire==pub.at(i).wire && p.controls==pub.at(i).controls;
            }
            atoms(name,literal.size(),length,same,k,c);
        }
        const auto obs=root/"measure"/name;
        if (fs::exists(obs/"signals.tsv.gz")) {
            std::map<U,std::pair<Profile,Profile>> traces;
            lines(obs/"signals.tsv.gz",[&](const Row& r) {
                if (r[0]=="ordinal") return;
                auto& [pcm,delta]=traces[n(r,2)];
                ++pcm.count;
                pcm.ids+=n(r,3);
                pcm.area+=n(r,4);
                pcm.energy+=number(r,5);
                delta.area+=n(r,6);
                delta.energy+=number(r,7);
            });
            for (auto& [d,z]:traces) {
                auto& [pcm,delta]=z;
                signals(name,d,pcm.count,pcm.ids,pcm.area,pcm.energy,pcm.area?pcm.energy/pcm.area:0,
                        delta.area,delta.energy,delta.area?delta.energy/delta.area:0);
            }
        }
        auto resumed=records(obs,"resumed");
        U prefill=0,suffix=0,compound=0,control=0,whole=0,exact_roles=0,remaining=0,correct=0;
        lines(obs/"continuations.tsv.gz",[&](const Row& r) {
            if (r[0]=="draw") return;
            U i=n(r,2);
            const auto& p=pub.at(i);
            auto& x=resumed.at(i);
            prefill+=n(r,3);
            suffix+=n(r,4);
            compound+=n(r,6)>=256;
            control+=n(r,5)<4;
            whole+=p.ids==n(r,3)+n(r,4) && n(r,3)>0 && n(r,4)>0;
            remaining+=x.keys==n(r,4);
            exact_roles+=n(r,7);
            correct+=p.same(x);
        });
        continuations(name,resumed.size(),prefill,suffix,compound,control,whole,remaining,exact_roles,correct);
        U seen_raw=0,raw_match=0,raw_keys=0;
        std::set<U> original_ordinals;
        lines(obs/"reordered.tsv.gz",[&](const Row& r) {
            if (r[0]=="draw") return;
            ++seen_raw;
            U i=n(r,2);
            original_ordinals.insert(i);
            Record again(r);
            raw_match+=pub.at(i).same(again);
            raw_keys+=pub.at(i).addresses(again);
        });
        reruns(name,seen_raw,original_ordinals.size(),raw_match,raw_keys);
        lines(obs/"equality.tsv.gz",[&](const Row& r){
            if (r[0]!="ordinal") {
                flat_cmp+=n(r,3);ccc_cmp+=n(r,4);
            }
        });
        U roles=0,beam=0,base=0,original=0,after=0,kept=0,inside=0,changed=0,moved=0,sound=0,
          terminals=0,cuts=0,mdocs=0,mrows=0,mids=0,indep=0,exact=0;
        std::map<std::pair<Bytes,U>,Profile> profile;
        lines(obs/"views.tsv.gz",[&](const Row& r) {
            if (r.front()=="close") {
                auto& p=pub.at(n(r,2));
                terminals+=p.ids==n(r,4) && p.layers==n(r,6) && p.wire==n(r,5);
                cuts+=n(r,7);roles+=n(r,8);
            } else if (r.front()=="prefix") {
                auto& z=profile[{Bytes(r[2]),n(r,4)}];
                ++z.count;z.ids+=n(r,5);z.rows+=n(r,7);z.area+=n(r,11);z.energy+=n(r,12);
            } else if (r.front()=="beam") {
                ++beam;base+=n(r,10)>=n(r,9);original+=n(r,11);after+=n(r,12);kept+=n(r,14);
                inside+=n(r,15);changed+=n(r,16);moved+=n(r,16)>0;sound+=n(r,18);
            } else if (r.front()=="motion") {
                ++mdocs;mrows+=n(r,3);mids+=n(r,4);indep+=n(r,5);exact+=n(r,6);
            }
        });
        equality(name,pub.size(),fc,cc,lc,flat_cmp,ccc_cmp,keys,roles,other,terminals,cuts);
        for (const auto& [id,z]:profile)
            frontier(name,id.first,id.second,z.count,z.ids,z.rows,z.area,z.energy,z.area?z.energy/z.area:0);
        if (beam) beams(name,beam,base,original,after,kept,inside,changed,moved,sound);
        if (mdocs) projection(name,mdocs,mrows,mids,indep,exact);
        if (fs::exists(dir/"iid-records.tsv.gz")) {
            U seen=0,matched=0,agree=0,length=0;
            std::set<U> which;
            lines(dir/"iid-records.tsv.gz",[&](const Row& r){
                if (r[0]=="draw") return;
                U i=n(r,2);
                Record v(r);
                ++seen;which.insert(i);length+=v.ids;
                matched+=pub.at(i).same(v);
                agree+=pub.at(i).addresses(v);
            });
            draws(name,seen,which.size(),matched,agree,length);
        }
        if (name=="windows") {
            std::map<std::pair<Bytes,Bytes>,std::array<U,5>> group;
            U ordinal=0;
            lines(root/"sources"/name/"acquisitions.tsv",[&](const Row& r){
                if (r[0]=="file") return;
                auto& col=group[{Bytes(r.back()),Bytes(r[3])}];
                auto& p=pub.at(ordinal);
                auto& v=live.at(ordinal++);
                ++col[0];col[1]+=p.bytes;col[2]+=p.ids;col[3]+=p.same(v);col[4]+=p.addresses(v);
            });
            for (const auto& [key,col]:group)
                seeds(key.first,key.second,col[0],col[1],col[2],col[3],col[4]);
        }
        std::map<Bytes,std::array<U,9>> paths;
        U roots=0,sections=0,empty=0,fields=0,edits=0,domain=0,xor_count=0,meta=0,xor_bytes=0,
          support=0,plain=0,staged=0;
        std::map<U,U> value_ids;
        lines(obs/"rules.tsv.gz",[&](const Row& r){
            U i=n(r,2);
            if (r[0]=="path") {
                auto& v=paths[Bytes(r[2])];
                for (U k=0;k<v.size();++k) v[k]+=n(r,k+4);
                if (r[2]=="flat") plain+=raw.at(i).ids==n(r,6)+n(r,7);
                else value_ids[i]=n(r,6)+n(r,7);
            } else if (r[0]=="grammar") {
                roots+=n(r,3);sections+=n(r,4);empty+=n(r,16);
                fields+=n(r,6);edits+=n(r,7);domain+=n(r,8);xor_count+=n(r,9);
                meta+=n(r,11)-n(r,12);xor_bytes+=n(r,12);support+=n(r,13);
                staged+=pub.at(i).ids==value_ids.at(i)+n(r,11)+n(r,13);
            }
        });
        for (auto& [mode,a]:paths) rules(name,mode,a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8]);
        grammar(name,pub.size(),roots,sections,empty,fields,edits,domain,xor_count,meta,xor_bytes,support,plain,staged);
    }
};
} // namespace

int main(int argc,char** argv) try {
    if (argc!=4) throw std::invalid_argument("ccc_receipts ROOT OUTPUT CAPACITY_TSV");
    fs::create_directories(argv[2]);
    Report report(argv[1],argv[2],argv[3]);
    report.streams(argv[2]);
    for (auto sub:{"volume","history","redeclared"}) {
        std::set<fs::path> dirs;
        for (auto& q:fs::directory_iterator(fs::path(argv[1])/sub))
            if (q.is_directory()) dirs.insert(q.path());
        for (auto& path:dirs) report.fold(path);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
