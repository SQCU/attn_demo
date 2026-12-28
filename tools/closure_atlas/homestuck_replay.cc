// Read the private, seekable U16 tapes. Extraction does not open the archive.
// A full comparison reopens the source separately and compares literal bytes.
#define HS_ARCHIVE_TAPE
#include "homestuck_markup.h"
#include "hs_archive.h"
#include <bit>
#include <bitset>
#include <sstream>

namespace {
using namespace hs;
using Fields=std::vector<std::string>;

// Address reuse only. A slot holds the last successor in the early prefix.
// No updates on the later pages. No speaker or parsed markup enters the key.
// The suffix indicator and the TEXT/structure distinction affect scoring only.
struct Locality {
  static constexpr U32 buckets=131072;
  struct Slot { U64 key=0; U16 successor=0; bool occupied=false; };
  struct Stat { U64 total=0,filled=0,hit=0,right=0; };
  std::vector<std::array<Slot,kEngramTotalHeads>> slots;
  std::array<std::array<Stat,kEngramTotalHeads>,2> results{};
  std::bitset<65536> value_scopes;
  IDs scopes;
  EngramBatchKeys keys;
  Forest observe(std::span<const U16> ids,const Vocab& v,bool later,U64 values) {
    if (slots.empty()) slots.resize(buckets);
    IDTransducer reader(&v,false);
    scopes.resize(ids.size());
    reader.push_scoped(ids,scopes);
    engram_extract_into(keys,ids,scopes,buckets);
    // The final TEXT section has the same spelling as the direct text tape.
    const auto first=ids.size()-values;
    for (size_t t=0;t<ids.size();++t) {
      if (later && t>=first) value_scopes.set(scopes[t]);
      if (t+1==ids.size()) continue;
      for (U32 h=0;h<kEngramTotalHeads;++h) {
        const U64 key=h<12 ? keys.serial_keys[12*t+h] :
            h<20 ? keys.enclosure_keys[8*t+h-12] : keys.mixed_keys[4*t+h-20];
        Slot& slot=slots[keys.buckets_24head[24*t+h]][h];
        if (!later) { slot={key,ids[t+1],true}; continue; }
        auto& stat=results[t+1>=first][h];
        ++stat.total;
        stat.filled+=slot.occupied;
        if (slot.occupied && slot.key==key) { ++stat.hit; stat.right+=slot.successor==ids[t+1]; }
      }
    }
    return std::move(reader).finish();
  }
  void print(std::ostream& out,const std::string& view) const {
    if (slots.empty()) return;
    for (int g:{0,1}) for (U32 h=0;h<kEngramTotalHeads;++h) {
      const auto& q=results[g][h];
      out<<view<<'\t'<<(g?"values":"structure")<<'\t'<<h<<'\t'
         <<(h<12?"serial":h<20?"enclosure":"mixed")<<'\t'<<value_scopes.count()
         <<'\t'<<q.total<<'\t'<<q.filled<<'\t'<<q.hit<<'\t'<<q.right<<'\n';
    }
  }
};

// Historical action tapes use the ranking law of their issuing build.
// Compare that spelling and today's minimizer on exactly the same wire.
// Report absolute bytes and current fixed points independently.
struct Spelling {
  U64 sections=0,positions=0,bytes=0,fixed=0,unchanged=0,
      shorter=0,longer=0,better=0,worse=0,preferred=0,disfavored=0;
  void observe(std::span<const U16> saved,std::span<const U16> fresh,const Vocab& v,
               bool same_bytes,bool fixed_point) {
    ++sections;positions+=fresh.size();bytes+=same_bytes;fixed+=fixed_point;
    if(fresh.size()!=saved.size()) { (fresh.size()<saved.size()?shorter:longer)++;return; }
    auto [a,b]=std::ranges::mismatch(saved,fresh);
    if(a==saved.end()) {++unchanged;return;}
    __int128 delta=0;
    if(v.method!=1) for(auto i=a,j=b;i!=saved.end();++i,++j)
        delta+=v.credit[*j]-v.credit[*i];
    if(delta) { (delta>0?better:worse)++;return; }
    if(v.method==1) {
      auto it=std::ranges::mismatch(saved.rbegin(),saved.rend(),fresh.rbegin(),fresh.rend());
      a=std::prev(it.in1.base());b=std::prev(it.in2.base());
    }
    auto priority=[&](U16 id) {
        const auto n=int(v.word(id).size());
        return n>1 && v.method>=3 && v.numeric[id] ? -n : n;
    };
    (priority(*b)>priority(*a)?preferred:disfavored)++;
  }
  void print(std::ostream& o,const std::string& name,const char* mode) const {
    o<<name<<'\t'<<mode<<'\t'<<sections<<'\t'<<positions<<'\t'<<bytes<<'\t'<<fixed<<'\t'
     <<unchanged<<'\t'<<shorter<<'\t'<<longer<<'\t'<<better<<'\t'<<worse<<'\t'
     <<preferred<<'\t'<<disfavored<<'\n';
  }
};

struct Tape {
  std::ifstream manifest,bare,ccc;
  bool media=false;
  tags::Mode mode=tags::literal;
  std::string view;
  std::string key;
  Fields row;
  Locality* locality=nullptr;
  Spelling* scores=nullptr;
  explicit Tape(const fs::path& path):manifest(path),key(path.stem().string()) {
    const auto base=path.parent_path()/key;
    bare.open(base.string()+".clodtok.u16",std::ios::binary);
    ccc.open(base.string()+".ccctok-clodtok.u16",std::ios::binary);
    for (auto* s:{&bare,&ccc}) s->exceptions(std::ios::failbit|std::ios::badbit);
    std::string head;
    if (!std::getline(manifest,head)) throw std::runtime_error("missing tape index");
    media=head.starts_with("path\t");
    if (media) return;
    const auto at=key.find('-');
    view=key.substr(0,at);
    if (at!=std::string::npos) {
      const auto name=key.substr(at+1);
      auto found=std::find(std::begin(tags::names),std::end(tags::names),name);
      if (found==std::end(tags::names)) throw std::runtime_error("unknown field transform");
      mode=tags::Mode(found-std::begin(tags::names));
    }
  }
  bool next() {
    std::string line;
    if (!std::getline(manifest,line)) return false;
    row=cells(line,'\t');
    return true;
  }
  bool text() const {
    if (media && row.size()>15) return row.at(15)=="1";
    const auto& k=row.at(1);
    return !media || k=="dialogue" || k=="txt" || k=="html" || k=="js" || k=="xml";
  }
  static IDs read_ids(std::ifstream& in,U64 offset,U64 n) {
    in.seekg(2*offset,std::ios::beg);
    IDs ids(n);
    in.read(reinterpret_cast<char*>(ids.data()),2*n);
    little_endian(ids);
    return ids;
  }
  IDs actions() {
    const size_t offset=media?9:6;
    return read_ids(ccc,std::stoull(row.at(offset)),std::stoull(row.at(offset+1)));
  }
  Buffer get(bool framed,const Vocab& v,bool* repeated=nullptr) {
    const size_t start=media?7:4;
    const size_t off=start+(framed?2:0);
    const auto ids=read_ids(framed?ccc:bare,std::stoull(row.at(off)),std::stoull(row.at(off+1)));
    Buffer b;
    bool same=true;
    if (!framed) {
      clodtok::Scratch work;
      if (media) b.reserve(std::stoull(row[6]));
      expand_content(ids,text(),v,work,b);
      if (repeated) {
        IDs again;
        append_content(b,text(),v,work,again);
        same=ids==again;
        Buffer expanded;
        expand_content(again,text(),v,work,expanded);
        IDs next;
        append_content(expanded,text(),v,work,next);
        scores[0].observe(ids,again,v,expanded==b,next==again);
      }
    } else {
      const auto lengths=media ? cells(row.at(12),',') : Fields{row.at(off+1)};
      size_t at=0;
      for (const auto& entry:lengths) {
        const U64 n=std::stoull(entry);
        if (n>ids.size()-at) throw std::runtime_error("offset outside archived row");
        const auto slice=std::span<const U16>(ids).subspan(at,n);
        const auto f=locality ? locality->observe(slice,v,row[0]>="008400",std::stoull(row[5]))
                              : detokenize_ids(slice,v,false);
        Buffer raw;
        const auto extent=media && lengths.size()==1 ? std::stoull(row[6]) :
            f.enclosures.empty() ? 0 : f.enclosures.front().extent;
        if (!f.restore_byte_tree(raw,extent))
          throw std::runtime_error("damaged archived release");
        if (repeated) {
          const auto fresh=encode_ids(f,v);
          same &= std::ranges::equal(fresh,slice);
          const auto decoded=detokenize_ids(fresh,v,false);
          scores[1].observe(slice,fresh,v,decoded.wire==f.wire,encode_ids(decoded,v)==fresh);
        }
        if (lengths.size()==1) b=std::move(raw);
        else tags::emit(b,raw);
        at+=n;
      }
      if (at!=ids.size()) throw std::runtime_error("unaccounted IDs");
    }
    if (mode!=tags::literal) {
      auto expanded=tags::decode(b,mode);
      if (repeated) { tags::Stats m; same &= tags::encode(expanded,mode,m)==b; }
      b=std::move(expanded);
    }
    if (repeated) *repeated=same;
    return b;
  }
};

struct Totals {
  Spelling scores[2];
  std::string locality;
  U64 rows=0,bytes=0,direct=0,framed=0,retile_a=0,retile_b=0;
  void compare(Tape& f,Bytes source,const Vocab& v) {
    bool a=false,b=false;
    ++rows; bytes+=source.size();
    direct+=std::ranges::equal(f.get(false,v,&a),source);
    framed+=std::ranges::equal(f.get(true,v,&b),source);
    retile_a+=a; retile_b+=b;
  }
};
Totals replay(const fs::path& path,const Vocab& v,const fs::path& index,const fs::path& pack) {
  Tape f(path);
  Totals counts;
  f.scores=counts.scores;
  Locality locality;
  if (f.view=="markup" || f.view=="reading") f.locality=&locality;
  if (f.media) {
    while (f.next()) counts.compare(f,read(pack/f.row[0]),v);
  } else {
    const auto data=read(index/(f.view+".nul"));
    const auto manifest=index/(f.view+".index");
    std::ifstream metadata(manifest);
    fields(data,[&](Bytes raw) {
      std::string key;
      if (!f.next() || !std::getline(metadata,key) || key!=f.row[0]+"\t"+f.row[1]+"\t"+f.row[2])
        throw std::runtime_error("mismatched field roster");
      counts.compare(f,raw,v);
    });
    if (f.next()) throw std::runtime_error("extra field");
  }
  std::ostringstream os;
  locality.print(os,f.key);
  counts.locality=os.str();
  return counts;
}
}

int main(int argc,char** argv) {
  const bool media_compare=argc==6 && std::string_view(argv[2])=="compare-media";
  if (!(media_compare || (argc==5 && std::string_view(argv[2])=="windows") || (argc==4 && std::string_view(argv[2])=="catalog") ||
        (argc==6 && std::string_view(argv[2])=="compare") ||
        (argc==7 && std::string_view(argv[3])=="text") ||
        (argc==5 && (std::string_view(argv[3])=="media" || std::string_view(argv[3])=="field")))) {
    std::cerr<<"hsreplay ROOT catalog INDEX_DIR\n"
               "hsreplay ROOT windows REPORT_FILE PAIRS_PER_WINDOW\n"
               "hsreplay ROOT compare|compare-media PACK INDEX_DIR REPORT_FILE\n"
               "hsreplay ROOT direct|ccc text VIEW PAGE FIELD\n"
               "hsreplay ROOT direct|ccc media RELATIVE_PATH\n"
               "hsreplay ROOT ids|wire|scopes media|field RELATIVE_PATH\n"
               "hsreplay ROOT ids|wire|scopes text VIEW PAGE FIELD\n";
    return 2;
  }
  const fs::path dir=argv[1];
  const std::string action=media_compare?"compare":argv[2];
  if (action=="windows") {
    const U64 cap=std::stoull(argv[4]);
    if (!cap) return 2;
    windows(dir,argv[3],cap);
    return 0;
  }
  Vocab v;
  if (!v.load_ccv1(read(dir/"clodtok-768.ccv"))) throw std::runtime_error("missing dictionary");
  if (action=="catalog") {catalog(dir,argv[3],v);return 0;}
  const bool projected=action=="ids" || action=="wire" || action=="scopes";
  if (projected && std::string_view(argv[3])=="field")
    return present(recover(dir/"fields"/(std::string(argv[4])+".u16.zst")),v,action);
  std::vector<fs::path> paths;
  for (auto group:{"media","text"}) {
    if (media_compare && std::string_view(group)=="text") continue;
    if (action!="compare" && argv[3]!=std::string_view(group)) continue;
    if (!fs::exists(dir/group)) continue;
    for (const auto& f:fs::directory_iterator(dir/group))
      if (f.path().extension()==".tsv") paths.push_back(f.path());
  }
  std::sort(paths.begin(),paths.end());
  if (projected || action=="direct" || action=="ccc") {
    for (const auto& path:paths) {
      Tape f(path);
      if (!f.media && (argc!=7 || f.key!=argv[4])) continue;
      while (f.next()) {
        if (f.media ? f.row[0]!=argv[4] : f.row[0]!=argv[5] || f.row[1]!=argv[6]) continue;
        if (projected) return present(f.actions(),v,action);
        const auto data=f.get(action=="ccc",v);
        std::cout.write(reinterpret_cast<const char*>(data.data()),data.size());
        return 0;
      }
    }
    std::cerr<<"no such archived record\n"; return 1;
  }
  if (action!="compare" || argc!=6) return 2;
  std::vector<Totals> result(paths.size());
  tiles::Requests requests(tiles::hardware().workers);
  requests.map(paths.size(),[&](size_t i) {
    result[i]=replay(paths[i],v,argv[4],argv[3]);
  });
  std::ofstream scoring(fs::path(argv[5]).parent_path()/"spelling.tsv");
  scoring.exceptions(std::ios::badbit|std::ios::failbit);
  scoring<<"view\tmode\tsections\tcurrent_ids\tcurrent_exact\tcurrent_fixed\tunchanged\tshorter\tlonger\tbetter_score\tworse_score\tpreferred_tie\tdisfavored_tie\n";
  std::ofstream keys(fs::path(argv[5]).parent_path()/"engram.tsv");
  keys.exceptions(std::ios::badbit|std::ios::failbit);
  keys<<"view\ttarget\thead\tfamily\tvalue_scopes\tqueries\tfilled_bucket\tmatching_key\tmatching_successor\n";
  std::ofstream out(argv[5]);
  out.exceptions(std::ios::badbit|std::ios::failbit);
  out<<"tape\trows\tbytes\tbare_exact\tccc_exact\tbare_retile\tccc_retile\n";
  for (size_t j=0;j<paths.size();++j) {
    const auto& r=result[j];
    keys<<r.locality;
    r.scores[0].print(scoring,paths[j].stem().string(),"bare");
    r.scores[1].print(scoring,paths[j].stem().string(),"ccc");
    out<<paths[j].stem().string()<<'\t'<<r.rows<<'\t'<<r.bytes<<'\t'<<r.direct<<'\t'<<r.framed
       <<'\t'<<r.retile_a<<'\t'<<r.retile_b<<'\n';
  }
}
