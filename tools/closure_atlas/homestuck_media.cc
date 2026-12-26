// All HS2 assets plus off-tree inline images. No rendering, audio synthesis,
// Flash execution, network access, OCR or replacement of the source bytes.
#include "homestuck_counts.h"
#include "cca/media_spans.h"
#include <map>
#include <numeric>
#include <sstream>
#include <thread>

namespace {
using namespace hs;
using IDs = std::vector<U16>;
constexpr size_t lanes = 8;
constexpr U64 max_packet_group = 8u<<20;

struct Source {
  std::string path, type, relation;
  size_t size;
  unsigned direct, inlined, banner;
  bool text=false, packets=false;
  U64 first=0, count=0;
};
using RoleRow = std::array<U64,8>; // 0 bare, 3..7 typed
struct Totals {
  U64 files=0, bytes=0, standalone=0, wire=0, ids=0, chunks=0, packet_files=0, demux_fail=0;
  U64 declared=0, matching=0, prior_parent=0;
  U64 video=0,audio=0,multi_video=0, exact_bare=0, exact_ccc=0;
  RoleRow by_role{},compounds{},raw{};
  void add(const Totals& b) {
    declared+=b.declared; matching+=b.matching; prior_parent+=b.prior_parent;
    files+=b.files; bytes+=b.bytes; standalone+=b.standalone; wire+=b.wire; ids+=b.ids;
    chunks+=b.chunks; packet_files+=b.packet_files; demux_fail+=b.demux_fail;
    video+=b.video; audio+=b.audio; multi_video+=b.multi_video;
    exact_bare+=b.exact_bare; exact_ccc+=b.exact_ccc;
    for (size_t i=0; i<raw.size(); ++i) {
      by_role[i]+=b.by_role[i]; compounds[i]+=b.compounds[i]; raw[i]+=b.raw[i];
    }
  }
  void print(std::ostream& o) const {
    for (auto n:{files,bytes,standalone,wire,ids,chunks,packet_files,demux_fail,video,audio,
                 multi_video,exact_bare,exact_ccc}) o<<'\t'<<n;
    for (size_t i=3;i<8;++i) o<<'\t'<<raw[i]<<'\t'<<by_role[i]<<'\t'<<compounds[i];
    o<<'\t'<<declared<<'\t'<<matching<<'\t'<<prior_parent<<'\n';
  }
};

struct Worker {
  std::vector<Source> inputs;
  std::map<std::pair<std::string,std::string>,Totals> counts;
  std::map<std::string,std::vector<RoleRow>> hist;
  U64 load=0;
};

void write_ids(std::ostream& out,const IDs& ids) {
  out.write(reinterpret_cast<const char*>(ids.data()),2*ids.size());
}

void run(Worker& worker,size_t lane,const Vocab& v, const fs::path& root,const fs::path& store,
         const fs::path& declarations,const std::string& batch) {
  const bool typed=!batch.empty();
  std::ifstream spans;
  if (typed) {
    spans.exceptions(std::ios::badbit|std::ios::failbit);
    spans.open(declarations/"spans.bin",std::ios::binary);
  }
  const auto prefix=store/((typed ? batch : "files")+"-"+std::to_string(lane));
  std::ofstream raw(prefix.string()+".clodtok.u16",std::ios::binary);
  std::ofstream coded(prefix.string()+".ccctok-clodtok.u16",std::ios::binary);
  std::ofstream index(prefix.string()+".tsv");
  for (auto* o : {&raw,&coded,&index}) o->exceptions(std::ios::badbit|std::ios::failbit);
  index<<"path\tkind\trelation\tdirect\tinline\tbanner\tbytes\tbare_offset\tbare_ids\tccc_offset\tccc_ids\twire_bytes\treleases\tbare_exact\tccc_exact\ttext\tdeclared\tmatching\tprior_parent\n";
  U64 ar=0,ac=0;
  for (const auto& src : worker.inputs) {
    Totals t;
    t.files=1;
    const auto bytes=read(root/src.path);
    t.bytes=bytes.size();
    auto& hist=worker.hist[src.type];
    hist.resize(v.size);
    {
      Vocab::Scratch scratch;
      IDs ids;
      append_content(bytes,src.text,v,scratch,ids);
      for (const auto id : ids) ++hist[id][0];
      t.standalone=ids.size();
      write_ids(raw,ids);
      Buffer recovered;
      expand_content(ids,src.text,v,scratch,recovered);
      t.exact_bare=bytes==recovered;
    }
    using Packet=std::tuple<U64,U64,U32,U32>;
    std::vector<Packet> pkts;
    if (typed) {
      // The source parser supplies the physical partition. No codec inference.
      struct Entry { U64 end; U32 parent, role; };
      std::vector<Entry> data(src.count);
      spans.seekg(src.first*16);
      if (src.count) spans.read(reinterpret_cast<char*>(data.data()),src.count*16);
      U64 start=0;
      pkts.reserve(src.count);
      for (const auto& e:data) {
        if (e.end<start || e.end>bytes.size() || (e.parent!=UINT32_MAX && e.parent>=pkts.size()))
          throw std::runtime_error("broken source declaration "+src.path);
        pkts.emplace_back(start,e.end,e.parent,e.role);
        start=e.end;
      }
      if (src.count && start!=bytes.size()) throw std::runtime_error("missing literal suffix "+src.path);
    } else if (src.packets) {
      try {
        for (const auto& [lo,hi,parent,role] : media::demux_spans_ram(bytes.data(),bytes.size()))
          pkts.emplace_back(lo,hi,parent==65535 ? UINT32_MAX : U32(parent),role);
      }
      catch (const std::runtime_error&) { ++t.demux_fail; }
    }
    for (const auto& p : pkts) {
      auto tag=std::get<3>(p);
      t.video+=tag==0x4B444956u || tag==0x50444956u;
      t.audio+=tag==0x4B445541u;
    }
    t.packet_files=(t.video+t.audio)>0;
    t.multi_video=t.video>1;
    // A media release ends between complete upstream spans. Express a parent
    // prior to this release by the new release root. Never split a packet.
    std::vector<ByteSpan> parts;
    U64 next=0;
    std::vector<U64> lengths;
    bool exact=true;
    auto write_release=[&](U64 hi) {
      const Bytes input=Bytes(bytes).subspan(next,hi-next);
      const auto wire=parts.empty() ? encode_bytes(input,src.text ? fourcc('T','E','X','T') :
                                                                   fourcc('B','Y','T','E'))
                                    : encode_spans(input,parts,fourcc('S','P','A','N'),typed);
      t.wire+=wire.size();
      ++t.chunks;
      Transducer projector(false);
      projector.feed(wire);
      const auto tree=std::move(projector).finish();
      IDs ids;
      ids.reserve(wire.size());
      Vocab::Scratch scratch;
      for (const auto& s : tree.spans) if (spelling_span(s)) {
        auto begin=ids.size();
        append_spelling(tree,s,v,scratch,ids);
        t.raw[s.kind]+=s.wire_hi-s.wire_lo;
        t.by_role[s.kind]+=ids.size()-begin;
        for (size_t i=begin; i<ids.size(); ++i) {
          ++hist[ids[i]][s.kind];
          t.compounds[s.kind]+=ids[i]>=256;
        }
      }
      write_ids(coded,ids);
      lengths.push_back(ids.size());
      t.ids+=ids.size();
      const auto decoded=detokenize_ids(ids,v);
      Buffer original;
      exact &= decoded.wire==wire && decoded.is_strict_valid() &&
               decoded.restore_bytes(0,original,{},input.size()) &&
               std::ranges::equal(original,input);
      if (typed && !parts.empty()) {
        t.declared+=parts.size();
        if (decoded.enclosures.size()!=parts.size()+1) exact=false;
        for (size_t i=0;i<parts.size() && i+1<decoded.enclosures.size();++i) {
          const auto& node=decoded.enclosures[i+1];
          const auto& p=parts[i];
          const U32 parent=p.parent==0xffff ? 0 : p.parent+1;
          t.matching+=node.parent==parent && node.extent==p.hi-p.lo &&
            node.meta_hi-node.meta_lo==4 && load_le32(decoded.wire.data()+node.meta_lo)==p.tag;
        }
      }
      parts.clear();
      next=hi;
    };
    size_t base=0;
    for (size_t i=0;i<pkts.size();++i) {
      const auto [lo,hi,parent,tag]=pkts[i];
      // A typed observation may move a release cut to the next root.
      // Its explicit parent edges must survive arbitrary group sizing.
      size_t end=i+1;
      if (typed && parent==UINT32_MAX) {
        while (end<pkts.size() && std::get<2>(pkts[end])!=UINT32_MAX) ++end;
        if (end-i>65534) throw std::runtime_error("oversized indivisible source tree "+src.path);
      }
      if (!parts.empty() && (!typed || parent==UINT32_MAX) &&
          (std::get<1>(pkts[end-1])-next>max_packet_group || end-base>65534)) {
        write_release(lo);
        base=i;
      }
      t.prior_parent+=parent<base;
      const U16 p=parent==UINT32_MAX || parent<base ? 65535 : U16(parent-base);
      parts.push_back({lo-next,hi-next,p,tag});
    }
    write_release(bytes.size());
    t.exact_ccc=exact;
    worker.counts[{src.relation,src.type}].add(t);
    index<<src.path<<'\t'<<src.type<<'\t'<<src.relation<<'\t'<<src.direct<<'\t'<<src.inlined<<'\t'<<src.banner
         <<'\t'<<t.bytes<<'\t'<<ar<<'\t'<<t.standalone<<'\t'<<ac<<'\t'<<t.ids<<'\t'<<t.wire<<'\t';
    for (size_t i=0; i<lengths.size(); ++i) index<<(i ? "," : "")<<lengths[i];
    index<<'\t'<<t.exact_bare<<'\t'<<t.exact_ccc<<'\t'<<src.text<<'\t'<<t.declared<<'\t'<<t.matching<<'\t'<<t.prior_parent<<'\n';
    ar+=t.standalone;
    ac+=t.ids;
  }
}

int main_impl(int argc,char** argv) {
  if (argc!=6 && argc!=7) {std::cerr<<"usage: hsmedia PACK INDEX_DIR BOOK PRIVATE_DIR STATS_DIR [BATCH]\n"; return 2;}
  av_log_set_level(AV_LOG_QUIET);
  const fs::path root=argv[1],store=argv[4],report=argv[5];
  fs::create_directories(store);
  fs::create_directories(report);
  Vocab v;
  if (!v.load_ccv1(read(argv[3]))) throw std::runtime_error("unreadable CCV1 dictionary");
  const std::string batch=argc==7 ? argv[6] : "";
  std::ifstream manifest(fs::path(argv[2])/(batch.empty() ? "assets.tsv" : "works.tsv"));
  if (!manifest) throw std::runtime_error("missing input manifest");
  manifest.exceptions(std::ios::badbit);
  std::vector<Source> all;
  std::string path;
  while (std::getline(manifest,path,'\t')) {
    Source s{};
    s.path=path;
    if (!batch.empty()) {
      std::string line,mode;
      std::getline(manifest,line);
      std::istringstream spec(line);
      if (!(spec>>s.relation>>s.type>>mode>>s.first>>s.count)) throw std::runtime_error("incomplete declaration");
      s.text=mode=="text";
      s.size=fs::file_size(root/s.path);
      all.push_back(std::move(s));
      continue;
    }
    if (!(manifest>>s.direct>>s.inlined>>s.banner)) throw std::runtime_error("incomplete manifest");
    manifest.ignore(std::numeric_limits<std::streamsize>::max(),'\n');
    s.relation=s.direct?"page":s.inlined?"inline":s.banner?"banner":"supporting";
    auto ext=fs::path(s.path).extension().string();
    if (!ext.empty()) ext.erase(0,1);
    std::transform(ext.begin(),ext.end(),ext.begin(),[](unsigned char c){return std::tolower(c);});
    s.text=ext=="xml" || ext=="html" || ext=="js" || ext=="txt" || ext.empty();
    s.packets=ext=="mp4" || ext=="gif" || ext=="mp3" || ext=="wav" || ext=="oga" || ext=="ogg";
    s.type=ext.empty()?"dialogue":ext;
    s.size=fs::file_size(root/s.path);
    all.push_back(std::move(s));
  }
  std::sort(all.begin(),all.end(),[](const Source& a,const Source& b){
    return a.size!=b.size ? a.size>b.size : a.path<b.path;
  });
  std::array<Worker,lanes> workers;
  for (auto& s:all) {
    // Keep the two largest standalone traceback buffers on separate lanes.
    auto& w=*std::min_element(workers.begin(),workers.end(),[](const auto& a,const auto& b){return a.load<b.load;});
    w.load+=s.size;
    w.inputs.push_back(std::move(s));
  }
  std::vector<std::jthread> threads;
  for (size_t i=0;i<lanes;++i) threads.emplace_back([&,i]{run(workers[i],i,v,root,store,argv[2],batch);});
  threads.clear();
  Worker total;
  for (const auto& w : workers) {
    for (const auto& [key,val] : w.counts) total.counts[key].add(val);
    for (const auto& [type,h] : w.hist) {
      auto& target=total.hist[type];
      target.resize(h.size());
      for (size_t i=0;i<h.size();++i)
        for (size_t j=0;j<h[i].size();++j) target[i][j]+=h[i][j];
    }
  }
  std::ofstream table(report/"assets.tsv"),hist(report/"asset-frequency.tsv");
  table<<"relation\tkind\tfiles\tbytes\tbare_ids\tccc_bytes\tccc_ids\treleases\tpacket_files\tdemux_failures"
         "\tvideo_packets\taudio_packets\tfiles_multi_video\tbare_exact\tccc_exact";
  for (auto role : {"header","metadata","support","values","close"})
    table<<'\t'<<role<<"_bytes\t"<<role<<"_ids\t"<<role<<"_compounds";
  table<<"\tdeclared\tmatching\tprior_parent\n";
  for (const auto& [key,t] : total.counts) {
    table<<key.first<<'\t'<<key.second;
    t.print(table);
  }
  hist<<"kind\tid\tbare\theader\tmetadata\tsupport\tvalues\tclose\n";
  for (const auto& [type,h] : total.hist) for (size_t i=0;i<h.size();++i) {
    if (!std::accumulate(h[i].begin(),h[i].end(),U64(0))) continue;
    hist<<type<<'\t'<<i<<'\t'<<h[i][0];
    for (size_t j=3;j<8;++j) hist<<'\t'<<h[i][j];
    hist<<'\n';
  }
  std::cerr<<"processed "<<all.size()<<" assets\n";
  return 0;
}
}
int main(int argc,char** argv) { return main_impl(argc,argv); }
