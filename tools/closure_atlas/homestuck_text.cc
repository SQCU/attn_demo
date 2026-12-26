// One pair of token streams for each original UHC field. The control views
// are evaluated on the same boundaries. Neither source spelling nor the
// upstream reconstruction is used to restore the output.
#include "homestuck_markup.h"
#include "clodtok_fit.h"
#include <numeric>
#include <map>
#include <iomanip>
#include <thread>
#include <sstream>

namespace {
using namespace hs;
using IDs=std::vector<U16>;
using Row=std::array<U64,8>;
constexpr const char* roles[]={"direct","","","header","metadata","support","values","close"};

struct Book { std::string name; fs::path path; std::string ref; };
struct Run {
  std::ostringstream markers,totals,frequencies,agreement,edits,glyphs;
};
struct Writer {
  std::ofstream a,b,index;
  U64 offset_a=0,offset_b=0;
  void open(const fs::path& dir,const std::string& key) {
    a.open(dir/(key+".clodtok.u16"),std::ios::binary);
    b.open(dir/(key+".ccctok-clodtok.u16"),std::ios::binary);
    index.open(dir/(key+".tsv"));
    for (auto* out : {&a,&b,&index}) out->exceptions(std::ios::badbit|std::ios::failbit);
    index<<"page\tfield\tbytes\trewritten\tbare_offset\tbare_ids\tccc_offset\tccc_ids\twire_bytes\tbare_exact\tccc_exact\tstable\n";
  }
  void write(const std::string& key,U64 n,const IDs& bare,const IDs& ccc,U64 wire,bool x,bool y,bool z) {
    a.write(reinterpret_cast<const char*>(bare.data()),bare.size()*2);
    b.write(reinterpret_cast<const char*>(ccc.data()),ccc.size()*2);
    index<<key<<'\t'<<n<<'\t'<<offset_a<<'\t'<<bare.size()<<'\t'<<offset_b<<'\t'<<ccc.size()
         <<'\t'<<wire<<'\t'<<x<<'\t'<<y<<'\t'<<z<<'\n';
    offset_a+=bare.size(); offset_b+=ccc.size();
  }
};

// Count cuts in a Unicode scalar, including a cut in an upstream byte
// fallback. Match the possibly case-marked scalar to the original field.
// Keep controls separate in the archive census. A glyph may span scalars.
struct ScalarCounts {
  struct Row { U64 n=0,bytes=0,split=0,cuts=0,alone=0,shared=0; };
  std::map<U32,Row> by_scalar;
  Buffer stream;
  std::vector<U32> owners;
  void clear() { stream.clear(); owners.clear(); }
  void add(Bytes w, U32 position) {
    tags::emit(stream,w);
    owners.insert(owners.end(),w.size(),position);
  }
  void finish(Bytes source) {
    size_t p=0;
    for (size_t i=0;i<stream.size();) {
      if (stream[i]<128 || stream[i]>=kLandBow) { ++i; continue; }
      const auto start=i;
      const auto c=land_scalar(stream,i);
      while (p<source.size() && source[p]<128) ++p;
      const auto raw=p==source.size()?0x110000u:land_scalar(source,p);
      const auto key=c==raw || land_to_upper(c)==raw ? raw:0x110000u;
      auto& r=by_scalar[key];
      ++r.n; r.bytes+=i-start;
      const auto boundaries=owners[i-1]-owners[start];
      r.split+=boundaries>0; r.cuts+=boundaries;
      if (!boundaries) {
        if ((start>0 && owners[start-1]==owners[start]) || (i<stream.size() && owners[i]==owners[start]))
          ++r.shared;
        else ++r.alone;
      }
    }
    while (p<source.size()) if (land_scalar(source,p)>=128) ++by_scalar[0x110000u].n;
  }
  void print(std::ostream& out,const std::string& name,const std::string& view) const {
    for (const auto& [cp,row]:by_scalar) {
      out<<name<<'\t'<<view<<"\tU+"<<std::uppercase<<std::hex<<std::setw(4)<<std::setfill('0')
         <<cp<<std::dec<<'\t'<<row.n<<'\t'<<row.bytes<<'\t'<<row.split<<'\t'<<row.cuts
         <<'\t'<<row.alone<<'\t'<<row.shared<<'\n';
    }
  }
};

// Separate equal cost, equal concatenated marker stream and equal ordered
// pieces. Equal cost alone can conceal a different input or a different tie.
struct Reference {
  Buffer tape,expected,ours;
  size_t pos=0;
  U64 n=0,positions=0,imported=0,same_count=0,same_marker=0,same_stream=0,same_ids=0,first_equal=0;
  U64 empty=0,alt_ties=0,changed_cost=0,reference_cost_same=0,reference_cost_diff=0;
  static Buffer just_marks(Bytes b) {
    Buffer v;
    for (U8 x:b) if (x>=kLandBow && x<=kLandCaps) v.push_back(x);
    return v;
  }
  U64 extra_bow=0,extra_bow_empty=0,retile_cost=0,retile_same=0,retile_pieces=0,reader_exact=0;
  ScalarCounts chars;
  U64 quote=0,spacing=0,symbol=0,other=0;
  Buffer unmarked;
  void consume(const Vocab& v,const IDs& ids,Bytes source,bool wide) {
    const size_t start=pos;
    if (wide) chars.clear();
    ours.clear(); expected.clear();
    size_t j=0;
    bool eq=true;
    while (tape.at(pos)) {
      const auto len=tape[pos++];
      const auto w=Bytes(tape).subspan(pos,len);
      if (wide) chars.add(w,U32(j));
      if (j>=ids.size() || !std::ranges::equal(w,v.word(ids[j]))) eq=false;
      first_equal+=eq; ++j;
      tags::emit(expected,w); pos+=len;
    }
    ++pos; ++n;
    empty+=j==0 && ids.empty();
    for (U16 id:ids) tags::emit(ours,v.word(id));
    if (wide) chars.finish(source);
    if (expected.size()==ours.size()+1 && expected.front()==kLandBow &&
        std::ranges::equal(Bytes(expected).subspan(1),ours)) {
      ++extra_bow;
      extra_bow_empty+=source.empty();
    } else if (expected!=ours) {
      const size_t h=!expected.empty() && expected.front()==kLandBow && (ours.empty() || ours.front()!=kLandBow);
      const auto base=Bytes(expected).subspan(h);
      const size_t q=std::mismatch(base.begin(),base.end(),ours.begin(),ours.end()).first-base.begin();
      if (q+1<base.size() && base[q]==' ' && base[q+1]=='\'') ++quote;
      else if (q+1<base.size() && base[q]==' ' && base[q+1]==' ') ++spacing;
      else if (q && base[q-1]>=128 && base[q-1]<kLandBow && q<base.size() && base[q]==kLandEow) ++symbol;
      else ++other;
    }
    reader_exact+=land_unmark(expected,unmarked) && std::ranges::equal(unmarked,source);
    const auto tiled=v.tile(expected);
    retile_cost+=tiled.size();
    retile_same+=tiled.size()==j;
    bool same=tiled.size()==j;
    size_t k=start;
    for (auto id:tiled) {
      if (!same) break;
      const auto len=tape[k++];
      same=std::ranges::equal(v.word(id),Bytes(tape).subspan(k,len));
      k+=len;
    }
    retile_pieces+=same;
    const bool markers=just_marks(expected)==just_marks(ours);
    positions+=j; imported+=ids.size(); same_count+=j==ids.size(); same_marker+=markers;
    same_stream+=expected==ours; same_ids+=eq && j==ids.size();
    alt_ties+=expected==ours && !eq && j==ids.size();
    changed_cost+=expected==ours && j!=ids.size();
    if (expected==ours) reference_cost_same+=j; else reference_cost_diff+=j;
  }
};

void measure(const Book& book,const Vocab& v,const fs::path& input,const fs::path& oracle,
             const fs::path& store,const std::string& view,tags::Mode mode,Run& r) {
  const bool original=mode==tags::literal;
  const bool suffix=view=="later";
  const bool save=!suffix && book.name=="clodtok-768";
  const auto key=original?view:view+"-"+tags::names[mode];
  const std::string source_view=suffix ? "markup" : view;
  const auto data=read(input/(source_view+".nul"));
  const bool paired=original && !book.ref.empty();
  Reference ref;
  ScalarCounts chars;
  if (paired) ref.tape=read(oracle/(book.ref+"-"+view+".bin"));
  std::ifstream manifest(input/(source_view+".index"));
  Writer files;
  if (save) files.open(store,key);
  std::vector<Row> freq(v.size);
  U64 docs=0,nonempty=0,exact_a=0,exact_b=0,stable=0,values_same=0,strict=0,wire_len=0;
  Row raw{},positions{},compound{};
  Vocab::Scratch work;
  tags::Stats m;
  IDs bare,full,recode;
  Buffer restored,expanded;
  fields(data,[&](Bytes source) {
    if (suffix) {
      std::string row;
      if (!std::getline(manifest,row)) throw std::runtime_error("missing input field");
      if (row.compare(0,6,"008400")<0) return;
    }
    ++docs; nonempty+=!source.empty();
    const auto rewritten=tags::encode(source,mode,m);
    bare.clear();
    append_content(rewritten,true,v,work,bare);
    const bool wide=original && std::any_of(source.begin(),source.end(),[](U8 c){return c>=128;});
    if (wide) {
      chars.clear();
      U32 position=0;
      for (auto id:bare) chars.add(v.word(id),position++);
      chars.finish(source);
    }
    if (paired) ref.consume(v,bare,source,wide);
    positions[0]+=bare.size();
    for (auto id:bare) ++freq[id][0];
    expand_content(bare,true,v,work,expanded);
    const bool a=expanded==rewritten && std::ranges::equal(tags::decode(expanded,mode),source);
    exact_a+=a;
    const auto wire=encode_bytes(rewritten,fourcc('T','E','X','T'));
    wire_len+=wire.size();
    Transducer tx(false);
    tx.feed(wire);
    const auto forest=std::move(tx).finish();
    full.clear();
    size_t compared=0;
    bool match=true;
    for (const auto& s:forest.spans) if (spelling_span(s)) {
      auto begin=full.size();
      append_spelling(forest,s,v,work,full);
      raw[s.kind]+=s.wire_hi-s.wire_lo;
      positions[s.kind]+=full.size()-begin;
      for (size_t i=begin;i<full.size();++i) {
        ++freq[full[i]][s.kind];
        compound[s.kind]+=full[i]>=256;
        if (s.kind==SPAN_VALUES) {
          match &= compared<bare.size() && bare[compared]==full[i];
          ++compared;
        }
      }
    }
    values_same+=match && compared==bare.size();
    const auto decoded=detokenize_ids(full,v);
    const bool ok=decoded.is_strict_valid() && decoded.wire==wire;
    strict+=ok;
    restored.clear();
    const bool got=decoded.restore_bytes(0,restored,{},rewritten.size());
    auto original_bytes=tags::decode(restored,mode);
    const bool b=ok && got && restored==rewritten && std::ranges::equal(original_bytes,source);
    exact_b+=b;
    tags::Stats repeat;
    const auto again=tags::encode(original_bytes,mode,repeat);
    recode.clear();
    append_content(again,true,v,work,recode);
    const bool z=again==rewritten && recode==bare && encode_ids(decoded,v)==full;
    stable+=z;
    if (save) {
      std::string line;
      if (!std::getline(manifest,line)) throw std::runtime_error("missing input field");
      files.write(line,rewritten.size(),bare,full,wire.size(),a,b,z);
    }
  });
  if (original) chars.print(r.glyphs,book.name,view);
  if (paired) {
    ref.chars.print(r.glyphs,book.ref,view);
    if (ref.pos!=ref.tape.size()) throw std::runtime_error("different number of reference fields");
    r.agreement<<book.name<<'\t'<<view;
    for (auto x:{ref.n,ref.empty,ref.positions,ref.imported,ref.same_count,ref.same_marker,ref.same_stream,
                 ref.same_ids,ref.first_equal,ref.alt_ties,ref.changed_cost,ref.reference_cost_same,ref.reference_cost_diff,
                 ref.extra_bow,ref.extra_bow_empty,ref.retile_cost,ref.retile_same,ref.retile_pieces,ref.reader_exact,
                 ref.quote,ref.spacing,ref.symbol,ref.other})
      r.agreement<<'\t'<<x;
    r.agreement<<'\n';
  }
  if (save || (suffix && book.name=="clodtok-768")) {
    r.edits<<key;
    for (auto x:{m.input,m.output,m.open,m.tag_bytes,m.literals,m.paired,m.verbatim_close,m.changed,m.copied,
                 m.distinct_bytes,m.max_depth,m.escaped,m.labels,m.reused_labels,m.label_bytes}) r.edits<<'\t'<<x;
    for (auto x:m.refs) r.edits<<'\t'<<x;
    r.edits<<'\n';
  }
  Counts seen,events,typed;
  U64 shared=0,used=0,structural=0;
  for (U32 i=0;i<v.size;++i) {
    const auto& f=freq[i];
    const auto word=v.word(i);
    if (f[0]) { seen.add(word,1,!original); events.add(word,f[0],!original); }
    if (f[SPAN_VALUES]) typed.add(word,f[SPAN_VALUES],!original);
    const bool st=f[3]||f[4]||f[5]||f[7];
    shared+=st && f[6]; used+=st||f[6]; structural+=st;
    if ((save || suffix || book.name=="clodtok-2048") && (f[0] || f[6] || st)) {
      r.frequencies<<book.name<<'\t'<<key<<'\t'<<i<<'\t'<<f[0];
      for (size_t j=3;j<8;++j) r.frequencies<<'\t'<<f[j];
      r.frequencies<<'\n';
    }
  }
  events.print(r.markers,book.name,key,"positions");
  seen.print(r.markers,book.name,key,"used");
  typed.print(r.markers,book.name,key,"ccc_values");
  r.totals<<book.name<<'\t'<<key;
  const U64 count=std::accumulate(positions.begin()+3,positions.end(),U64(0));
  for (auto x:{docs,nonempty,m.input,m.output,positions[0],wire_len,count,exact_a,strict,exact_b,
               stable,values_same,used,structural,shared}) r.totals<<'\t'<<x;
  for (size_t j=3;j<8;++j) r.totals<<'\t'<<raw[j]<<'\t'<<positions[j]<<'\t'<<compound[j];
  r.totals<<'\n';
}
void execute(const Book& book,Run& r,const fs::path& input,const fs::path& oracle,const fs::path& store) {
  Vocab v;
  if (!v.load_ccv1(read(book.path))) throw std::runtime_error("unreadable CCV1 dictionary");
  Counts vocab;
  for (U32 i=0;i<v.size;++i) vocab.add(v.word(i),1,false,marks_text(v.method));
  vocab.print(r.markers,book.name,"vocabulary","available");
  if (book.ref.empty()) {
    for (auto mode:{tags::literal,tags::delta,tags::label})
      measure(book,v,input,oracle,store,"later",mode,r);
    if (book.name.starts_with("prefix-")) return;
  }
  for (auto view:{"markup","reading","record","damara","game"}) {
    measure(book,v,input,oracle,store,view,tags::literal,r);
    if (std::string_view(view)=="markup" || std::string_view(view)=="game" || std::string_view(view)=="damara")
      for (auto m:{tags::delimiters,tags::recent,tags::nested,tags::delta,tags::label})
        measure(book,v,input,oracle,store,view,m,r);
  }
}

void fit_prefix(const fs::path& index,const fs::path& folder,const fs::path& stats,std::vector<Book>& books) {
  // The only fitting data are complete TEXT disclosures ending before page
  // 008400. All later pages and all four secrets are excluded. The exact
  // same fields and the same budget go to each fit in a column.
  const auto data=read(index/"markup.nul");
  fs::create_directories(folder);
  std::ofstream report(stats/"prefix-fit.tsv");
  report<<"book\tmethod\tmode\tsize\tseed\tfields\tsource_bytes\twire_bytes\tatoms\tccc_ids\tbytes_in_book\n";
  for (auto mode:{tags::literal,tags::delta,tags::label}) {
    std::ifstream rows(index/"markup.index");
    std::vector<Buffer> wires;
    tags::Stats s;
    fields(data,[&](Bytes source) {
      std::string row;
      if (!std::getline(rows,row)) throw std::runtime_error("missing input field");
      if (row.compare(0,6,"008400")<0)
        wires.push_back(encode_bytes(tags::encode(source,mode,s),fourcc('T','E','X','T')));
    });
    clodtok::Source training{1.,{}};
    for (const auto& wire:wires) training.documents.emplace_back(wire);
    for (auto [method,size]:{std::pair{3,768},std::pair{3,2048},std::pair{2,768}}) {
      const clodtok::FitOptions opt{U8(method),U32(size),12,1.15,2,1e-30,2,8,UINT64_MAX};
      auto built=clodtok::fit(std::span(&training,1),opt);
      const auto name=std::string("prefix-")+tags::names[mode]+(method==3?"-clodtok-":"-mingram-")+std::to_string(size);
      const auto path=folder/(name+".ccv");
      std::ofstream file(path,std::ios::binary);
      file.exceptions(std::ios::failbit|std::ios::badbit);
      file.write(reinterpret_cast<const char*>(built.ccv.data()),built.ccv.size());
      books.push_back(Book{name,path,""});
      const auto& m=built.sources.at(0);
      report<<name<<'\t'<<method<<'\t'<<tags::names[mode]<<'\t'<<size<<'\t'<<built.seed_size<<'\t'
            <<m.documents<<'\t'<<s.input<<'\t'<<m.wire_bytes<<'\t'<<m.atoms<<'\t'<<m.tokens<<'\t'<<built.ccv.size()<<'\n';
    }
  }
}
}

int main(int argc,char** argv) {
  if (argc!=6) {std::cerr<<"usage: hstext INDEX_DIR REFERENCE_DIR BOOK_DIR PRIVATE_DIR STATS_DIR\n";return 2;}
  const fs::path input=argv[1],oracle=argv[2],books=argv[3],store=argv[4],stats=argv[5];
  fs::create_directories(store); fs::create_directories(stats);
  std::vector<Book> jobs={{"clodtok-768",books/"clodtok-768.ccv",""},
                          {"clodtok-2048",books/"clodtok-2048.ccv",""},
                          {"mingram-768",books/"mingram-768.ccv",""},
                          {"import-3.0",oracle/"ctok-3.0.ccv","ctok-3.0"},
                          {"import-4.7",oracle/"ctok-4.7.ccv","ctok-4.7"}};
  fit_prefix(input,store.parent_path()/"books",stats,jobs);
  std::vector<Run> runs(jobs.size());
  std::vector<std::jthread> pool;
  for (size_t i=0;i<jobs.size();++i) pool.emplace_back([&,i]{execute(jobs[i],runs[i],input,oracle,store);});
  pool.clear();
  std::ofstream markers(stats/"markers.tsv"),totals(stats/"text.tsv"),freq(stats/"text-frequency.tsv"),
      agreement(stats/"agreement.tsv"),edits(stats/"edits.tsv"),glyphs(stats/"unicode-tiling.tsv");
  glyphs<<"book\tview\tcodepoint\tscalars\tmarked_bytes\tsplit\tinternal_cuts\tstandalone\tinside_larger_piece\n";
  Counts::header(markers);
  totals<<"book\tview\tfields\tnonempty\tbytes\trewritten\tbare_ids\tccc_bytes\tccc_ids\tbare_exact\tstrict\tccc_exact"
          "\tstable\tidentical_value_fields\tccc_used\tstructural_used\tshared";
  for (size_t i=3;i<8;++i) totals<<'\t'<<roles[i]<<"_bytes\t"<<roles[i]<<"_ids\t"<<roles[i]<<"_compounds";
  totals<<'\n';
  freq<<"book\tview\tid\tbare\theader\tmetadata\tsupport\tvalues\tclose\n";
  agreement<<"book\tview\tfields\tboth_empty\tctok_ids\timport_ids\tequal_cost\tequal_marker_sequence"
             "\tequal_stream\tequal_pieces\tcommon_prefix_ids\tsame_stream_alternate_tiling"
             "\tsame_stream_different_price\tctok_ids_equal_stream\tctok_ids_different_stream"
             "\tonly_extra_initial_bow\tof_which_empty\tretiling_ctok_stream_ids\tretiled_equal_cost\tretiled_equal_pieces"
             "\treference_expansion_decodes_exactly\tfirst_quote\tfirst_space_run\tfirst_nonascii_border\tfirst_other\n";
  edits<<"view\tbytes\trewritten\topening_tags\ttag_bytes\tliteral_open\trecovered_close\tliteral_close"
         "\tpatches\tcopied_bytes\tchanged_bytes\tdepth\tescapes\tlabels\treused_labels\tlabel_bytes\tref_0\tref_1\tref_2\tref_3\tref_4\n";
  for (const auto& r:runs) {
    glyphs<<r.glyphs.str(); markers<<r.markers.str(); totals<<r.totals.str(); freq<<r.frequencies.str();
    agreement<<r.agreement.str(); edits<<r.edits.str();
  }
  std::cerr<<"processed "<<jobs.size()<<" dictionaries\n";
}
