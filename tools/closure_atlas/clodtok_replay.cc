// Offline measurement on complete archived CCA3 documents. The input
// dictionary was unmarked MinGram, so no source parser or media transform
// participates. All new spellings and replays use the deployed headers.
#include "clodtok_fit.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>

using namespace cca;
namespace fs = std::filesystem;

namespace {
using Bytes = std::span<const U8>;
using Buffer = std::vector<U8>;
constexpr const char* splits[] = {"pretrain_train","pretrain_val","chat_train","chat_val"};
constexpr const char* sources[] = {"su_text","gamefaqs","wikipedia","reddit",
                                   "su_media","ghost_media","animatrix_media","utena_media"};

Buffer read(const fs::path& path) {
  Buffer data(fs::file_size(path));
  std::ifstream file(path, std::ios::binary);
  file.exceptions(std::ios::badbit|std::ios::failbit);
  file.read(reinterpret_cast<char*>(data.data()), data.size());
  return data;
}

struct Doc {
  Buffer wire;
  size_t split, source, archived_ids, prompt_bytes;
  std::string modality;
};

std::vector<Doc> recover(const fs::path& root) {
  Vocab old;
  if (!old.load_ccv1(read(root/"vocabs/mingram.ccv")) || old.method!=2)
    throw std::runtime_error("expected unmarked archive vocabulary");
  std::vector<Doc> docs;
  for (size_t split=0; split<std::size(splits); ++split) {
    const auto base = (root/"mingram"/splits[split]).string();
    const auto ids = read(base+".ids.u16");
    std::ifstream index(base+".tsv");
    size_t start, length, size, prompt, cursor=0;
    std::string line, source, modality;
    while (std::getline(index,line)) {
      std::istringstream row(line);
      if (!(row>>start>>length>>size>>prompt>>source>>modality) || start!=cursor ||
          length>ids.size()/2-cursor || prompt>length)
        throw std::runtime_error("archive index mismatch at "+std::to_string(cursor));
      const auto s = std::find(std::begin(sources),std::end(sources),source);
      if (s==std::end(sources)) throw std::runtime_error("unknown source "+source);
      Doc doc{{},split,size_t(s-sources),length,0,modality};
      doc.wire.reserve(size);
      for (size_t j=0; j<length; ++j) {
        U16 id = load_le16(ids.data()+2*(cursor++));
        if (id>=old.size) throw std::runtime_error("unknown archive id");
        const Bytes w = old.word(id);
        doc.wire.insert(doc.wire.end(),w.begin(),w.end());
        if (j+1==prompt) doc.prompt_bytes=doc.wire.size();
      }
      if (doc.wire.size()!=size) throw std::runtime_error("wire length mismatch");
      docs.push_back(std::move(doc));
    }
    if (2*cursor!=ids.size()) throw std::runtime_error("incomplete index for "+base);
  }
  return docs;
}

struct Count {
  U64 docs=0, bytes=0, archived_ids=0, ids=0, role_bytes[9]{}, role_ids[9]{};
  U64 wire_exact=0, forest_exact=0, canonical=0, strict=0, scope_differences=0;
  U64 first_values=0, first_exact=0, prompts=0, prompt_exact=0;
  U64 structural_compounds=0, value_compounds=0;
  std::vector<U16> roles;

  void observe(const Doc& doc, const Vocab& v, const Forest& f) {
    auto [t,h] = encode_to_ids_with_scopes(doc.wire,v);
    ++docs;
    bytes+=doc.wire.size();
    archived_ids+=doc.archived_ids;
    ids+=t.size();
    IDTransducer stream(&v);
    stream.push_spans(t,[&](size_t first,size_t n,U16 key,U64,bool) {
      for(size_t i=first;i<first+n;++i) scope_differences+=key!=h[i];
    });
    Forest output=std::move(stream).finish();
    wire_exact+=output.wire==doc.wire && output.replay_leaves()==doc.wire;
    forest_exact+=output==f;
    strict+=output.is_strict_valid();
    auto prefix=[&](size_t n) {
      const auto [p,q]=encode_to_ids_with_scopes(Bytes(doc.wire).first(n),v);
      const auto restored=detokenize_ids(p,v);
      return p.size()<=t.size() && std::equal(p.begin(),p.end(),t.begin()) &&
             std::equal(q.begin(),q.end(),h.begin()) && restored.wire.size()==n &&
             std::equal(restored.wire.begin(),restored.wire.end(),doc.wire.begin());
    };
    if (doc.prompt_bytes) { ++prompts; prompt_exact+=prefix(doc.prompt_bytes); }
    roles.resize(v.size);
    bool first=true;
    auto spelled=spell_roles(output.wire,output.spans,v,
      [&](const Span& s){return is_text_u8_enclosure(output,s.owner);},
      [&](const Span& s,size_t,size_t,auto piece) {
        if (!spelling_span(s)) return;
        if (s.kind==SPAN_VALUES && first) {
          first=false;
          ++first_values;
          first_exact+=prefix(s.wire_lo);
        }
        role_bytes[s.kind]+=s.wire_hi-s.wire_lo;
        role_ids[s.kind]+=piece.size();
        for (U16 id : piece) {
          roles[id]|=U16(1u<<s.kind);
          if (id>=256) ++(s.kind==SPAN_VALUES ? value_compounds : structural_compounds);
        }
      });
    canonical+=spelled==t;
  }

  void print(std::ostream& out) const {
    size_t used=0, structural=0, shared=0;
    constexpr U16 val=1u<<SPAN_VALUES;
    for (size_t i=0; i<roles.size(); ++i) {
      used+=roles[i]!=0;
      structural+=i>=256 && (roles[i]&~val);
      shared+=i>=256 && (roles[i]&~val) && (roles[i]&val);
    }
    for (U64 n : {docs,bytes,archived_ids,ids,wire_exact,forest_exact,strict,canonical,
                  scope_differences,first_values,first_exact,prompts,prompt_exact})
      out<<'\t'<<n;
    for (unsigned k=SPAN_HEADER; k<=SPAN_CLOSE; ++k) out<<'\t'<<role_bytes[k]<<'\t'<<role_ids[k];
    out<<'\t'<<structural_compounds<<'\t'<<value_compounds<<'\t'<<used
       <<'\t'<<structural<<'\t'<<shared<<'\n';
  }
};

void measure(const std::vector<Doc>& docs, Bytes ccv, const std::string& name,
             const fs::path& output, std::ofstream& report, std::ofstream& usage) {
  Vocab v;
  if (!v.load_ccv1(ccv)) throw std::runtime_error("invalid output book");
  std::ofstream book(output/(name+".ccv"),std::ios::binary);
  book.exceptions(std::ios::badbit|std::ios::failbit);
  book.write(reinterpret_cast<const char*>(ccv.data()),ccv.size());
  std::map<std::pair<size_t,std::string>,std::vector<const Doc*>> groups;
  for (const auto& d : docs) groups[{d.split,d.modality}].push_back(&d);
  std::vector<Count> counts(groups.size());
  std::vector<const std::vector<const Doc*>*> partitions;
  for(const auto& [key,group]:groups) partitions.push_back(&group);
  tiles::Requests(std::min(groups.size(),tiles::hardware().workers)).map(groups.size(),[&](size_t i) {
    for (const Doc* d : *partitions[i]) counts[i].observe(*d,v,detokenize(d->wire));
  });
  size_t index=0;
  for (const auto& [group,records] : groups) {
    report<<name<<'\t'<<v.size<<'\t'<<splits[group.first]<<'\t'<<group.second;
    counts[index++].print(report);
  }
  // Type counts must be unions. A piece may belong to several modalities,
  // several grammar roles, and both training and validation splits.
  for (bool validation : {false,true}) {
    std::vector<U16> roles(v.size), modalities(v.size);
    std::map<std::string,unsigned> by_name;
    index=0;
    for (const auto& [group,records] : groups) {
      const auto& row=counts[index++].roles;
      if (validation && group.first%2==0) continue;
      const auto m=by_name.try_emplace(group.second,by_name.size()).first->second;
      for (U32 id=0; id<v.size; ++id) {
        roles[id]|=row[id];
        if (row[id]) modalities[id]|=U16(1u<<m);
      }
    }
    constexpr U16 values=1u<<SPAN_VALUES;
    size_t used=0, structure=0, value=0, shared=0, multiple=0, all=0;
    for (U32 id=0; id<v.size; ++id) {
      used+=roles[id]!=0;
      if (id<256) continue;
      structure+=(roles[id]&~values)!=0;
      value+=(roles[id]&values)!=0;
      shared+=(roles[id]&~values) && (roles[id]&values);
      const unsigned present=std::popcount(modalities[id]);
      multiple+=present>=2;
      all+=present==by_name.size();
    }
    usage<<name<<'\t'<<(validation ? "validation" : "all")<<'\t'<<v.size<<'\t'<<used<<'\t'
         <<structure<<'\t'<<value<<'\t'<<shared<<'\t'<<multiple<<'\t'<<all<<'\n';
  }
  report.flush();
  std::cerr<<"replayed "<<name<<" on "<<docs.size()<<" documents\n";
}
} // namespace

int main(int argc,char** argv) {
  if (argc!=3) { std::cerr<<"usage: clodtok_replay ARCHIVE OUTPUT\n"; return 2; }
  const auto docs=recover(argv[1]);
  const fs::path output=argv[2];
  fs::create_directories(output);
  std::ofstream report(output/"replay.tsv"), issue(output/"fit.tsv");
  std::ofstream usage(output/"usage.tsv");
  for (auto* out : {&report,&issue,&usage}) out->exceptions(std::ios::badbit|std::ios::failbit);
  report<<"book\tvocab\tsplit\tmodality\tdocuments\twire_bytes\tarchived_ids\tids"
          "\twire_exact\tforest_exact\tstrict\tretokenized_exact\tscope_differences"
          "\tfirst_values\tfirst_prefix_exact\tprompts\tprompt_prefix_exact"
          "\theader_bytes\theader_ids\tmeta_bytes\tmeta_ids\tsupport_bytes\tsupport_ids"
          "\tvalue_bytes\tvalue_ids\tclose_bytes\tclose_ids\tstructure_compounds"
          "\tvalue_compounds\tused_rows\tstructure_compound_types\tshared_compound_types\n";
  usage<<"book\tsubset\tvocab\tused_rows\tstructure_compound_types\tvalue_compound_types\tshared_compound_types"
         "\tmultimodal_compound_types\tfive_modality_compound_types\n";
  issue<<"book\tseed_size\tsource\tdocuments\twire_bytes\tatoms\tids\n";
  std::vector<clodtok::Source> input(std::size(sources),{1.,{}});
  for (const Doc& doc : docs) {
    auto& train=input[doc.source].documents;
    if (!doc.split && train.size()<256) train.emplace_back(doc.wire);
  }
  for (U32 size : {768u,2048u}) for (U8 m : {3,2}) {
    const std::string name=(m==3 ? "clodtok-" : "mingram-")+std::to_string(size);
    auto r=clodtok::fit(input,{m,size,12,1.15,2,1e-30,2,8,1u<<20});
    for (size_t i=0; i<r.sources.size(); ++i) {
      const auto& s=r.sources[i];
      issue<<name<<'\t'<<r.seed_size<<'\t'<<sources[i]<<'\t'<<s.documents<<'\t'
           <<s.wire_bytes<<'\t'<<s.atoms<<'\t'<<s.tokens<<'\n';
    }
    issue.flush();
    measure(docs,r.ccv,name,output,report,usage);
    if (m==2) {
      r.ccv[4]=1;
      measure(docs,r.ccv,"mingram-last-"+std::to_string(size),output,report,usage);
    }
  }
}
