// The only reference oracle is Land's installed, unmodified ctok engine.
// Use the pre-rendered tiles to avoid mistaking literal angle brackets for
// metacharacters. The frame charge is recorded separately for each family.
#include "homestuck_counts.h"
#include <pybind11/pybind11.h>
#include <unordered_set>

namespace py = pybind11;
using namespace hs;

namespace {
// ctok 1.4.0 represents the four marks as U+FDD0, FDD1, FDD3 and FDD4.
// The byte stream below is measurement data, never fed into ctok.
Bytes expansion(py::handle token, Buffer& tmp) {
  if (PyBytes_Check(token.ptr())) return {
    reinterpret_cast<const U8*>(PyBytes_AS_STRING(token.ptr())),size_t(PyBytes_GET_SIZE(token.ptr()))};
  Py_ssize_t length;
  const auto* p=reinterpret_cast<const U8*>(PyUnicode_AsUTF8AndSize(token.ptr(),&length));
  if (!p) throw py::error_already_set();
  tmp.clear();
  for (Py_ssize_t i=0; i<length; ++i) {
    if (p[i]==0xef && i+2<length && p[i+1]==0xb7 && p[i+2]>=0x90 && p[i+2]<=0x94 && p[i+2]!=0x92) {
      tmp.push_back(kLandBow+p[i+2]-0x90-(p[i+2]>0x92));
      i+=2;
    } else tmp.push_back(p[i]);
  }
  return tmp;
}

void run(const std::string& version,const std::string& view,const std::string& input,const std::string& output) {
  const auto main=py::module_::import("ctok.main");
  const auto engine=py::module_::import("ctok.engine");
  const auto family=main.attr("_family")(version);
  const auto model=main.attr("_model")(family);
  const auto tile=engine.attr("tile");
  const auto label="ctok-"+version;
  const auto prefix=output+"/"+label+"-"+view;
  std::ofstream stats(prefix+".tsv");
  stats.exceptions(std::ios::badbit|std::ios::failbit);
  Counts::header(stats);
  Buffer tmp;
  if (view=="vocabulary") {
    const py::dict tokens=main.attr("_vocabulary")(family)["tokens"].cast<py::dict>();
    const auto parse=py::module_::import("ctok.notation").attr("parse_marked");
    Counts published, engine_words;
    for (const auto& [key,group] : tokens) {
      const bool fallback=py::str(key).cast<std::string>()=="bytes_fallback";
      for (auto item : group) {
        if (fallback) {
          // The public fallback keys are hex prefixes, without boundary marks.
          const auto raw=py::module_::import("builtins").attr("bytes").attr("fromhex")(item);
          published.add(expansion(raw,tmp));
        } else published.add(expansion(parse(item),tmp));
      }
    }
    for (auto w : model.attr("vocab")) engine_words.add(expansion(w,tmp));
    published.print(stats,label,view,"published");
    engine_words.print(stats,label,view,"engine");
    const auto api=py::module_::import("src.data.header").attr("clodtok");
    const auto data=api.attr("reference_dictionary")(version).cast<std::string>();
    std::ofstream(output+"/"+label+".ccv",std::ios::binary).write(data.data(),data.size());
    return;
  }
  const Buffer data=read(input+"/"+view+".nul");
  std::ofstream pieces(prefix+".bin",std::ios::binary);
  pieces.exceptions(std::ios::badbit|std::ios::failbit);
  Counts positions, seen;
  std::unordered_set<std::string> used;
  U64 fields_seen=0,normalized=0;
  const auto normalize=main.attr("normalize");
  fields(data,[&](Bytes input_text) {
    const py::str field(reinterpret_cast<const char*>(input_text.data()),input_text.size());
    const auto result=tile(field,model);
    for (auto word : result[py::int_(1)]) {
      const Bytes w=expansion(word,tmp);
      positions.add(w);
      const auto* raw=reinterpret_cast<const char*>(w.data());
      if (used.emplace(raw,w.size()).second) seen.add(w);
      if (w.empty() || w.size()>255) throw std::runtime_error("unexpected reference expansion");
      pieces.put(char(w.size()));
      pieces.write(raw,w.size());
    }
    pieces.put(0);
    ++fields_seen;
    normalized+=!normalize(field,version).equal(field);
  });
  positions.print(stats,label,view,"positions");
  seen.print(stats,label,view,"used");
  std::ofstream meta(prefix+".frame");
  meta<<label<<'\t'<<view<<'\t'<<fields_seen<<'\t'<<normalized<<'\t'
      <<model.attr("message_overhead").cast<int>()<<'\t'<<positions.n<<'\n';
}
}
PYBIND11_MODULE(_hs_reference, m) { m.def("run",&run); }
