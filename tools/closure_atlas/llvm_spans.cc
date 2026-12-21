// This is a source parser. An ordinary LLVM assembly dump and an explicit
// table of boundaries are its two outputs. The wire layer never links LLVM.
#include <llvm/IR/AssemblyAnnotationWriter.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/Support/FormattedStream.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/raw_ostream.h>
#include <algorithm>
#include <map>
#include <queue>
#include <set>
#include <vector>

using namespace llvm;
using Index = size_t;
struct Node {
  uint64_t first;
  StringRef role;
  std::set<Index> required;
};

struct Capture final : AssemblyAnnotationWriter {
  std::vector<Node> nodes{{0,"module",{}}};
  std::map<const Instruction*,Index> ids;
  Index function=0,block=0;

  Index start(uint64_t offset,StringRef role,Index parent) {
    // LLVM may print an implicit entry label with no bytes. Give the
    // immediately following instruction ownership of that same interval.
    if (offset==nodes.back().first) return nodes.size()-1;
    nodes.push_back({offset,role,{parent}});
    return nodes.size()-1;
  }
  void emitFunctionAnnot(const Function*,formatted_raw_ostream& out) override {
    function=start(out.tell(),"function",0);
  }
  void emitBasicBlockStartAnnot(const BasicBlock*,formatted_raw_ostream& out) override {
    block=start(out.tell(),"block",function);
  }
  void emitInstructionAnnot(const Instruction* op,formatted_raw_ostream& out) override {
    const Index id=start(out.tell(),"instruction",block);
    if (id==block) nodes[id].role="block-entry";
    ids.emplace(op,id);
  }

  bool publish(uint64_t stop,raw_ostream& output) {
    // PHI names are bindings at block entry. Their incoming edge operands
    // remain explicit references in the text, including loop backedges.
    size_t late=0;
    for (auto [op,user]:ids) {
      for (const Use& input:op->operands()) {
        const auto* producer=dyn_cast<Instruction>(input.get());
        if (!producer) continue;
        if (isa<PHINode>(op)) { ++late; continue; }
        const Index source=ids.at(producer);
        if (source!=user) nodes[user].required.insert(source);
      }
    }
    std::vector<Index> degree,rank(nodes.size());
    std::vector<std::vector<Index>> children(nodes.size());
    std::priority_queue<Index,std::vector<Index>,std::greater<>> ready;
    size_t edges=0;
    for (Index i=0;i<nodes.size();++i) {
      degree.push_back(nodes[i].required.size());
      edges+=degree.back();
      if (!degree.back()) ready.push(i);
      for (auto j:nodes[i].required) children[j].push_back(i);
    }
    Index emitted=0;
    while (!ready.empty()) {
      const Index i=ready.top();
      ready.pop();
      rank[i]=emitted++;
      output<<nodes[i].role<<"\t"<<nodes[i].first<<"\t"
            <<(i+1<nodes.size() ? nodes[i+1].first : stop);
      std::vector<Index> parents;
      for (auto j:nodes[i].required) parents.push_back(rank[j]);
      std::sort(parents.begin(),parents.end());
      for (auto j:parents) output<<"\t"<<j;
      output<<"\n";
      for (auto j:children[i]) if (!--degree[j]) ready.push(j);
    }
    errs()<<stop<<" bytes, "<<ids.size()<<" instructions, "<<emitted
          <<" spans, "<<edges<<" prerequisites, "<<late<<" PHI references\n";
    return emitted==nodes.size();
  }
};

int main(int argc,char** argv) {
  if (argc!=4) { errs()<<"llvm-spans module.bc dump.ll spans.tsv\n"; return 2; }
  LLVMContext context;
  SMDiagnostic diagnostic;
  auto mod=parseIRFile(argv[1],diagnostic,context);
  if (!mod) { diagnostic.print(argv[0],errs()); return 1; }
  std::error_code ec;
  raw_fd_ostream source(argv[2],ec);
  if (ec) { errs()<<ec.message()<<"\n"; return 1; }
  raw_fd_ostream spans(argv[3],ec);
  if (ec) { errs()<<ec.message()<<"\n"; return 1; }
  Capture capture;
  mod->print(source,&capture);
  if (!capture.publish(source.tell(),spans)) {
    errs()<<"unresolved cycle in declared byte dependencies\n";
    return 1;
  }
  source.close();
  spans.close();
  return source.has_error() || spans.has_error();
}
