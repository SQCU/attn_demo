// Parse the existing bitstream with LLVM. Give CCC a byte partition and
// lexical prerequisites, independent of IR printing or machine execution.
// c++ $(llvm-config --cxxflags) -std=c++17 llvm_bitcode_spans.cc \
//     $(llvm-config --ldflags --libs bitstreamreader support --system-libs)
#include <llvm/Bitstream/BitstreamReader.h>
#include <llvm/Support/Endian.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/raw_ostream.h>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace llvm;

struct Block {
  unsigned id;
  size_t parent;
  uint64_t end;
};

int main(int argc,char **argv) {
  if (argc!=2) { errs()<<"usage: llvm_bitcode_spans FILE.bc > FILE.tsv\n"; return 2; }
  ExitOnError take("LLVM bitcode: ");
  auto file=take(errorOrToExpected(MemoryBuffer::getFile(argv[1])));
  StringRef bytes=file->getBuffer();
  size_t base=0,length=bytes.size();
  if (length>=20 && support::endian::read32le(bytes.data())==0x0b17c0de) {
    base=support::endian::read32le(bytes.data()+8);
    length=support::endian::read32le(bytes.data()+12);
    if (base<20 || base>bytes.size() || length>bytes.size()-base) {
      errs()<<"invalid LLVM bitcode wrapper\n"; return 1;
    }
  }
  BitstreamCursor cursor(bytes.substr(base,length));
  if (length<4 || take(cursor.Read(32))!=0xdec04342) {
    errs()<<"expected LLVM bitcode\n"; return 1;
  }
  std::optional<BitstreamBlockInfo> info;
  std::optional<size_t> table;
  std::vector<Block> stack{{0,0,length}};
  size_t first=base+4,next=1;
  outs()<<"bitcode\t0\t"<<first<<'\n';
  auto emit=[&](StringRef role,size_t stop,size_t parent) {
    outs()<<role<<'\t'<<first<<'\t'<<stop;
    if (table && *table<parent) outs()<<'\t'<<*table;
    outs()<<'\t'<<parent;
    if (table && *table>parent) outs()<<'\t'<<*table;
    outs()<<'\n';
    first=stop;
    return next++;
  };
  auto records=[&](size_t stop) {
    auto &block=stack.back();
    if (stop>first)
      block.parent=emit("records-"+std::to_string(block.id),stop,block.parent);
  };
  while (!cursor.AtEndOfStream()) {
    // When two records share an octet the containing scope owns it. Block
    // bodies, unlike arbitrary records, always start at a word boundary.
    size_t boundary=base+(cursor.GetCurrentBitNo()+7)/8;
    auto entry=take(cursor.advance(BitstreamCursor::AF_DontAutoprocessAbbrevs));
    if (entry.Kind==BitstreamEntry::Record) {
      if (entry.ID==bitc::DEFINE_ABBREV) take(cursor.ReadAbbrevRecord());
      else take(cursor.skipRecord(entry.ID));
    } else if (entry.Kind==BitstreamEntry::SubBlock) {
      records(boundary);
      auto parent=stack.back().parent;
      if (entry.ID==bitc::BLOCKINFO_BLOCK_ID) {
        info=take(cursor.ReadBlockInfoBlock());
        if (!info) { errs()<<"invalid block info\n"; return 1; }
        cursor.setBlockInfo(&*info);
        table=emit("abbreviations",base+cursor.getCurrentByteNo(),parent);
      } else {
        unsigned words;
        take(cursor.EnterSubBlock(entry.ID,&words));
        auto at=cursor.getCurrentByteNo();
        auto id=emit("block-"+std::to_string(entry.ID),base+at,parent);
        stack.push_back({entry.ID,id,at+4ULL*words});
      }
    } else if (entry.Kind==BitstreamEntry::EndBlock && stack.size()>1 &&
               cursor.getCurrentByteNo()==stack.back().end) {
      records(base+cursor.getCurrentByteNo());
      stack.pop_back();
    } else {
      errs()<<"malformed bitstream at byte "<<boundary<<'\n'; return 1;
    }
  }
  if (stack.size()!=1) { errs()<<"incomplete bitstream\n"; return 1; }
  records(base+length);
  table.reset();
  if (first<bytes.size()) emit("wrapper-tail",bytes.size(),0);
}
