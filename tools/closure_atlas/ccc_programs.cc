// Produce matched LLVM and native debugger observations of PC01. Vary the
// data of the existing interpreter. Do not run input LLVM or synthesize a
// stack from the opcode layout. All preparation precedes queue timing.
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/raw_ostream.h>
#include <array>
#include <cstdint>
#include <random>
#include <vector>

extern "C" int interpret_score(const uint8_t*,uint64_t,int32_t*,int8_t*,uint8_t*);
using namespace llvm;

int main(int argc,char** argv) {
  if (argc!=5) {
    errs()<<"usage: ccc_programs TEMPLATE.bc INDEX MODULE.bc HISTORY.stack\n";
    return 2;
  }
  ExitOnError take("score: ");
  auto src=take(errorOrToExpected(MemoryBuffer::getFile(argv[1])));
  LLVMContext ctx;
  auto m=take(parseBitcodeFile(src->getMemBufferRef(),ctx));
  auto* old=m->getNamedGlobal("enclosure_bytecode");
  auto* size=m->getNamedGlobal("enclosure_size");
  auto* literal=old ? dyn_cast<ConstantDataArray>(old->getInitializer()) : nullptr;
  if (!literal || !size) return 2;
  StringRef image=literal->getRawDataValues();
  if (image.size()<25 || image.take_front(4)!="PC01") return 2;

  unsigned index;
  if (StringRef(argv[2]).getAsInteger(10,index)) return 2;
  std::mt19937 rng(20261222u+index);
  const unsigned ticks=26000+rng()%5001;
  std::vector<uint8_t> code(image.begin(),image.begin()+25);
  for (unsigned i=0;i<4;++i) code[4+i]=uint8_t(ticks>>(8*i));
  code[12]=uint8_t(rng()%16);  // guest register
  code[18]=(rng()&1) ? 19 : 23;
  code[20]=uint8_t(rng()%4);
  code[23]=uint8_t(rng()&1);
  constexpr std::array<unsigned,16> limits={1,1,2,8,16,16,15,12,16,8,8,16,8,8,8,8};
  for (unsigned t=0;t<ticks;++t) {
    unsigned left=7+rng()%4;
    for (unsigned j=0;j<limits.size() && left;++j) {
      if (rng()%(limits.size()-j)>=left) continue;
      --left;
      for (unsigned i=0;i<4;++i) code.push_back(uint8_t(t>>(8*i)));
      code.push_back(uint8_t(j+16));
      auto v=1+rng()%limits[j];
      code.push_back(j==2 && v==2 ? 255 : uint8_t(v));
    }
  }

  auto* bytes=ConstantDataArray::get(ctx,ArrayRef<uint8_t>(code));
  auto* embedded=new GlobalVariable(*m,bytes->getType(),true,old->getLinkage(),bytes);
  embedded->copyAttributesFrom(old);
  embedded->takeName(old);
  old->replaceAllUsesWith(embedded);
  old->eraseFromParent();
  size->setInitializer(ConstantInt::get(size->getValueType(),code.size()));
  if (verifyModule(*m,&errs())) return 1;
  std::error_code ec;
  raw_fd_ostream bc(argv[3],ec,sys::fs::OF_None);
  if (ec) return 1;
  WriteBitcodeToFile(*m,bc);
  bc.close();
  if (bc.has_error()) return 1;

  // Three live 30-byte activations per dispatch in score.c. Register and
  // port buffers are required by the source ABI, outside the timed codec.
  std::vector<int32_t> registers(ticks*6);
  std::vector<int8_t> outputs(ticks*16);
  std::vector<uint8_t> frames(ticks*90);
  if (interpret_score(code.data(),code.size(),registers.data(),outputs.data(),frames.data()))
    return 1;
  raw_fd_ostream stack(argv[4],ec,sys::fs::OF_None);
  if (ec) return 1;
  stack.write(reinterpret_cast<const char*>(frames.data()),frames.size());
  stack.close();
  if (stack.has_error()) return 1;
  outs()<<ticks<<'\t'<<(code.size()-25)/6<<'\n';
}
