// Real LLVM-21 IR Closure-Stripper Pass & In-Process ORC LLJIT (_cca_llvm).
//
// Two real compiler primitives in one zero-subprocess native module:
//   1. In-process LLVM-21 -O3 PassBuilder + ORC LLJIT for IR_for_lower CPU kernels
//      (eliminates opt/llc/clang subprocesses from lower_cpu.py).
//   2. Format-blind LLVM-IR Closure-Stripper Pass: instruments arbitrary upstream
//      encoder/decoder LLVM bitcode/IR (function enter/leave call-stack enclosures
//      + byte-cursor hooks) and JIT-executes it to yank exact contiguous causal
//      ByteSpan DAGs [(lo, hi, parent, tag)] with zero hand-written format parsers.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <llvm/AsmParser/Parser.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitstream/BitstreamReader.h>
#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/ExecutionEngine/Orc/ThreadSafeModule.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Support/Endian.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/TargetSelect.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace py = pybind11;
using namespace llvm;

namespace {

static constexpr uint32_t kRootParent = UINT32_MAX;

uint32_t fnv_tag4(std::string_view name) {
  uint32_t h = 2166136261u;
  for (unsigned char c : name) h = (h ^ c) * 16777619u;
  return h;
}

void ensure_llvm_init() {
  static bool done = [] {
    InitializeNativeTarget();
    InitializeNativeTargetAsmPrinter();
    InitializeNativeTargetAsmParser();
    return true;
  }();
  (void)done;
}

// ---------------------------------------------------------------------------
// 1. Runtime Call-Stack Enclosure Collector (Called Directly by JITted IR)
// ---------------------------------------------------------------------------

struct FrameSlot {
  uint32_t func_id = 0;
  int32_t  span_id = -1;
};

struct RawSpan {
  uint64_t lo;
  uint64_t hi;
  uint32_t parent;
  uint32_t tag;
};

struct TraceState {
  std::vector<FrameSlot> stack;
  std::vector<RawSpan>   spans;
  std::vector<std::string> func_names;
  uint64_t cursor  = 0;
  uint64_t max_len = UINT64_MAX;
  bool     active  = false;

  void reset(const std::vector<std::string>& names, uint64_t limit = UINT64_MAX) {
    stack.clear();
    spans.clear();
    func_names = names;
    cursor = 0;
    max_len = limit;
    active = true;
  }

  void rewind() {
    if (!active) return;
    spans.clear();
    for (auto& f : stack) f.span_id = -1;
    cursor = 0;
  }

  void enter(uint32_t fid) {
    if (!active) return;
    stack.push_back({fid, -1});
  }

  void leave(uint32_t) {
    if (!active || stack.empty()) return;
    stack.pop_back();
  }

  void mark(uint64_t new_pos) {
    if (!active) return;
    if (new_pos > max_len) new_pos = max_len;
    if (new_pos <= cursor) return;
    uint32_t fid = stack.empty() ? 0 : stack.back().func_id;
    uint32_t tag = (fid < func_names.size()) ? fnv_tag4(func_names[fid]) : fid;

    if (!stack.empty() && stack.back().span_id >= 0 &&
        size_t(stack.back().span_id) + 1 == spans.size()) {
      spans.back().hi = new_pos;
      cursor = new_pos;
      return;
    }

    uint32_t par = kRootParent;
    for (int i = int(stack.size()) - 2; i >= 0; --i) {
      if (stack[size_t(i)].span_id >= 0) {
        par = uint32_t(stack[size_t(i)].span_id);
        break;
      }
    }
    // Pure algebraic coalescing: consecutive emissions with identical (parent, tag)
    // belong to the same closure scope (eliminates 1-byte refill fragmentation).
    if (!spans.empty() && spans.back().parent == par && spans.back().tag == tag) {
      spans.back().hi = new_pos;
      if (!stack.empty()) stack.back().span_id = int32_t(spans.size()) - 1;
      cursor = new_pos;
      return;
    }
    const int32_t idx = int32_t(spans.size());
    spans.push_back({cursor, new_pos, par, tag});
    if (!stack.empty()) stack.back().span_id = idx;
    cursor = new_pos;
  }

  void finalize(uint64_t total_len) {
    active = false;
    if (total_len > cursor) {
      uint32_t par = spans.empty() ? kRootParent : uint32_t(0);
      spans.push_back({cursor, total_len, par, 0x4C494154u}); // 'TAIL'
      cursor = total_len;
    }
  }
};

static TraceState g_trace;

extern "C" {
void __cca_enter(uint32_t fid)  { g_trace.enter(fid); }
void __cca_leave(uint32_t fid)  { g_trace.leave(fid); }
void __cca_mark(uint64_t pos)   { g_trace.mark(pos); }
void __cca_advance(uint64_t n)  { g_trace.mark(g_trace.cursor + n); }
void __cca_rewind()             { g_trace.rewind(); }
}

// ---------------------------------------------------------------------------
// 2. LLVM-21 -O3 Optimizer + Format-Blind ClosureStripperPass + ORC LLJIT
// ---------------------------------------------------------------------------

void run_o3(Module& M) {
  LoopAnalysisManager LAM;
  FunctionAnalysisManager FAM;
  CGSCCAnalysisManager CGAM;
  ModuleAnalysisManager MAM;
  PassBuilder PB;
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
  ModulePassManager MPM = PB.buildPerModuleDefaultPipeline(OptimizationLevel::O3);
  MPM.run(M, MAM);
}

// Format-blind LLVM IR pass: inserts __cca_enter / __cca_leave around every
// defined function, and optionally instruments byte-cursor advance calls.
std::vector<std::string> instrument_module_closures(
    Module& M,
    const std::vector<std::string>& cursor_fn_substrings,
    const std::vector<std::string>& skip_fn_substrings) {
  auto& Ctx = M.getContext();
  Type* VoidTy = Type::getVoidTy(Ctx);
  Type* I32Ty  = Type::getInt32Ty(Ctx);
  Type* I64Ty  = Type::getInt64Ty(Ctx);

  FunctionCallee EnterFn = M.getOrInsertFunction("__cca_enter", FunctionType::get(VoidTy, {I32Ty}, false));
  FunctionCallee LeaveFn = M.getOrInsertFunction("__cca_leave", FunctionType::get(VoidTy, {I32Ty}, false));
  FunctionCallee AdvFn   = M.getOrInsertFunction("__cca_advance", FunctionType::get(VoidTy, {I64Ty}, false));
  FunctionCallee RewFn   = M.getOrInsertFunction("__cca_rewind", FunctionType::get(VoidTy, {}, false));

  auto matches_any = [](StringRef s, const std::vector<std::string>& subs) {
    for (const auto& k : subs) if (!k.empty() && s.contains(k)) return true;
    return false;
  };

  std::vector<std::string> names{"<root>"};
  // Normalize thread-local globals so ORC LLJIT materializes cleanly without emutls.
  for (GlobalVariable& GV : M.globals()) {
    if (GV.isThreadLocal()) GV.setThreadLocalMode(GlobalValue::NotThreadLocal);
  }
  for (Function& F : M) {
    if (F.isDeclaration()) continue;
    StringRef fname = F.getName();
    if (fname.starts_with("__cca_") || matches_any(fname, skip_fn_substrings)) continue;

    if (fname.contains("rewind")) {
      IRBuilder<> B(&*F.getEntryBlock().getFirstInsertionPt());
      B.CreateCall(RewFn, {});
      continue;
    }

    // If this is a cursor-advancing helper (e.g., get8 / getn / skip), instrument its
    // byte-count advance directly instead of pushing a noisy leaf frame.
    if (matches_any(fname, cursor_fn_substrings)) {
      IRBuilder<> B(&*F.getEntryBlock().getFirstInsertionPt());
      Value* delta = ConstantInt::get(I64Ty, 1);
      for (Argument& A : F.args()) {
        if (A.getType()->isIntegerTy()) {
          delta = B.CreateZExtOrTrunc(&A, I64Ty);
          break;
        }
      }
      B.CreateCall(AdvFn, {delta});
      continue;
    }

    const uint32_t fid = uint32_t(names.size());
    names.push_back(fname.str());
    Value* FidVal = ConstantInt::get(I32Ty, fid);

    // Entry instrumentation
    IRBuilder<> EB(&*F.getEntryBlock().getFirstInsertionPt());
    EB.CreateCall(EnterFn, {FidVal});

    // Exit instrumentation before every ReturnInst
    for (BasicBlock& BB : F) {
      if (auto* RI = dyn_cast<ReturnInst>(BB.getTerminator())) {
        IRBuilder<> RB(RI);
        RB.CreateCall(LeaveFn, {FidVal});
      }
    }
  }
  return names;
}

struct JitHandle {
  std::unique_ptr<orc::LLJIT> jit;
  std::vector<std::string> func_names;

  uint64_t lookup(const std::string& sym) {
    auto addr = jit->lookup(sym);
    if (!addr) {
      std::string msg = toString(addr.takeError());
      throw std::runtime_error("LLJIT lookup failed for " + sym + ": " + msg);
    }
    return addr->getValue();
  }
};

std::shared_ptr<JitHandle> compile_to_jit(
    std::unique_ptr<LLVMContext> ctx,
    std::unique_ptr<Module> mod,
    bool do_o3,
    bool do_instrument,
    const std::vector<std::string>& cursor_subs,
    const std::vector<std::string>& skip_subs) {
  ensure_llvm_init();
  std::vector<std::string> names;
  if (do_instrument) names = instrument_module_closures(*mod, cursor_subs, skip_subs);
  if (do_o3) run_o3(*mod);

  auto jit_exp = orc::LLJITBuilder().create();
  if (!jit_exp) throw std::runtime_error("LLJITBuilder failed: " + toString(jit_exp.takeError()));
  auto jit = std::move(*jit_exp);

  // Expose host process symbols (libc, libav*, libjpeg, libmp3lame) + __cca_* hooks directly to JIT!
  auto gen = orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(
      jit->getDataLayout().getGlobalPrefix());
  if (!gen) throw std::runtime_error("DynamicLibrarySearchGenerator failed: " + toString(gen.takeError()));
  jit->getMainJITDylib().addGenerator(std::move(*gen));

  orc::SymbolMap hooks;
  auto& ES = jit->getExecutionSession();
  auto mangle = [&](const char* s) {
    return jit->getDataLayout().getGlobalPrefix() ? ES.intern(std::string("_") + s) : ES.intern(s);
  };
  hooks[mangle("__cca_enter")]   = {orc::ExecutorAddr::fromPtr(&__cca_enter),   JITSymbolFlags::Exported};
  hooks[mangle("__cca_leave")]   = {orc::ExecutorAddr::fromPtr(&__cca_leave),   JITSymbolFlags::Exported};
  hooks[mangle("__cca_mark")]    = {orc::ExecutorAddr::fromPtr(&__cca_mark),    JITSymbolFlags::Exported};
  hooks[mangle("__cca_advance")] = {orc::ExecutorAddr::fromPtr(&__cca_advance), JITSymbolFlags::Exported};
  hooks[mangle("__cca_rewind")]  = {orc::ExecutorAddr::fromPtr(&__cca_rewind),  JITSymbolFlags::Exported};
  if (auto err = jit->getMainJITDylib().define(orc::absoluteSymbols(std::move(hooks))))
    throw std::runtime_error("define hooks failed: " + toString(std::move(err)));

  if (auto err = jit->addIRModule(orc::ThreadSafeModule(std::move(mod), std::move(ctx))))
    throw std::runtime_error("addIRModule failed: " + toString(std::move(err)));

  auto h = std::make_shared<JitHandle>();
  h->jit = std::move(jit);
  h->func_names = std::move(names);
  return h;
}

// ---------------------------------------------------------------------------
// 3. Static LLVM Bitcode Structural Closure Extractor (llvm::BitstreamCursor)
// ---------------------------------------------------------------------------

std::vector<std::tuple<uint64_t, uint64_t, uint32_t, uint32_t>> strip_llvm_bc_bytes(
    const uint8_t* ptr, size_t len) {
  std::vector<std::tuple<uint64_t, uint64_t, uint32_t, uint32_t>> out;
  if (len < 4) throw std::runtime_error("expected LLVM bitcode");
  StringRef bytes(reinterpret_cast<const char*>(ptr), len);
  size_t base = 0, blen = len;
  if (blen >= 20 && support::endian::read32le(bytes.data()) == 0x0b17c0de) {
    base = support::endian::read32le(bytes.data() + 8);
    blen = support::endian::read32le(bytes.data() + 12);
    if (base < 20 || base > len || blen > len - base) throw std::runtime_error("invalid bitcode wrapper");
  }
  if (blen < 4) throw std::runtime_error("expected LLVM bitcode");
  BitstreamCursor cursor(bytes.substr(base, blen));
  auto magic = cursor.Read(32);
  if (!magic || *magic != 0xdec04342) throw std::runtime_error("expected LLVM bitcode");

  struct Blk { unsigned id; uint32_t par; uint64_t end; };
  std::optional<BitstreamBlockInfo> info;
  std::vector<Blk> stk{{0, 0, blen}};
  size_t first = base + 4;
  out.emplace_back(0, first, kRootParent, fnv_tag4("BC_HDR"));

  auto emit = [&](uint64_t stop, uint32_t par, uint32_t tag) -> uint32_t {
    if (stop <= first) return par;
    uint32_t id = uint32_t(out.size());
    out.emplace_back(first, stop, par, tag);
    first = stop;
    return id;
  };

  while (!cursor.AtEndOfStream()) {
    size_t boundary = base + (cursor.GetCurrentBitNo() + 7) / 8;
    auto entry = cursor.advance(BitstreamCursor::AF_DontAutoprocessAbbrevs);
    if (!entry) throw std::runtime_error("malformed bitcode: " + toString(entry.takeError()));
    if (entry->Kind == BitstreamEntry::Record) {
      if (entry->ID == bitc::DEFINE_ABBREV) {
        if (auto e = cursor.ReadAbbrevRecord()) throw std::runtime_error(toString(std::move(e)));
      } else {
        auto s = cursor.skipRecord(entry->ID);
        if (!s) throw std::runtime_error(toString(s.takeError()));
      }
    } else if (entry->Kind == BitstreamEntry::SubBlock) {
      stk.back().par = emit(boundary, stk.back().par, fnv_tag4("REC_" + std::to_string(stk.back().id)));
      uint32_t par = stk.back().par;
      if (entry->ID == bitc::BLOCKINFO_BLOCK_ID) {
        auto bi = cursor.ReadBlockInfoBlock();
        if (!bi || !*bi) throw std::runtime_error("bad BLOCKINFO");
        info = std::move(*bi);
        cursor.setBlockInfo(&*info);
        emit(base + cursor.getCurrentByteNo(), par, fnv_tag4("BLKINFO"));
      } else {
        unsigned words = 0;
        if (auto e = cursor.EnterSubBlock(entry->ID, &words)) throw std::runtime_error(toString(std::move(e)));
        auto at = cursor.getCurrentByteNo();
        uint32_t id = emit(base + at, par, fnv_tag4("BLK_" + std::to_string(entry->ID)));
        stk.push_back({entry->ID, id, at + 4ULL * words});
      }
    } else if (entry->Kind == BitstreamEntry::EndBlock && stk.size() > 1 &&
               cursor.getCurrentByteNo() == stk.back().end) {
      emit(base + cursor.getCurrentByteNo(), stk.back().par, fnv_tag4("REC_" + std::to_string(stk.back().id)));
      stk.pop_back();
    } else {
      throw std::runtime_error("malformed bitcode block nesting");
    }
  }
  if (stk.size() != 1) throw std::runtime_error("unterminated LLVM bitcode block");
  emit(base + blen, stk.back().par, fnv_tag4("BC_END"));
  if (first < len) emit(len, 0, fnv_tag4("BC_TAIL"));
  return out;
}

} // namespace

PYBIND11_MODULE(_cca_llvm, m) {
  py::class_<JitHandle, std::shared_ptr<JitHandle>>(m, "JitHandle")
      .def("symbol", &JitHandle::lookup)
      .def_readonly("func_names", &JitHandle::func_names);

  m.def("jit_compile_ir", [](const std::string& ir_text, bool opt_o3) {
    auto ctx = std::make_unique<LLVMContext>();
    SMDiagnostic diag;
    auto mod = parseAssemblyString(ir_text, diag, *ctx);
    if (!mod) throw std::runtime_error("LLVM IR parse failed: " + diag.getMessage().str());
    return compile_to_jit(std::move(ctx), std::move(mod), opt_o3, false, {}, {});
  }, py::arg("ir_text"), py::arg("opt_o3") = true);

  m.def("instrument_bitcode_jit", [](py::buffer bc_buf,
                                     const std::vector<std::string>& cursor_subs,
                                     const std::vector<std::string>& skip_subs,
                                     bool opt_o3) {
    auto b = bc_buf.request();
    auto mb = MemoryBuffer::getMemBufferCopy(
        StringRef(static_cast<const char*>(b.ptr), size_t(b.size * b.itemsize)));
    auto ctx = std::make_unique<LLVMContext>();
    auto mod_exp = parseBitcodeFile(mb->getMemBufferRef(), *ctx);
    if (!mod_exp) throw std::runtime_error("parseBitcodeFile failed: " + toString(mod_exp.takeError()));
    return compile_to_jit(std::move(ctx), std::move(*mod_exp), opt_o3, true, cursor_subs, skip_subs);
  }, py::arg("bc_bytes"), py::arg("cursor_subs") = std::vector<std::string>{},
     py::arg("skip_subs") = std::vector<std::string>{}, py::arg("opt_o3") = true);

  m.def("trace_begin", [](const std::shared_ptr<JitHandle>& h, uint64_t limit) {
    g_trace.reset(h->func_names, limit);
  }, py::arg("handle"), py::arg("limit") = UINT64_MAX);

  m.def("trace_mark", [](uint64_t pos) { g_trace.mark(pos); });

  m.def("trace_finish", [](uint64_t total_len) {
    g_trace.finalize(total_len);
    std::vector<std::tuple<uint64_t, uint64_t, uint32_t, uint32_t>> out;
    out.reserve(g_trace.spans.size());
    for (const auto& s : g_trace.spans) out.emplace_back(s.lo, s.hi, s.parent, s.tag);
    return out;
  });

  m.def("strip_llvm_bitcode", [](py::buffer bc_buf) {
    auto b = bc_buf.request();
    return strip_llvm_bc_bytes(static_cast<const uint8_t*>(b.ptr), size_t(b.size * b.itemsize));
  });
}
