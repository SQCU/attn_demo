// Read IR or bitcode. Recognize only this project's deliberately visible ABI.
// No execution, JIT, or source-side layout is needed to recover the bytes.
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

static int fail(StringRef message) {
    errs() << message << "\n";
    return 2;
}

int main(int argc, char **argv) {
    if (argc != 2) return fail("usage: recover machine.bc > program.bin");
    LLVMContext context;
    SMDiagnostic diag;
    auto m = parseIRFile(argv[1], diag, context);
    if (!m) {
        diag.print("recover", errs());
        return 2;
    }
    if (verifyModule(*m, &errs())) return 2;
    auto *blob = m->getNamedGlobal("enclosure_bytecode");
    auto *size = m->getNamedGlobal("enclosure_size");
    auto *entry = m->getFunction("main");
    if (!blob || !blob->hasInitializer() || !blob->isConstant() || !entry ||
        !size || !size->hasInitializer() || !size->isConstant())
        return fail("missing the public interpreter ABI");
    auto *arr = dyn_cast<ConstantDataArray>(blob->getInitializer());
    auto *n = dyn_cast<ConstantInt>(size->getInitializer());
    if (!arr || !arr->isString() || !n || n->getBitWidth() != 64 ||
        arr->getNumElements() != n->getZExtValue())
        return fail("invalid bytecode constant or size");
    StringRef bytes = arr->getAsString();
    StringRef tag = bytes.take_front(4);
    if (tag != "IN01" && tag != "EX01" && tag != "PC01") return fail("unrecognized bytecode");
    auto *vm = m->getFunction(tag == "PC01" ? "interpret_score" :
                              tag == "IN01" ? "interpret_implicit" : "interpret_explicit");
    if (!vm || vm->isDeclaration() || vm->arg_size() != 2)
        return fail("wrong interpreter for this array");
    bool called = false;
    for (auto &i : instructions(entry)) {
        auto *c = dyn_cast<CallBase>(&i);
        if (c && c->getCalledFunction() == vm && c->arg_size() == 2 &&
            getUnderlyingObject(c->getArgOperand(0)) == blob)
            called = true;
    }
    if (!called) return fail("no direct call from main with the array");
    DominatorTree tree(*vm);
    LoopInfo loops(tree);
    unsigned dispatch = 0, reads = 0;
    for (auto &i : instructions(vm)) {
        if (!loops.getLoopFor(i.getParent())) continue;
        if (auto *s = dyn_cast<SwitchInst>(&i))
            dispatch += s->getNumCases() >= 3;
        if (auto *l = dyn_cast<LoadInst>(&i))
            reads += getUnderlyingObject(l->getPointerOperand()) == vm->getArg(0);
    }
    if (!dispatch || !reads) return fail("missing loop dispatch or bytecode loads");
    errs() << vm->getName() << " | loop switches " << dispatch
           << " | loop loads from code " << reads << " | bytes " << bytes.size() << "\n";
    outs().write(bytes.data(), bytes.size());
    return 0;
}
