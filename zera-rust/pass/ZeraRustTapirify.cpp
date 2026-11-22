//===- ZeraRustTapirify.cpp - Lower zera-rs marker calls to Tapir ---------===//
//
// The `zera` Rust crate compiles parallel loops and reducers to calls to
// marker functions. This pass rewrites them into the IR that Zera's C++ front
// end (OpenCilk clang) produces, so Zera's existing lowering handles Rust code
// unchanged:
//
//   __zera_par_for(lo, hi, target, grain, body, env)
//       -> a canonical Tapir loop (syncregion/detach/reattach/sync) over
//          [lo, hi) whose body is `body(env, i)` inlined, with
//          !llvm.loop {tapir.loop.spawn.strategy=1, tapir.loop.target=target,
//          tapir.loop.grainsize=grain}
//   __zera_reducer_register(v, n, id, red)   -> llvm.reducer.register.i64
//   __zera_hyper_lookup(v, n, id, red)       -> llvm.hyper.lookup.i64
//   __zera_reducer_unregister(v)             -> llvm.reducer.unregister
//
// Inside loops that target a GPU, calls to `noreturn` functions (Rust panics,
// e.g. bounds-check failures) are replaced by llvm.trap, since Rust's panic
// machinery cannot run on the device.
//
//===----------------------------------------------------------------------===//

#include "llvm/IR/Constants.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/PassPlugin.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"

using namespace llvm;

namespace {

constexpr unsigned TapirTargetCuda = 2;
constexpr unsigned TapirTargetHip = 3;

void fail(const Twine &Msg) {
  report_fatal_error("zera-rust-tapirify: " + Msg);
}

/// Replace every call to the marker `Name` with a call to `NewFn`, passing
/// the same arguments.
bool replaceMarker(Module &M, StringRef Name, FunctionCallee NewFn) {
  Function *Marker = M.getFunction(Name);
  if (!Marker)
    return false;
  SmallVector<CallInst *, 8> Calls;
  for (User *U : Marker->users())
    if (auto *CI = dyn_cast<CallInst>(U); CI && CI->getCalledOperand() == Marker)
      Calls.push_back(CI);
    else
      fail("marker " + Name + " used other than as a direct call");
  for (CallInst *CI : Calls) {
    SmallVector<Value *, 4> Args(CI->args());
    auto *New = CallInst::Create(NewFn, Args, "", CI->getIterator());
    New->takeName(CI);
    New->setDebugLoc(CI->getDebugLoc());
    CI->replaceAllUsesWith(New);
    CI->eraseFromParent();
  }
  Marker->eraseFromParent();
  return true;
}

/// Get (creating if needed) the function's sync region, placed at the top of
/// the entry block as clang does.
Value *createSyncRegion(Function &F) {
  Module &M = *F.getParent();
  Function *SR = Intrinsic::getDeclaration(&M, Intrinsic::syncregion_start);
  IRBuilder<> B(&*F.getEntryBlock().getFirstInsertionPt());
  return B.CreateCall(SR, {}, "syncreg");
}

MDNode *makeLoopID(LLVMContext &Ctx, unsigned Target, unsigned Grain) {
  auto I32 = [&](unsigned V) {
    return ConstantAsMetadata::get(ConstantInt::get(Type::getInt32Ty(Ctx), V));
  };
  SmallVector<Metadata *, 5> Ops;
  Ops.push_back(nullptr); // self reference
  Ops.push_back(MDNode::get(Ctx, {MDString::get(Ctx, "llvm.loop.mustprogress")}));
  Ops.push_back(MDNode::get(
      Ctx, {MDString::get(Ctx, "tapir.loop.spawn.strategy"), I32(1)}));
  if (Target != 0)
    Ops.push_back(
        MDNode::get(Ctx, {MDString::get(Ctx, "tapir.loop.target"), I32(Target)}));
  if (Grain != 0)
    Ops.push_back(MDNode::get(
        Ctx, {MDString::get(Ctx, "tapir.loop.grainsize"), I32(Grain)}));
  Ops.push_back(
      MDNode::get(Ctx, {MDString::get(Ctx, "llvm.loop.unroll.disable")}));
  MDNode *ID = MDNode::getDistinct(Ctx, Ops);
  ID->replaceOperandWith(0, ID);
  return ID;
}

/// Makes Rust code callable from GPU loops: panics (calls to `noreturn`
/// functions, e.g. bounds-check failures) become `llvm.trap`. Defined callees
/// that can (transitively) panic are replaced, at GPU call sites only, by
/// clones in which panics trap; host code keeps the original functions.
class GpuPanicRewriter {
  Module &M;
  Function *Trap;
  DenseMap<Function *, Function *> Clones;   // original -> GPU clone
  DenseMap<Function *, bool> MayPanicMemo;
  SmallPtrSet<Function *, 16> InProgress;

  static bool isPanic(Function *F) {
    return F && F->doesNotReturn() && !F->isIntrinsic();
  }

  bool mayPanic(Function *F) {
    if (!F || F->isDeclaration())
      return false;
    if (auto It = MayPanicMemo.find(F); It != MayPanicMemo.end())
      return It->second;
    if (!InProgress.insert(F).second)
      return false; // recursion: decided by the outer query
    bool Result = false;
    for (Instruction &I : instructions(*F))
      if (auto *CB = dyn_cast<CallBase>(&I)) {
        Function *Callee = CB->getCalledFunction();
        if (isPanic(Callee) || mayPanic(Callee)) {
          Result = true;
          break;
        }
      }
    InProgress.erase(F);
    MayPanicMemo[F] = Result;
    return Result;
  }

  Function *gpuClone(Function *F) {
    if (auto It = Clones.find(F); It != Clones.end())
      return It->second;
    ValueToValueMapTy VMap;
    Function *C = CloneFunction(F, VMap);
    C->setName(F->getName() + ".zera_gpu");
    C->setLinkage(GlobalValue::InternalLinkage);
    Clones[F] = C;
    SmallVector<BasicBlock *, 16> Blocks;
    for (BasicBlock &BB : *C)
      Blocks.push_back(&BB);
    rewrite(Blocks);
    return C;
  }

public:
  explicit GpuPanicRewriter(Module &M)
      : M(M), Trap(Intrinsic::getDeclaration(&M, Intrinsic::trap)) {}

  void rewrite(ArrayRef<BasicBlock *> Blocks) {
    SmallVector<CallBase *, 8> Panics;
    SmallVector<std::pair<CallBase *, Function *>, 8> Redirects;
    for (BasicBlock *BB : Blocks)
      for (Instruction &I : *BB)
        if (auto *CB = dyn_cast<CallBase>(&I)) {
          Function *Callee = CB->getCalledFunction();
          if (isPanic(Callee))
            Panics.push_back(CB);
          else if (mayPanic(Callee))
            Redirects.push_back({CB, Callee});
        }
    for (auto [CB, Callee] : Redirects)
      CB->setCalledFunction(gpuClone(Callee));
    for (CallBase *CB : Panics) {
      if (!isa<CallInst>(CB))
        fail("invoke of a noreturn function in a GPU loop is not supported");
      auto *T = CallInst::Create(Trap, {}, "", CB->getIterator());
      T->setDebugLoc(CB->getDebugLoc());
      CB->eraseFromParent();
    }
  }
};

/// Rewrite one `__zera_par_for(lo, hi, target, grain, body, env)` call into a
/// canonical Tapir loop.
void lowerParFor(CallInst *CI) {
  Function &F = *CI->getFunction();
  Module &M = *F.getParent();
  LLVMContext &Ctx = M.getContext();
  Value *Lo = CI->getArgOperand(0), *Hi = CI->getArgOperand(1);
  auto *TargetC = dyn_cast<ConstantInt>(CI->getArgOperand(2));
  auto *GrainC = dyn_cast<ConstantInt>(CI->getArgOperand(3));
  auto *Body = dyn_cast<Function>(CI->getArgOperand(4)->stripPointerCasts());
  Value *Env = CI->getArgOperand(5);
  if (!TargetC)
    fail("par_for target must be a compile-time constant in " + F.getName());
  if (!Body)
    fail("par_for body must be a known function in " + F.getName());
  unsigned Target = TargetC->getZExtValue();
  // A run-time grain size is only a hint; fall back to OpenCilk's default.
  unsigned Grain = GrainC ? GrainC->getZExtValue() : 0;
  Type *IdxTy = Lo->getType();

  Value *SyncReg = createSyncRegion(F);

  // Pre -> [ph -> cond <-> inc] -> cleanup -> Post
  BasicBlock *Pre = CI->getParent();
  BasicBlock *Post = SplitBlock(Pre, CI->getIterator());
  Post->setName("pfor.end");
  BasicBlock *PH = BasicBlock::Create(Ctx, "pfor.ph", &F, Post);
  BasicBlock *Cond = BasicBlock::Create(Ctx, "pfor.cond", &F, Post);
  BasicBlock *BodyBB = BasicBlock::Create(Ctx, "pfor.body.entry", &F, Post);
  BasicBlock *Inc = BasicBlock::Create(Ctx, "pfor.inc", &F, Post);
  BasicBlock *Cleanup = BasicBlock::Create(Ctx, "pfor.cond.cleanup", &F, Post);
  BasicBlock *SyncCont = BasicBlock::Create(Ctx, "sync.continue", &F, Post);

  // Pre: skip the loop when lo >= hi.
  Pre->getTerminator()->eraseFromParent();
  IRBuilder<> B(Pre);
  B.SetCurrentDebugLocation(CI->getDebugLoc());
  Value *NonEmpty = B.CreateICmpULT(Lo, Hi, "pfor.nonempty");
  B.CreateCondBr(NonEmpty, PH, Post);

  B.SetInsertPoint(PH);
  Value *Trip = B.CreateSub(Hi, Lo, "pfor.trip");
  B.CreateBr(Cond);

  // Cond: canonical IV from 0, spawn the body.
  B.SetInsertPoint(Cond);
  PHINode *IV = B.CreatePHI(IdxTy, 2, "pfor.iv");
  IV->addIncoming(ConstantInt::get(IdxTy, 0), PH);
  B.Insert(DetachInst::Create(BodyBB, Inc, SyncReg));

  // Body: body(env, lo + iv); reattach.
  B.SetInsertPoint(BodyBB);
  Value *Idx = B.CreateAdd(Lo, IV, "pfor.idx", /*NUW=*/true);
  CallInst *BodyCall = B.CreateCall(Body->getFunctionType(), Body, {Env, Idx});
  B.Insert(ReattachInst::Create(Inc, SyncReg));

  // Inc: next IV, back edge with the Tapir loop metadata.
  B.SetInsertPoint(Inc);
  Value *Next = B.CreateAdd(IV, ConstantInt::get(IdxTy, 1), "pfor.iv.next",
                            /*NUW=*/true);
  IV->addIncoming(Next, Inc);
  Value *Done = B.CreateICmpEQ(Next, Trip, "pfor.done");
  BranchInst *Latch = B.CreateCondBr(Done, Cleanup, Cond);
  Latch->setMetadata(LLVMContext::MD_loop, makeLoopID(Ctx, Target, Grain));

  B.SetInsertPoint(Cleanup);
  B.Insert(SyncInst::Create(SyncCont, SyncReg));
  B.SetInsertPoint(SyncCont);
  B.CreateBr(Post);

  CI->eraseFromParent();

  // Inline the body into the detached task.
  InlineFunctionInfo IFI;
  BasicBlock *TaskEnd = Inc; // the task's blocks lie between BodyBB and Inc
  InlineResult R = InlineFunction(*BodyCall, IFI);
  if (!R.isSuccess())
    fail("could not inline par_for body " + Body->getName() + ": " +
         R.getFailureReason());

  if (Target == TapirTargetCuda || Target == TapirTargetHip) {
    // The task's blocks: everything reachable from BodyBB that does not pass
    // through the continuation.
    auto TaskBlocks = [&] {
      SmallVector<BasicBlock *, 16> Task, Work{BodyBB};
      SmallPtrSet<BasicBlock *, 16> Seen{BodyBB};
      while (!Work.empty()) {
        BasicBlock *BB = Work.pop_back_val();
        Task.push_back(BB);
        for (BasicBlock *S : successors(BB))
          if (S != TaskEnd && Seen.insert(S).second)
            Work.push_back(S);
      }
      return Task;
    };
    // Zera's CUDA lowering only recognizes reducer accesses and other
    // patterns inside the kernel body itself, and its C++ path relies on
    // clang having inlined the loop body. rustc may leave calls out of line
    // (e.g. when bounds-check panics make a closure look large), so inline
    // the body's callees here, skipping panics and recursive functions.
    constexpr unsigned MaxInlines = 4096;
    unsigned Inlined = 0;
    for (bool Changed = true; Changed && Inlined < MaxInlines;) {
      Changed = false;
      for (BasicBlock *BB : TaskBlocks())
        for (Instruction &I : *BB) {
          auto *CI = dyn_cast<CallInst>(&I);
          Function *Callee = CI ? CI->getCalledFunction() : nullptr;
          if (!Callee || Callee->isDeclaration() || Callee->isIntrinsic() ||
              Callee->doesNotReturn() || Callee == &F ||
              Callee->hasFnAttribute(Attribute::NoInline))
            continue;
          // Skip directly recursive functions.
          bool SelfRecursive = false;
          for (User *U : Callee->users())
            if (auto *UC = dyn_cast<CallBase>(U))
              SelfRecursive |= UC->getFunction() == Callee;
          if (SelfRecursive)
            continue;
          InlineFunctionInfo IFI;
          if (InlineFunction(*CI, IFI).isSuccess()) {
            ++Inlined;
            Changed = true;
            break; // block list changed; rescan
          }
        }
    }
    GpuPanicRewriter(M).rewrite(TaskBlocks());
    // Host-specific inline assembly (e.g. x86 `add`/`sbb` in field
    // arithmetic) cannot run on a GPU. Report it instead of letting the GPU
    // back end crash.
    // Empty asm statements with no outputs (optimization barriers such as
    // Plonky3's `branch_hint`) emit no instructions; drop them.
    SmallVector<CallBase *, 4> EmptyAsm;
    for (BasicBlock *BB : TaskBlocks())
      for (Instruction &I : *BB)
        if (auto *CB = dyn_cast<CallBase>(&I))
          if (auto *IA = dyn_cast<InlineAsm>(CB->getCalledOperand()))
            if (StringRef(IA->getAsmString()).trim().empty() &&
                CB->getType()->isVoidTy() && isa<CallInst>(CB))
              EmptyAsm.push_back(CB);
    for (CallBase *CB : EmptyAsm)
      CB->eraseFromParent();
    for (BasicBlock *BB : TaskBlocks())
      for (Instruction &I : *BB)
        if (auto *CB = dyn_cast<CallBase>(&I))
          if (auto *IA = dyn_cast<InlineAsm>(CB->getCalledOperand())) {
            std::string Asm = IA->getAsmString();
            for (char &Ch : Asm)
              if (Ch == '\n' || Ch == '\t')
                Ch = ' ';
            fail("GPU loop in " + F.getName() +
                 " contains host inline assembly \"" + Asm +
                 "\" (from an inlined library function). Give that code a "
                 "portable path under cfg(zera), e.g. "
                 "#[cfg(all(target_arch = \"x86_64\", not(zera)))].");
          }
    if (getenv("ZERA_DEBUG")) {
      errs() << "zera: GPU loop in " << F.getName() << ": inlined " << Inlined
             << " calls; remaining calls:\n";
      for (BasicBlock *BB : TaskBlocks())
        for (Instruction &I : *BB)
          if (auto *CB = dyn_cast<CallBase>(&I))
            if (Function *C = CB->getCalledFunction(); !C || !C->isIntrinsic())
              errs() << "    " << (C ? C->getName() : StringRef("<indirect>"))
                     << (C && C->isDeclaration() ? " (declaration)" : "") << "\n";
    }
  }
}

struct ZeraRustTapirify : PassInfoMixin<ZeraRustTapirify> {
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    LLVMContext &Ctx = M.getContext();
    Type *I64 = Type::getInt64Ty(Ctx);
    bool Changed = false;

    Changed |= replaceMarker(
        M, "__zera_reducer_register",
        Intrinsic::getDeclaration(&M, Intrinsic::reducer_register, {I64}));
    Changed |= replaceMarker(
        M, "__zera_hyper_lookup",
        Intrinsic::getDeclaration(&M, Intrinsic::hyper_lookup, {I64}));
    Changed |= replaceMarker(
        M, "__zera_reducer_unregister",
        Intrinsic::getDeclaration(&M, Intrinsic::reducer_unregister));

    if (Function *ParFor = M.getFunction("__zera_par_for")) {
      SmallVector<CallInst *, 8> Calls;
      for (User *U : ParFor->users())
        if (auto *CI = dyn_cast<CallInst>(U); CI && CI->getCalledOperand() == ParFor)
          Calls.push_back(CI);
        else
          fail("__zera_par_for used other than as a direct call");
      for (CallInst *CI : Calls)
        lowerParFor(CI);
      ParFor->eraseFromParent();
      Changed = true;
    }

    if (Changed && verifyModule(M, &errs()))
      fail("produced invalid IR");
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

/// For C++ baselines compiled with stock OpenCilk (`-ftapir=none`), which
/// lacks Zera's `[[tapir::target("cuda")]]`: tag every Tapir loop in functions
/// annotated `__attribute__((annotate("zera_gpu")))` with
/// tapir.loop.target = cuda.
struct ZeraTagGpuLoops : PassInfoMixin<ZeraTagGpuLoops> {
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    SmallPtrSet<Function *, 8> GpuFns;
    if (GlobalVariable *GA = M.getGlobalVariable("llvm.global.annotations"))
      if (auto *Arr = dyn_cast<ConstantArray>(GA->getInitializer()))
        for (Value *Op : Arr->operands()) {
          auto *S = dyn_cast<ConstantStruct>(Op);
          if (!S || S->getNumOperands() < 2)
            continue;
          auto *F = dyn_cast<Function>(S->getOperand(0)->stripPointerCasts());
          auto *Str = dyn_cast<GlobalVariable>(S->getOperand(1)->stripPointerCasts());
          if (!F || !Str || !Str->hasInitializer())
            continue;
          if (auto *CDA = dyn_cast<ConstantDataArray>(Str->getInitializer()))
            if (CDA->isCString() && CDA->getAsCString() == "zera_gpu")
              GpuFns.insert(F);
        }
    LLVMContext &Ctx = M.getContext();
    unsigned Tagged = 0;
    for (Function *F : GpuFns)
      for (BasicBlock &BB : *F) {
        Instruction *T = BB.getTerminator();
        MDNode *LoopID = T ? T->getMetadata(LLVMContext::MD_loop) : nullptr;
        if (!LoopID)
          continue;
        bool IsTapirLoop = false;
        SmallVector<Metadata *, 8> Ops{nullptr};
        for (unsigned I = 1; I < LoopID->getNumOperands(); ++I) {
          Metadata *Op = LoopID->getOperand(I);
          if (auto *N = dyn_cast<MDNode>(Op))
            if (auto *S = N->getNumOperands() ? dyn_cast<MDString>(N->getOperand(0)) : nullptr) {
              if (S->getString() == "tapir.loop.spawn.strategy")
                IsTapirLoop = true;
              if (S->getString() == "tapir.loop.target")
                continue; // replaced below
            }
          Ops.push_back(Op);
        }
        if (!IsTapirLoop)
          continue;
        Ops.push_back(MDNode::get(
            Ctx, {MDString::get(Ctx, "tapir.loop.target"),
                  ConstantAsMetadata::get(ConstantInt::get(
                      Type::getInt32Ty(Ctx), TapirTargetCuda))}));
        MDNode *NewID = MDNode::getDistinct(Ctx, Ops);
        NewID->replaceOperandWith(0, NewID);
        T->setMetadata(LLVMContext::MD_loop, NewID);
        ++Tagged;
      }
    if (Tagged == 0 && !GpuFns.empty())
      errs() << "zera-tag-gpu-loops: warning: no Tapir loops found in "
                "zera_gpu functions\n";
    return Tagged ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

} // namespace

extern "C" LLVM_ATTRIBUTE_WEAK PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "ZeraRustTapirify", "0.1",
          [](PassBuilder &PB) {
            PB.registerPipelineParsingCallback(
                [](StringRef Name, ModulePassManager &MPM,
                   ArrayRef<PassBuilder::PipelineElement>) {
                  if (Name == "zera-rust-tapirify") {
                    MPM.addPass(ZeraRustTapirify());
                    return true;
                  }
                  if (Name == "zera-tag-gpu-loops") {
                    MPM.addPass(ZeraTagGpuLoops());
                    return true;
                  }
                  return false;
                });
          }};
}
