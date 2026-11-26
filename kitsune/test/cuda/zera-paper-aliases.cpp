// REQUIRES: kitsune-opencilk, nvptx-registered-target, x86-registered-target
// DEFINE: %{compile} = env TMPDIR=. %kitxx --target=x86_64-unknown-linux-gnu -fzera -O2 -S -emit-llvm --cuabi-arch=sm_80 -mllvm -cuabi-keep-files %s -o host.ll
// RUN: rm -rf %t && mkdir -p %t/legacy %t/paper %t/zera-cuda %t/tapir-gpu
// RUN: cd %t/legacy && %{compile} -DLOOP_TARGET='tapir::target("cuda")'
// RUN: cd %t/paper && %{compile} -DPAPER_SPELLING -DLOOP_TARGET='zera::target("gpu")'
// RUN: cd %t/zera-cuda && %{compile} -DPAPER_SPELLING -DLOOP_TARGET='zera::target("cuda")'
// RUN: cd %t/tapir-gpu && %{compile} -DLOOP_TARGET='tapir::target("gpu")'
// RUN: FileCheck %s --check-prefix=HOST --input-file=%t/legacy/host.ll
// RUN: cat %t/legacy/*.ptx | FileCheck %s --check-prefix=PTX
// RUN: diff %t/legacy/host.ll %t/paper/host.ll
// RUN: diff %t/legacy/host.ll %t/zera-cuda/host.ll
// RUN: diff %t/legacy/host.ll %t/tapir-gpu/host.ll
// RUN: diff %t/legacy/*.ptx %t/paper/*.ptx
// RUN: diff %t/legacy/*.ptx %t/zera-cuda/*.ptx
// RUN: diff %t/legacy/*.ptx %t/tapir-gpu/*.ptx

#ifdef PAPER_SPELLING
#include <zera.h>
#define LOOP parallel_for
#define REDUCER par_reducer
#else
#include <cilk/cilk.h>
#define LOOP cilk_for
#define REDUCER cilk_reducer
#endif

static void identity(void *view) { *static_cast<unsigned *>(view) = 0; }
static void add(void *left, void *right) {
  *static_cast<unsigned *>(left) += *static_cast<unsigned *>(right);
}

extern "C" unsigned sum(const unsigned *input, unsigned count) {
  unsigned REDUCER(identity, add) result = 0;
  [[LOOP_TARGET]]
  LOOP (unsigned i = 0; i < count; ++i)
    result += input[i];
  return result;
}

// HOST: @_cuabi_fatbin_ptr = private constant
// HOST-LABEL: define {{.*}}i32 @sum(
// HOST: call ptr @__kitcuda_mem_alloc_and_copy_to_device(
// HOST: %[[STREAM:[^ ]+]] = call ptr @__kitcuda_launch_kernel(
// HOST: call void @__kitcuda_sync_thread_stream(ptr %[[STREAM]])
// HOST: call ptr @__kitcuda_mem_copy_and_free_from_device(

// PTX: .target sm_80
// PTX: .entry _cuabi_kern_sum_
// PTX: atom.global.cas.b32
