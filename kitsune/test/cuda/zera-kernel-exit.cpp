// REQUIRES: kitsune-opencilk, nvptx-registered-target, x86-registered-target
// RUN: %kitxx --target=x86_64-unknown-linux-gnu -fzera -O2 --cuabi-arch=sm_80 -c %s -o %t.o
// RUN: llvm-readobj --sections %t.o | FileCheck %s

#include <zera.h>

extern "C" void guarded_copy(const int *in, int *out, int count) {
  [[zera::target("gpu")]]
  parallel_for (int i = 0; i < count; ++i) {
    // This path exits the loop permanently, so llvm.trap is used in an
    // outlined block outside the loop's backedge-containing blocks.
    if (in[i] < 0)
      __builtin_trap();
    out[i] = in[i];
  }
}

// CHECK: Name: .nv_fatbin
