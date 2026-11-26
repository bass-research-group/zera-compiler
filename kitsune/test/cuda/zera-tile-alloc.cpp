// REQUIRES: kitsune-opencilk, nvptx-registered-target, x86-registered-target
// RUN: rm -rf %t && mkdir -p %t
// RUN: cd %t && env TMPDIR=%t %kitxx --target=x86_64-unknown-linux-gnu -fzera \
// RUN:   -O2 -S -emit-llvm --cuabi-arch=sm_80 -mllvm -cuabi-keep-files %s -o host.ll
// RUN: FileCheck %s --check-prefix=HOST --input-file=%t/host.ll \
// RUN:   --implicit-check-not=__kitcuda_block_shared
// RUN: cat %t/*.ptx | FileCheck %s --check-prefix=PTX \
// RUN:   --implicit-check-not=__kitcuda_block_shared
// RUN: cd %t && env TMPDIR=%t not %kitxx --target=x86_64-unknown-linux-gnu -fzera \
// RUN:   -O2 -S -emit-llvm --cuabi-arch=sm_80 -DDYNAMIC_COUNT %s -o dynamic.ll 2>&1 \
// RUN:   | FileCheck %s --check-prefix=ERROR

#include <zera.h>

constexpr unsigned Width = 96;

extern "C" void transform(unsigned *Out, const unsigned *In, unsigned Blocks) {
  [[zera::target("gpu")]]
  parallel_for (unsigned Block = 0; Block < Blocks; ++Block) {
#ifdef DYNAMIC_COUNT
    unsigned *Tile = tile_alloc<unsigned>(Blocks);
#else
    unsigned *Tile = tile_alloc<unsigned>(Width);
#endif
    [[zera::target("gpu")]]
    parallel_for (unsigned I = 0; I < Width; ++I)
      Tile[I] = In[(Block * Width + I) * 2];

    [[zera::target("gpu")]]
    parallel_for (unsigned I = 0; I < Width; ++I)
      Out[(Block * Width + I) * 3] = Tile[Width - I - 1] + Block;
  }
}

// HOST-LABEL: define {{.*}} @transform(
// HOST: call ptr @__kitcuda_launch_kernel_nested(
// PTX: .shared .align 16 .b8 __kitcuda_smem{{[^[]+}}[384];
// PTX: st.shared.u32
// PTX: bar.sync
// PTX: ld.shared.u32
// ERROR: error: kitsune: __kitcuda_block_shared size must be a compile-time constant
