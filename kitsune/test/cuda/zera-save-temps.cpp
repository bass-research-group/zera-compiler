// REQUIRES: kitsune-opencilk, nvptx-registered-target, x86-registered-target
// RUN: rm -rf %t && mkdir -p %t
// RUN: cd %t && env TMPDIR=%t %kitxx --target=x86_64-unknown-linux-gnu \
// RUN:   -fzera -O2 --cuabi-arch=sm_80 -save-temps=obj -c %s -o zera-save-temps.o
// RUN: llvm-dis %t/zera-save-temps.bc -o - | FileCheck %s --check-prefix=IR \
// RUN:   --implicit-check-not=__kitcuda_launch_kernel
// RUN: llvm-nm --undefined-only %t/zera-save-temps.o | FileCheck %s --check-prefix=SYMBOLS
// RUN: llvm-readobj --sections %t/zera-save-temps.o | FileCheck %s --check-prefix=SECTIONS

extern "C" void mixed(int *out, int count) {
  [[zera::target("gpu")]]
  _Cilk_for (int i = 0; i < count; ++i)
    out[i] = i + 1;
}

// The frontend saves Tapir IR for the separate backend job to lower.
// IR-LABEL: define {{.*}}void @mixed(
// IR: detach within
// IR: !{!"tapir.loop.target",

// The backend emits both the host launch and the embedded device image.
// SYMBOLS: U __kitcuda_launch_kernel{{$}}
// SECTIONS: Name: .nv_fatbin
