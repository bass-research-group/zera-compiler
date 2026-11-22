# Environment for cargo-zera / zera-cxx. Copy to env.sh, adjust, and source it.
#
# ZERA_KITSUNE    Zera (Kitsune fork) build directory: bin/opt, bin/clang,
#                 lib/clang/19/lib/{kitcuda.bc,libkitrt.so,x86_64-unknown-linux-gnu/libopencilk*}
# ZERA_SRC        Zera (Kitsune fork) repository root, containing cilk-kitsune/
#                 kitcuda_malloc.cpp (zera-cxx only)
# ZERA_KITRT_LIB  optional: directory with a CUDA-only libkitrt.so (if the main
#                 build's kitrt also links the HIP runtime; see README)
# ZERA_KITCUDA_BC optional: matching kitcuda.bc
# ZERA_CUDA_ARCH  GPU architecture for Zera's CUDA lowering (sm_60 ... sm_90)
export ZERA_KITSUNE=${ZERA_KITSUNE:-$HOME/zera/build}
export ZERA_SRC=${ZERA_SRC:-$HOME/zera/src}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export ZERA_CUDA_ARCH=${ZERA_CUDA_ARCH:-sm_80}
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$here/driver:$PATH"
