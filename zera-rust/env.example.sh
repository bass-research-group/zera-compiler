# Environment for cargo-zera / zera-cxx. Copy to env.sh, adjust, and source it.
#
# ZERA_KITSUNE    Zera compiler install prefix (or build directory): bin/opt,
#                 bin/clang, lib/clang/19/lib/{kitcuda.bc,libkitrt.so,
#                 x86_64-unknown-linux-gnu/libopencilk*}. Default: the
#                 ZERA_PREFIX of ../cilk-kitsune/ARTIFACT.md (build/install).
# ZERA_SRC        Zera compiler source root, containing cilk-kitsune/
#                 kitcuda_malloc.cpp (zera-cxx only). Default: this repository.
# ZERA_KITRT_LIB  optional: directory with a CUDA-only libkitrt.so. Only needed
#                 for older Zera builds whose kitrt also links the HIP runtime
#                 (see README); the main-branch build is CUDA-only.
# ZERA_KITCUDA_BC optional: matching kitcuda.bc
# ZERA_CUDA_ARCH  GPU architecture for Zera's CUDA lowering (sm_60 ... sm_90)
# OPENCILK        zera-cxx only: OpenCilk front end. Stock OpenCilk 19 (default
#                 /opt/opencilk) or the Zera install ($ZERA_KITSUNE).
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ZERA_SRC=${ZERA_SRC:-$(cd "$here/.." && pwd)}
export ZERA_KITSUNE=${ZERA_KITSUNE:-$ZERA_SRC/build/install}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export ZERA_CUDA_ARCH=${ZERA_CUDA_ARCH:-sm_80}
export PATH="$here/driver:$PATH"
