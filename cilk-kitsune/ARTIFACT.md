# Zera compiler artifact

Zera builds Clang 19 with OpenCilk support and the CUDA lowering and runtime
used by the workload artifact. The evaluator workflow installs the native
compiler, checks CPU and CUDA execution, and builds the Shockwave prover
from the workload repository. The workload guide also gives reference
checks and timing commands for the installed compiler on additional workloads.

[Workload evaluation guide](https://github.com/bass-research-group/zera-hpca27-artifact/blob/main/REPRODUCE-ALL.md) ·
[Compiler license](../LICENSE.TXT)

## Access

For evaluation, use the workload checkout from the submission. Its fetch
script checks out the compiler revision selected in the lockfile. From the
workload root, run:

```bash
scripts/fetch_compilers.sh
git -C deps/kitsune-native rev-parse HEAD
```

The compiler sources are in `deps/kitsune-native` by default. To build
and install from the workload root, use `scripts/build_compilers.sh`
with the environment in the workload guide. For a standalone compiler
checkout, use the build steps below.

## Prerequisites

- Use x86-64 Linux with Git, Bash, Python 3, CMake, Ninja, Clang 18, a C/C++
  development toolchain with libstdc++ headers, and LLD. The Linux reference
  build used Ubuntu 24.04.
- Install the CUDA 12.9 toolkit. The build uses `nvcc`, `ptxas`, `fatbinary`,
  the CUDA headers, `libdevice`, `libcudart`, and `libnvptxcompiler_static`.
  The host linker needs `libcuda.so`. For CUDA execution, use a native Linux
  NVIDIA driver with managed-memory advice and prefetch support.
- Allow HTTPS access to GitHub and its release-asset hosts during the build.
  The build fetches pinned Cheetah and runtime dependencies. Allow 30 GB of
  free disk space for the evaluation checkout and builds. An earlier Linux
  compiler build took about 18 minutes with 20 parallel jobs. Lower the job
  count to fit the host's memory and CPU quota.
  [Cheetah pin](../kitsune/CMakeLists.txt) · [Runtime dependency pins](../kitsune/runtime/CMakeLists.txt)

## Build and install

Run from the compiler source root in Bash. The following package names
assume Ubuntu 24.04 with the NVIDIA toolkit already installed. In a root
container, run `apt-get` directly.

```bash
sudo apt-get update
sudo apt-get install clang-18 lld-19 g++ make cmake ninja-build git python3 \
  pkg-config zlib1g-dev libzstd-dev curl ca-certificates
```

Set `CUDA_HOME` to the installed CUDA 12.9 toolkit.

```bash
unset OPENCILK_SOURCE OPENCILK_PATH
export CC=clang-18 CXX=clang++-18
export CUDA_HOME=/usr/local/cuda-12.9
export PATH="$CUDA_HOME/bin:$PATH"
export LLVM_USE_LINKER=lld-19
export BUILD_DIR="$PWD/build"
export KITSUNE_BUILD="$BUILD_DIR/kitsune"
export KITSUNE_PATH="$KITSUNE_BUILD"
export ZERA_PREFIX="$BUILD_DIR/install"
export CMAKE_BUILD_PARALLEL_LEVEL=4

cilk-kitsune/build-artifact.sh
cmake --build "$KITSUNE_BUILD"
cmake --install "$KITSUNE_BUILD" --prefix "$ZERA_PREFIX"
"$ZERA_PREFIX/bin/clang++" --version
"$ZERA_PREFIX/bin/clang++" -print-resource-dir
```

Expect Clang 19 and a resource directory under the install prefix. Record
the source revision and keep `ZERA_PREFIX` set to the absolute install path.

## Check the installed compiler

Run the CPU reducer fixture from the compiler root. On success it prints
`Reducer smoke test passed`.

```bash
"$ZERA_PREFIX/bin/clang++" -std=c++17 -O2 -fopencilk \
  cilk-kitsune/test_reducer_smoke.cpp -o "$BUILD_DIR/cpu-reducer"
"$BUILD_DIR/cpu-reducer"
```

On a CUDA machine, run the GPU smoke tests. The script exits successfully
after running the fixtures, checking GPU launch traces and checking managed
allocation attributes. It prints the log directory under `$BUILD_DIR/smoke/`.
The default target is `sm_80` with embedded PTX.

```bash
KITSUNE_PATH="$ZERA_PREFIX" cilk-kitsune/smoke-artifact.sh
```

From the workload root, set `ZERA_COMPILER_SOURCE` to the absolute path of
this compiler checkout if it is outside the default location. The workload
smoke wrapper adds the batched BN254 NTT correctness fixture. It fetches
pinned headers and checks the transform results against a reference.

```bash
scripts/smoke_compiler.sh
```

## Regression checks

From the compiler root, build the host runtime and compiler regression
targets. The launch-cache CTest uses a stub CUDA driver. The CUDA lowering
tests use the installed toolkit to inspect generated code.

```bash
cmake --build "$KITSUNE_BUILD" --target check-kitrt
cmake --build "$KITSUNE_BUILD" --target check-kitsune
```

CTest and LIT print their pass and failure counts. LIT also reports tests
whose configured targets or tools are unavailable.
[Runtime test configuration](../kitsune/runtime/test/CMakeLists.txt) ·
[Kitsune LIT configuration](../kitsune/test/lit.cfg.py)

## Shockwave and Table XI

With `ZERA_PREFIX` set to this install, follow the workload evaluation
guide to build the prover, verify a single proof, and time the four-size
Table XI sweep. The guide includes the RTX 5080 reference means and
locations of the samples, proof logs, and GPU metadata.
[Shockwave evaluation](https://github.com/bass-research-group/zera-hpca27-artifact/blob/main/REPRODUCE-ALL.md#native-compiler-and-shockwave-table-xi) ·
[Workload checks and timings](https://github.com/bass-research-group/zera-hpca27-artifact/blob/main/REPRODUCE-ALL.md#additional-workload-evaluation)

## Compile a Zera program

Include `<zera.h>` and use `clang++ -O2 -fzera` for mixed CPU and CUDA
programs. For separate compilation, pass `-fzera` on both the compile and
final link commands. The driver resolves the installed runtimes and ABI
bitcode through its resource directory. Use `-fopencilk` for CPU Cilk.

```cpp
#include <zera.h>

static void zero(void *p) { *static_cast<unsigned *>(p) = 0; }
static void add(void *a, void *b) {
  *static_cast<unsigned *>(a) += *static_cast<unsigned *>(b);
}

unsigned sum(const unsigned *values, int n) {
  unsigned par_reducer(zero, add) total = 0;
  [[zera::target("gpu")]]
  parallel_for (int i = 0; i < n; ++i)
    total += values[i];
  return total;
}
```

For a relocated toolkit, pass `--cuda-path` with the CUDA version used to
build the compiler. Set the PTX target with `--cuabi-arch`. The mixed driver
supports `-O1`, `-O2`, and `-O3`. [Compiler smoke fixtures](smoke-artifact.sh)
