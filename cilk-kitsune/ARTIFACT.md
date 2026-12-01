# Zera compiler artifact

The Kitsune root builds Clang 19 with OpenCilk language support, the CPU and CUDA lowering passes, and their runtimes. Shockwave uses the native `clang++ -fzera` driver for mixed CPU and CUDA code. It compiles unannotated parallel loops for the CPU and outlines loops marked `[[zera::target("gpu")]]` for the GPU. The driver finds the ABI bitcode, allocation support and runtimes in its resource directory. Standalone CPU Cilk uses `-fopencilk`, and the tiled CUDA NTT uses `-ftapir=cuda`.

Kitsune leaves the preferred location of shared CUDA allocations unset. It initially requests a GPU mapping for indirect access. When a GPU kernel directly uses a buffer with a dedicated allocation, the runtime clears its mapping hint and prefetches the buffer to the GPU. This lets CUDA migrate pages on later accesses by either processor. Small objects that share pool pages retain the mapping because neighboring objects can be in use on the CPU. The prefetch smoke test checks both allocation paths using CUDA's range attributes.

## Source revisions

The measured compiler source is `fd534b8fc8dcaabc3c2cf04ebe9ffefdf4b347a2`.
It includes the native `-fzera` driver and the paper spellings in `<zera.h>`.
The `artifact` branch includes the measured sources and their development history.
Clone it for the build and smoke tests below. The paper artifact's lockfile pins
an exact revision for evaluators.

```bash
git clone --branch artifact git@github.com:bass-research-group/zera-compiler.git
cd zera-compiler
```

| Component | Source |
| --- | --- |
| Kitsune | Mario's `85ae825fa669`, three commits beyond `049800bad40e` |
| CUDA lowering | Recovered block-shared allocation lowering and the optional per-thread atomic reduction ablation |
| OpenCilk language port | [Reference frontend and runtime revisions](OPENCILK.md) |
| Kitsune Cheetah | `be3a3e74d391913d6b58e60f2e65e48f084703c9` from `neboat/cheetah-1` |
| kitrt dependencies | parallel-hashmap `v2.0.0` and Boost `1.88.0` |

This branch descends from the Kitsune integration through `85ae825fa669`.
It carries the recovered CUDA lowering from `4002d71d3b05` and
`e2da16cc57cb`. The 17 replayed root commits through `232b79483332` record
their original revisions in `Source-commit` trailers.

The publication merge `28e7cc18a9ce` keeps the native source tree. Its first
parent is the native driver at `a1431410fb2a`. Its second parent is the original
two-tree integration at `fc6a58b8d18c`, which makes the 17 replay sources, the
original OpenCilk merge `f1e93f1b168f`, Cheetah and cilktools reachable by Git
history. Its third parent is the group's initial repository commit. Kitsune's
Clang 19 base already contained the upstream squash `447bb8c0e692`.

The root Clang language port uses the OpenCilk subtree from the Stage 1
reference at `fc6a58b8d18c`, including its reducer-template fix and Cilk
characterization suite. The original Kitsune loop and spawn syntax remains
available alongside the OpenCilk constructs.

## Prerequisites

- Use x86-64 Linux with Git, Bash, Python 3, CMake, Ninja, a host `clang` and
  `clang++`, a C/C++ development toolchain with libstdc++ headers, and a host
  linker. The artifact was built on Ubuntu 24.04 with Clang 18, CMake 3.28,
  and Ninja 1.11. Set `LLVM_USE_LINKER=lld` if LLD is installed and on `PATH`,
  or set it to the absolute path of the host linker to use.
- Install the CUDA 12.9 toolkit with `nvcc`, `ptxas`, `fatbinary`, `libdevice`,
  the CUDA headers, `libcudart`, and `libnvptxcompiler_static`. The link-time
  driver library `libcuda.so` must be available to the host linker. The GPU
  smokes and Shockwave proofs require a CUDA-capable NVIDIA GPU and compatible
  NVIDIA driver. The evaluation used an RTX 5080 with driver `595.71.05`.
- The build fetches Cheetah and the kitrt dependencies from GitHub as it builds
  the runtimes. Allow HTTPS access to GitHub and its archive and release asset
  hosts. The versions and the Boost archive checksum are in the CMake files.
  [Cheetah pin](../kitsune/CMakeLists.txt) · [kitrt dependency pins](../kitsune/runtime/CMakeLists.txt)

## Build and install

Run these commands from the clean compiler checkout in Bash. Set `CUDA_HOME`
to the CUDA 12.9 installation on your machine. The host compiler names below
are from Ubuntu 24.04. The build creates Clang, the
CPU and CUDA runtimes, and the LLVM tools from this source tree.

```bash
unset OPENCILK_SOURCE OPENCILK_PATH
export CC=clang-18 CXX=clang++-18
export CUDA_HOME=/usr/local/cuda-12.9
export BUILD_DIR="$PWD/build"
export KITSUNE_BUILD="$BUILD_DIR/kitsune"
export ZERA_PREFIX="$BUILD_DIR/install"
export CMAKE_BUILD_PARALLEL_LEVEL=4
export KITSUNE_PATH="$KITSUNE_BUILD"
cilk-kitsune/build-artifact.sh
cmake --build "$KITSUNE_BUILD"
cmake --install "$KITSUNE_BUILD" --prefix "$ZERA_PREFIX"
"$ZERA_PREFIX/bin/clang++" --version
"$ZERA_PREFIX/bin/clang++" -print-resource-dir
```

The script builds the targets needed to use the compiler from `KITSUNE_BUILD`.
The subsequent full build prepares the additional files installed by CMake.
Keep the source, build directory, and install prefix writable by your user.
Use `ZERA_PREFIX` when passing the installed compiler to Shockwave. For the
staged two-compiler reference and `ock++` launcher, see the [external OpenCilk
guide](OPENCILK.md).

## Smoke tests

Build and run the CPU Cilk reducer fixture with the installed compiler. It
prints `Reducer smoke test passed` on success.

```bash
"$ZERA_PREFIX/bin/clang++" -std=c++17 -O2 -fopencilk \
  cilk-kitsune/test_reducer_smoke.cpp -o "$BUILD_DIR/cpu-reducer"
"$BUILD_DIR/cpu-reducer"
```

On a GPU machine, run the full smoke suite with the installed compiler.

```bash
KITSUNE_PATH="$ZERA_PREFIX" cilk-kitsune/smoke-artifact.sh
```

The suite checks mixed source and object links, CPU and GPU reducers, CPU
exception handling, nested CPU/GPU work, tile allocation, transpose, scan, and
CUDA managed allocations from linked C++ code. It verifies a named CUDA kernel
launch in each GPU program’s log and saves intermediate IR, logs, and
executables under `$BUILD_DIR/smoke/`. GPU tests use `sm_80` with embedded PTX
by default. Set `CUDA_ARCH` to override the target.

On machines with two CUDA toolkits whose runtime libraries have different
major versions, the following check verifies the selected CUDA dependency even
when the second toolkit comes first on the project's library search path. Pass
the toolkit used to build the compiler first.

```bash
cilk-kitsune/smoke-cuda-selection.sh "$ZERA_PREFIX/bin/clang++" "$CUDA_HOME" /usr/local/cuda-13.0
```

### Optional batched NTT fixture

The HPCA artifact vendors `ntt/zera_ntt_batched.cpp` and its headers under
`zera-benchmarks/`. From the compiler checkout, point `ZERA_BENCHMARKS` at that
directory. Fetch the public ICICLE headers at the revision used for the smoke
suite and apply the bundled header patch.

```bash
export ZERA_BENCHMARKS=/absolute/path/to/zera-hpca27-artifact/zera-benchmarks
icicle_source="$BUILD_DIR/icicle-snark"
git init "$icicle_source"
git -C "$icicle_source" fetch --depth 1 https://github.com/ingonyama-zk/icicle-snark.git \
  bf00385db19087a8a3f6d754b43b006254b1b465
git -C "$icicle_source" switch --detach FETCH_HEAD
git -C "$icicle_source" apply "$PWD/cilk-kitsune/icicle-snark-bf00385-headers.patch"
KITSUNE_PATH="$ZERA_PREFIX" ICICLE_INCLUDE="$icicle_source/icicle/include" \
  cilk-kitsune/smoke-artifact.sh
```

The added checks run two BN254 transforms each at sizes `2^12` and `2^21`.
The larger size selects the tiled implementation. The script verifies the
reported comparison result and kernel launches. Shockwave builds and Table XI
measurements use their own dependencies.

## Compile with Zera

Use `clang++ -O2 -fzera` to compile and link a mixed program. For separate
compilation, pass `-fzera` on both the compile and final link commands. Set
`--cuda-path=/path/to/cuda` to select a relocated copy of the CUDA toolkit
version used to build the compiler and `--cuabi-arch=sm_80` to select the GPU
code target. The driver embeds PTX for use on compatible newer GPUs. The mixed
pipeline supports `-O1`, `-O2` and `-O3`, with `-O1` as the default.

Include `<zera.h>` to use the loop and reducer spellings from Listing 1 of the paper.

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

Existing source can keep `<cilk/cilk.h>`, `cilk_for`, `cilk_reducer` and `[[tapir::target("cuda")]]`. The attribute works without a header. Either namespace accepts both `"gpu"` and `"cuda"` for the CUDA backend.

For Listing 2, `T *sh = tile_alloc<T>(count)` obtains raw storage shared by the threads in one CUDA block. Use it inside the GPU loop with a compile-time constant count and an element alignment of at most 16 bytes. The batched NTT implements the paper's `tile_copy` with inner parallel loops. A load assigns `sh[i] = xb[i * stride]` and a store assigns `xb[i * stride] = sh[i]`. The `par_scan` operation in Table III is implemented by the CPU and GPU scanner types in [the scan example](scan.cpp).

Use `clang++ -fopencilk` for a native CPU Cilk executable and add `-static` for a static link. The legacy `-fcilkplus` spelling supports parsing and Tapir IR emission. For native code with that spelling, select a lowering target explicitly, such as `-ftapir=opencilk` or `-ftapir=serial`.

## Regression and parity checks

Run the following from the Kitsune repository root after building the artifact.
The Tapir suite runs on the host. The CUDA lowering tests use NVPTX and
the configured CUDA toolkit to inspect host IR, device IR and PTX. The launch
cache CTest uses a stub CUDA driver. These suites can run without a GPU.

```bash
cmake --build "$KITSUNE_BUILD" --target \
  kitsune-test-depends FileCheck count not llvm-config llc llvm-as llvm-dis
"$KITSUNE_BUILD/bin/llvm-lit" -sv \
  "$KITSUNE_BUILD/tools/clang/test/Cilk" \
  "$KITSUNE_BUILD/tools/clang/test/Driver/zera.cpp" \
  "$KITSUNE_BUILD/test/Transforms/Tapir"
cmake --build "$KITSUNE_BUILD" --target check-kitsune check-kitrt
```

The cache test can also run under
[ThreadSanitizer](../kitsune/runtime/cuda/README.md#launch-cache-test).

For a compiler release, run the full Clang and LLVM suites as well. Install
`psutil` for the Python used by `llvm-lit` to enable per-test timeouts.
Keep temporary files on the build volume.

```bash
mkdir -p "$BUILD_DIR/lit-tmp"
cmake --build "$KITSUNE_BUILD" --target clang-test-depends llvm-test-depends
TMPDIR="$BUILD_DIR/lit-tmp" "$KITSUNE_BUILD/bin/llvm-lit" -q -j8 --timeout=200 \
  -o "$BUILD_DIR/clang-llvm-results.json" "$PWD/clang/test" "$PWD/llvm/test"
```

The pinned compiler on the RTX 5080 host recorded 67,053 passes, 93 expected
failures, 31,489 unsupported cases and zero unexpected failures. The enabled
targets and installed tools affect test discovery on other hosts.

## Shockwave and Table XI

Keep `ZERA_PREFIX` set to the absolute path of the installed compiler prefix.
The HPCA artifact includes the C++ prover in `src/shockwave/`, the Table XI
runner, reference samples, and the RTX 5080 host and OS specifications. From
the artifact root, `./run_quick.sh tab_shockwave_gpus` runs a verified proof.
`./run_all.sh tab_shockwave_gpus` runs the four-size sweep.
[Shockwave reproduction guide](https://github.com/bass-research-group/zera-hpca27-artifact/blob/d5600e1db1db7ad0f193ff79a0ba7605d8a6454f/REPRODUCE-ALL.md#native-compiler-and-shockwave-table-xi)

### Compare compiler builds

Keep the builds' runtime libraries separate when comparing changes to kitrt.
On the idle RTX 5080 run

```sh
python3 cilk-kitsune/compare-shockwave.py \
  /path/to/reference/cu-zksnark /path/to/candidate/cu-zksnark /path/to/new-results
```

The harness runs three warmups per build, then ten interleaved pairs at each
Table XI size. It requires a verified proof and saves stdout, stderr, runtime
resolution, digests, individual proof times, means and median paired ratios.
A shift beyond ±5% in either the mean or the median paired ratio returns a
review status. Inspect outliers and rerun the affected sizes in a fresh
directory with e.g. `--sizes 18 19`. Use `--reference-library-path` and
`--candidate-library-path` to override each executable's library search
path for the comparison. Check the recorded library paths before attributing a
timing difference to the compiler.

The timing harness verifies a separate untimed proof with launch tracing for
each binary before its warmups and timed pairs.
