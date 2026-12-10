# zera-rust: a Rust front end for Zera (stage-1 prototype)

Rust programs written against the `zera` crate compile through Zera's
unchanged back end to multicore CPUs (OpenCilk) and NVIDIA GPUs (Zera's CUDA
lowering). No changes to rustc are needed. Built and evaluated 2026-11-21.

```rust
use zera::{par_for_grain, with_reducer, Target};

let (GlSum(r), ()) = with_reducer(GlSum(Gl::ZERO), |acc| {
    par_for_grain(Target::Gpu, 0..n, 64, |i| {
        let p = a[i] * b[i];                  // ordinary, bounds-checked Rust
        acc.update(|s| s.0 = s.0.add(p));
    });
});
```

## Headline results (NVIDIA RTX 5080, nezha)

- **Rust matches C++ through the same Zera back end.** GPU times for NTT and
  the reducer kernel are identical to within 0.5%; Rust is faster on Merkle
  hashing because rustc inlines the hash into the kernel (see Findings).
- **Real library code runs on the GPU:** Plonky3's `p3-goldilocks` field
  arithmetic inside Zera loops, 1,184x faster than serial Rust and 84x faster
  than Zera's 20-core CPU code on a multiply-add chain (2^24 elements).
- **The Rust library fixes a Zera reducer bottleneck:** with a grain size,
  the inner-product reducer runs 11.9x faster and reaches about 92% of the
  GPU's memory bandwidth.
- **Safe, idiomatic Rust costs nothing on the GPU:** bounds-checked indexing
  is within 1% of unchecked; the u128 multiplication that Rust ZK libraries
  use is 1.7x faster than the 32-bit-limb port of Zera's C++ field.

All results are verified: every run checks against a serial reference, and
Rust, C++ and Plonky3 versions produce identical checksums.

## How it works

| Piece | What it does |
|---|---|
| `crates/zera` | `par_for` / `par_for_grain`, `with_reducer` + `Monoid`, `DisjointMut` (disjoint writes from parallel iterations), `ManagedAlloc` (unified-memory `#[global_allocator]`). With `--cfg zera` these compile to `__zera_*` marker calls; without it, plain serial Rust, so `cargo test` works with any toolchain. Loop bodies must be `Fn + Sync`, so the type checker rejects data races, as with Rayon. On GPU targets `par_for_grain(g)` launches n/g threads that each stride through g iterations (Zera itself ignores grain sizes on GPUs). |
| `pass/ZeraRustTapirify.cpp` | LLVM pass plugin. Rewrites `__zera_par_for` into a canonical Tapir loop (syncregion/detach/reattach/sync, `tapir.loop.spawn.strategy=1`, `tapir.loop.target`) and inlines the body; maps reducer markers to `llvm.reducer.register` / `llvm.hyper.lookup` / `llvm.reducer.unregister`. For GPU loops it also: inlines the body's callees (Zera only recognizes reducers inside the kernel itself); turns Rust panics into `llvm.trap`, using GPU-only clones of callees that can panic so host code keeps real panics; drops empty `asm!("")` barriers; and rejects real host inline assembly with a clear error. A second pass, `zera-tag-gpu-loops`, tags `cilk_for` loops in C++ functions annotated `zera_gpu`, for C++ baselines built with stock OpenCilk. |
| `driver/cargo-zera` | Runs `cargo` with rustc 1.86 (LLVM 19.1.7, the same major version as Zera's LLVM 19.1.2), `-C linker-plugin-lto` (rustc emits bitcode) and `-C linker=zera-link`. |
| `driver/zera-link` | Merges the crates' bitcode, runs `zera-rust-tapirify` then Zera's `tapir-lowering` and `tapir-memops-replacement` (same flags as Zera's `ock++`), compiles, and links with the OpenCilk, kitrt and CUDA runtimes. The Rust standard library stays native; build scripts and proc macros (no markers) are compiled normally. |
| `driver/zera-cxx` | Same pipeline for C++: an OpenCilk front end with `-ftapir=none` + `zera-tag-gpu-loops` in place of Zera's `[[tapir::target("cuda")]]` annotations. Works with stock OpenCilk 19 or the Zera compiler's own front end. |
| `vendor/p3-goldilocks` | Plonky3 `p3-goldilocks` 0.2.0 with one change: its x86 inline assembly is gated on `not(zera)` (two `cfg` lines), so Zera builds use its portable Rust path. |

## Results

Best of 5 runs after a warm-up; GPU times include launches and
synchronization, with data in unified memory. Raw logs are in `results/`.

### Rust vs C++ through Zera (RTX 5080, sm_90 PTX JIT-compiled for sm_120; 20-core CPU)

`results/nezha-rtx5080-final-2026-11-21.txt`

| Kernel (Goldilocks) | Serial Rust | Rust CPU | C++ CPU | Rust GPU | C++ GPU |
|---|---|---|---|---|---|
| NTT 2^22 | 346 ms | 35.5 ms | 36.2 ms | 0.695 ms | 0.698 ms |
| NTT 2^24 | 1,736 ms | 244 ms | 289 ms | 14.9 ms | 15.0 ms |
| Merkle 2^16 leaves | 378 ms | 27.3 ms | 27.1 ms | 2.72 ms | 3.63 ms |
| Merkle 2^18 leaves | n/a | 110 ms | 122 ms | 5.06 ms | 6.05 ms |
| Inner product (reducer) 2^24 | 37.7 ms | 3.72 ms | 6.96 ms | 3.62 ms | 3.61 ms |
| Inner product (reducer) 2^26 | 166 ms | 18.0 ms | 19.5 ms | 14.5 ms | 14.5 ms |

(The inner product above uses Zera's default mapping; see the grain table.)

### Reducer grain size (RTX 5080)

`results/nezha-grain-2026-11-21.txt`. Zera maps one GPU thread to each
iteration and merges each thread block's partial result into the global
reducer with a compare-and-swap loop on one address, so time grows with the
number of blocks. `par_for_grain` cuts the number of threads.

| Inner product | grain 1 (Zera default) | grain 4 | grain 16 | grain 64 | grain 256 |
|---|---|---|---|---|---|
| 2^22 | 0.911 ms | 0.239 | 0.075 | **0.042** | 0.074 |
| 2^24 | 3.605 ms | 0.922 | 0.320 | **0.319** | 0.317 |
| 2^25 | 7.224 ms | 1.832 | 0.611 | **0.606** | 0.690 |

At 2^25, grain 64 moves 512 MB in 0.606 ms, about 885 GB/s, roughly 92% of
the RTX 5080's peak; grain 1 reaches about 8%.

### Idiomatic Rust (RTX 5080)

`results/nezha-variants-2026-11-21.txt`. Same kernels compiled three ways:
default (unchecked indexing, 32-bit-limb multiply ported from Zera's C++),
`checked` (ordinary `a[i]` indexing and `assert!`), `u128-mul` (128-bit
product + the Plonky2/Plonky3 `reduce128`).

| GPU time | default | bounds-checked | u128 multiply |
|---|---|---|---|
| NTT 2^24 | 15.05 ms | 15.13 ms | 14.89 ms |
| Merkle 2^18 | 5.02 ms | 5.03 ms | **2.91 ms** |
| Inner 2^25 (grain 64) | 0.607 ms | 0.610 ms | 0.605 ms |

CPU Merkle 2^18: 110 ms default, 44 ms with u128 multiply.

### Plonky3 code in Zera loops (RTX 5080)

`results/nezha-p3-2026-11-21.txt`. `p3_goldilocks::Goldilocks` with its own
`Mul`/`Add` impls, unchanged except for the asm `cfg` gate.

| Kernel | Serial (stock rustc) | Zera CPU | Zera GPU |
|---|---|---|---|
| Multiply-add chain, 2^24 x 32 rounds | 1,170 ms | 83.2 ms | **0.988 ms** |
| Inner product 2^25 (grain 64) | 115 ms | 7.9 ms | **0.607 ms** |

### First run (GTX 1080 Ti, sm_61)

`results/fatality-2026-11-21.txt`: same conclusions on a 2017 GPU (e.g. NTT
2^22: 8.06 ms Rust vs 8.08 ms C++). Later timings on that machine are not
usable: another user's process started sharing the GPU and added about 2 ms
per synchronization.

### With the main-branch compiler (GTX 1080 Ti, 2026-12-09)

`results/fatality-main-2026-12-09.txt`: zera-rust built against the Zera
compiler from this repository's main branch (`850a544`, built and installed
per `cilk-kitsune/ARTIFACT.md`). All examples, ZKP kernels and Plonky3 kernels
pass on the CPU and the GPU with the same checksums as the serial reference,
and run in the same time as with the earlier Kitsune build (e.g. NTT 2^22 on
the GPU: 8.02 ms vs 8.06 ms). The C++ comparison gives the same results with
stock OpenCilk or the Zera front end (`OPENCILK=$ZERA_KITSUNE`).

## Changes to Zera's LLVM (now on main)

zera-rust itself changes nothing in Zera; it runs `opt` and the runtimes of
an existing Zera build. Plain GPU loops work with any Zera build, but some
cases need the fixes below. All four are in this repository's main branch
(`3ef58a6`, `6c5e968`, `52f6fa2`), so the main-branch compiler needs nothing
extra; older Zera/Kitsune builds need them applied.

1. **Kernels with exit paths miscompile (`CudaABI.cpp`).** CudaABI collects
   the functions a kernel uses only from loop blocks, so a call that appears
   only on a path that leaves the loop for good (a trap, `abort`, or Rust
   panic) keeps pointing into the host module and the device build hits an
   LLVM assertion. Needed for bounds-checked Rust and for Plonky3 code. Fixed
   by also scanning blocks reachable from the loop's non-primary exits. C++
   code with `__builtin_trap()` in a GPU loop hits the same bug.
2. **AMD (`HipABI.cpp`):** kernels outlined from internal functions (every
   Rust function, and C++ `static` ones) keep internal linkage, which LLVM
   forbids with the protected visibility HipABI sets; and kernels keep the
   host's exception personality function (`rust_eh_personality`). Needed for
   `Target::Hip`.
3. **Build fixes:** `CudaABI.cpp` does not compile with GCC (a struct member
   named `Type`); the CUDA-to-PTX version table lacks CUDA 12.6 and 12.7.
4. **Runtime:** a kitrt built with both the CUDA and HIP runtimes crashed at
   exit when `malloc` is replaced (as `zera-cxx` does). The main-branch build
   enables only the `cuda` and `opencilk` targets, so its kitrt is CUDA-only,
   and main also fixes the HIP runtime's exit crash. With an older build that
   includes HIP, point `ZERA_KITRT_LIB` and `ZERA_KITCUDA_BC` at a CUDA-only
   kitrt.

## Observations about Zera's design (not changed)

5. **GPU reducers serialize on one global atomic** per thread block, and
   GPU grain sizes are ignored, so reductions over large inputs run at about
   8% of memory bandwidth. Library-level coarsening (above) recovers 12x.
   Zera could do the same in CudaABI (grid-stride loops).
6. **C++ loops can silently fall back to the CPU.** A `cilk_for` whose latch
   the `-O1` front-end pipeline leaves as `icmp ult` is rejected ("Loop-latch
   condition is not an equality comparison") and runs as CPU code with only a
   generic warning; the C++ grain-size variant here ran 100-200x slower for
   this reason. The Rust path builds the canonical loop itself and cannot hit
   this.
7. **Zera depends on the front end's inlining.** Reducer recognition only
   looks inside the kernel function, and calls left out of line are slow on
   the GPU. Zera's C++ pipeline uses `-O1`, so clang keeps the Poseidon
   permutation as a device call (a 35-line kernel calling `hash2`), while
   rustc inlined it; this is why Rust is 16-32% faster on Merkle.

## AMD status

Rust loops with `Target::Hip` compile through Kitsune's AMD lowering (gfx90a)
with fix 2 above. Running them needs Kitsune's HIP runtime to work: on NCSA
Delta (MI100 gfx908 and MI210 gfx90a, ROCm 7.14), Kitsune C++ test programs
computed correct results but crashed at exit in HIP teardown (the HIP runtime
had already shut down when Kitsune's exit handler ran). Main's HIP runtime no
longer calls HIP at exit (`52f6fa2`); Rust `Target::Hip` programs have not
been re-run on AMD GPUs since that fix.

## Caveats

- The Merkle hash has Poseidon's compute shape (x^7 S-box, 8 full + 22
  partial rounds, width 8, circulant MDS) but generated round constants, so it
  is not a vetted Poseidon instance.
- The C++ baseline in the RTX 5080 results was built with stock OpenCilk +
  `zera-tag-gpu-loops`, not Zera's own front end.
- CPU timings are on shared machines and vary by up to about 2x between runs;
  GPU timings are stable (the RTX 5080 was otherwise idle).
- The RTX 5080 runs sm_90 PTX JIT-compiled by the driver (Zera's LLVM 19
  cannot target Blackwell directly). No A100/H100-class GPU was available.
- Pinned to rustc 1.86 until Zera moves past LLVM 19.

## Limitations

- `par_for` over `Range<usize>` and reducers only; no `cilk_spawn`, no
  parallel iterators.
- Panics inside GPU loops become traps (no message).
- Loop targets must be compile-time constants.
- Libraries with host inline assembly need a `cfg(zera)` path (two lines for
  Plonky3's Goldilocks).

## Build and run

Requirements:

- **The Zera compiler** from this repository's main branch, built and
  installed as in [`cilk-kitsune/ARTIFACT.md`](../cilk-kitsune/ARTIFACT.md).
  `env.example.sh` expects its install prefix at `build/install` in the
  repository root (the guide's `ZERA_PREFIX`); set `ZERA_KITSUNE` otherwise.
  Any other Zera/Kitsune build with the `cuda` and `opencilk` Tapir targets
  also works if it has the fixes listed above.
- **Rust:** rustup with toolchain 1.86.0 (`rustup toolchain install 1.86.0`).
- **CUDA:** a CUDA toolkit (`CUDA_HOME`).
- **C++ baseline only:** an OpenCilk front end (`OPENCILK`). This is either
  stock OpenCilk 19 (the default, `/opt/opencilk`) or the Zera install
  (`OPENCILK=$ZERA_KITSUNE`).

```bash
cd zera-rust
cp env.example.sh env.sh && $EDITOR env.sh       # check ZERA_KITSUNE, CUDA_HOME, ZERA_CUDA_ARCH
source env.sh
pass/build.sh                                    # builds pass/ZeraRustTapirify.so
cargo +1.86.0 build --release                    # serial reference build (no Zera)
cargo-zera build --release                       # Rust through Zera -> target/zera/release/
zera-cxx examples/zkp-cxx/zkp.cpp -o target/cxx/zkp-cxx
./target/zera/release/zkp-bench ntt gpu 22       # KERNEL serial|cpu|gpu LOG_N [REPS]
```

`results/run_fatality.sh` and `results/scripts/*.sh` are the scripts that
produced the logs in `results/` (the `scripts/` ones run from a bundle of
binaries and runtime libraries copied to the benchmark machine).
