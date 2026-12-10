<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="zera-logo-dark.png">
    <img src="zera-logo.png" alt="Zera" width="420">
  </picture>
</p>

# Zera Compiler

Zera makes hardware accelerators easy to program. You write the program
(e.g., a zero-knowledge prover) once as an ordinary C++ program with 
[Cilk](https://www.opencilk.org/)-style parallelism: 
`cilk_for` loops and reducers (`cilk_reducer`). 
Loops that should run on the GPU are marked `gpu`. Zera compiles that one 
source to multicore CPUs, through the OpenCilk runtime, and to NVIDIA GPUs, 
through its CUDA lowering. Data lives in unified memory, so the program needs no
explicit host-device copies. The compiler is built on LLVM 19, [OpenCilk](https://www.opencilk.org/)'s
Tapir IR and the [Kitsune](https://github.com/lanl/kitsune) GPU back end. 
This repository accompanies the HPCA 2027 paper *Scalable Zero-knowledge Proof Made Easy*.

The native Zera compiler supports mixed CPU and CUDA programs. For artifact
evaluation, follow the pinned build, smoke tests, and Shockwave Table XI
workflow. [Compiler evaluation guide](cilk-kitsune/ARTIFACT.md) ·
[Workload evaluation guide](https://github.com/bass-research-group/zera-hpca27-artifact/blob/main/REPRODUCE-ALL.md)

Rust programs can use the same backend through [zera-rust](zera-rust/).

## Experimental features

These features are under development and are not part of the paper's evaluation.

- **Rust support ([zera-rust](zera-rust/)).** Rust programs written against
  the `zera` crate (`par_for`, `par_for_grain` and reducers) compile through
  Zera's back end to multicore CPUs and NVIDIA GPUs. It needs a stock rustc
  1.86, whose LLVM 19 matches Zera's, and no changes to rustc. On the GPU, the
  Rust and C++ versions of the same ZKP kernels run in the same time, and
  Plonky3's Goldilocks field code runs unchanged inside Zera loops. The
  current prototype supports only parallel loops over ranges and reducers.
- **AMD GPU support.** Zera's HIP lowering (`HipABI.cpp`) compiles parallel
  loops for current AMD GPUs (gfx908, gfx90a, gfx942, gfx10xx and gfx11xx).
  With the fixed HIP runtime, C++ test programs run correctly on MI100 and
  MI210 GPUs. The default build enables only the CUDA and OpenCilk targets; for AMD,
  add `hip` to `KITSUNE_ENABLED_TAPIR_TARGETS` and build with ROCm. Rust loops
  with `Target::Hip` compile for AMD GPUs but have not yet been run on one.

## Citation

If you use Zera in your research, please cite our paper:

```bibtex
@inproceedings{zera,
    title = {Scalable Zero-knowledge Proof Made Easy},
    author = {Chengyuan Ma and Mario Mrowka and Udbhav Saxena and Tao B. Schardl and Charles E. Leiserson and Xuhao Chen},
    booktitle = {Proceedings of IEEE International Symposium on High-Performance Computer Architecture},
    series = {HPCA},
    year={2027},
    url={https://chenxuhao.github.io/docs/hpca-2027.pdf},
}
```

---
# The LLVM Compiler Infrastructure

[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/llvm/llvm-project/badge)](https://securityscorecards.dev/viewer/?uri=github.com/llvm/llvm-project)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/8273/badge)](https://www.bestpractices.dev/projects/8273)
[![libc++](https://github.com/llvm/llvm-project/actions/workflows/libcxx-build-and-test.yaml/badge.svg?branch=main&event=schedule)](https://github.com/llvm/llvm-project/actions/workflows/libcxx-build-and-test.yaml?query=event%3Aschedule)

Welcome to the LLVM project!

This repository contains the source code for LLVM, a toolkit for the
construction of highly optimized compilers, optimizers, and run-time
environments.

The LLVM project has multiple components. The core of the project is
itself called "LLVM". This contains all of the tools, libraries, and header
files needed to process intermediate representations and convert them into
object files. Tools include an assembler, disassembler, bitcode analyzer, and
bitcode optimizer.

C-like languages use the [Clang](https://clang.llvm.org/) frontend. This
component compiles C, C++, Objective-C, and Objective-C++ code into LLVM bitcode
-- and from there into object files, using LLVM.

Other components include:
the [libc++ C++ standard library](https://libcxx.llvm.org),
the [LLD linker](https://lld.llvm.org), and more.

## Getting the Source Code and Building LLVM

Consult the
[Getting Started with LLVM](https://llvm.org/docs/GettingStarted.html#getting-the-source-code-and-building-llvm)
page for information on building and running LLVM.

For information on how to contribute to the LLVM project, please take a look at
the [Contributing to LLVM](https://llvm.org/docs/Contributing.html) guide.

## Getting in touch

Join the [LLVM Discourse forums](https://discourse.llvm.org/), [Discord
chat](https://discord.gg/xS7Z362),
[LLVM Office Hours](https://llvm.org/docs/GettingInvolved.html#office-hours) or
[Regular sync-ups](https://llvm.org/docs/GettingInvolved.html#online-sync-ups).

The LLVM project has adopted a [code of conduct](https://llvm.org/docs/CodeOfConduct.html) for
participants to all modes of communication within the project.

## Tapir

For the Tapir compiler IR, cite either the
[Tapir conference paper][SchardlMoLe17] at ACM PPoPP 2017 conference
paper or the [Tapir journal paper][SchardlMoLe19] in ACM TOPC 2019.

Tapir conference paper, ACM PPoPP 2017:
> Tao B. Schardl, William S. Moses, and Charles E. Leiserson. 2017.
> Tapir: Embedding Fork-Join Parallelism into LLVM's Intermediate
> Representation. In Proceedings of the 22nd ACM SIGPLAN Symposium
> on Principles and Practice of Parallel Programming (PPoPP '17).
> 249–265. https://doi.org/10.1145/3018743.3018758

BibTeX:
```bibtex
@inproceedings{SchardlMoLe17,
author = {Schardl, Tao B. and Moses, William S. and Leiserson, Charles E.},
title = {Tapir: Embedding Fork-Join Parallelism into LLVM's Intermediate Representation},
year = {2017},
isbn = {9781450344937},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
url = {https://doi.org/10.1145/3018743.3018758},
doi = {10.1145/3018743.3018758},
booktitle = {Proceedings of the 22nd ACM SIGPLAN Symposium on Principles and Practice of Parallel Programming},
pages = {249–-265},
numpages = {17},
keywords = {control-flow graph, multicore, tapir, openmp, fork-join parallelism, cilk, optimization, serial semantics, llvm, par- allel computing, compiling},
location = {Austin, Texas, USA},
series = {PPoPP '17}
}
```

Journal article about Tapir, ACM TOPC 2019:
> Tao B. Schardl, William S. Moses, and Charles E. Leiserson. 2019.
> Tapir: Embedding Recursive Fork-join Parallelism into LLVM’s
> Intermediate Representation. ACM Transactions on Parallel Computing 6,
> 4, Article 19 (December 2019), 33 pages. https://doi.org/10.1145/3365655

BibTeX:
```bibtex
@article{SchardlMoLe19,
author = {Schardl, Tao B. and Moses, William S. and Leiserson, Charles E.},
title = {Tapir: Embedding Recursive Fork-Join Parallelism into LLVM’s Intermediate Representation},
year = {2019},
issue_date = {December 2019},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
volume = {6},
number = {4},
issn = {2329-4949},
url = {https://doi.org/10.1145/3365655},
doi = {10.1145/3365655},
journal = {ACM Transactions on Parallel Computing},
month = {dec},
articleno = {19},
numpages = {33},
keywords = {compiling, fork-join parallelism, Tapir, control-flow graph, optimization, parallel computing, OpenMP, multicore, Cilk, serial-projection property, LLVM}
}
```

## Acknowledgments

OpenCilk is supported in part by the National Science Foundation,
under grant number CCRI-1925609, and in part by the
[USAF-MIT AI Accelerator](https://aia.mit.edu/), which is sponsored by the
United States Air Force Research Laboratory under Cooperative Agreement
Number FA8750-19-2-1000.

Any opinions, findings, and conclusions or recommendations expressed
in this material are those of the author(s) and should not be
interpreted as representing the official policies or views, either
expressed or implied, of the United states Air Force, the
U.S. Government, or the National Science Foundation.  The
U.S. Government is authorized to reproduce and distribute reprints for
Government purposes notwithstanding any copyright notation herein.

[SchardlLe23]: https://dl.acm.org/doi/10.1145/3572848.3577509
[SchardlMoLe17]: https://dl.acm.org/doi/10.1145/3155284.3018758
[SchardlMoLe19]: https://dl.acm.org/doi/10.1145/3365655
