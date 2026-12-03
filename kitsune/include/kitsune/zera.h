//===--- zera.h - Zera C++ source interface ---------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_ZERA_H
#define KITSUNE_ZERA_H

#include <stddef.h>
#include <stdint.h>

// Use these spellings with -fopencilk or -fzera.
#define parallel_for _Cilk_for
#define par_reducer _Hyperobject

namespace zera {
namespace detail {
extern "C" void *__kitcuda_block_shared(uint64_t Bytes);
} // namespace detail
} // namespace zera

// Obtain raw storage in the current CUDA block's static shared memory.
// Call from a GPU-targeted loop with -fzera. Count must be a compile-time
// constant so the CUDA lowering can size the allocation.
template <typename T>
[[clang::always_inline]] inline T *tile_alloc(size_t Count) {
  static_assert(alignof(T) <= 16,
                "tile_alloc supports element alignment up to 16 bytes");
  return static_cast<T *>(
      zera::detail::__kitcuda_block_shared(Count * sizeof(T)));
}

#endif // KITSUNE_ZERA_H
