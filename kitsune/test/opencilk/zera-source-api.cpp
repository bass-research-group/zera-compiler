// REQUIRES: system-linux
// RUN: %clangxx -fopencilk -O2 %s -o %t
// RUN: env CILK_NWORKERS=2 %t

#include <zera.h>

static void zero(void *Value) { *static_cast<unsigned *>(Value) = 0; }

static void add(void *Left, void *Right) {
  *static_cast<unsigned *>(Left) += *static_cast<unsigned *>(Right);
}

int main() {
  constexpr unsigned N = 1024;
  unsigned par_reducer(zero, add) Sum = 19;
  parallel_for (unsigned I = 0; I < N; ++I)
    Sum += I;
  return Sum == 19 + N * (N - 1) / 2 ? 0 : 1;
}
