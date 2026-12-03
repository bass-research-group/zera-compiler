#include <cstdio>

extern "C" void transform(unsigned *output, const unsigned *input,
                          unsigned blocks);

int main() {
  constexpr unsigned blocks = 11;
  // Match the width in kitsune/test/cuda/zera-tile-alloc.cpp.
  constexpr unsigned width = 96;
  constexpr unsigned count = blocks * width;
  constexpr unsigned sentinel = 0xdeadbeef;
  auto *input = new unsigned[count * 2];
  auto *output = new unsigned[count * 3];
  for (unsigned i = 0; i < count * 2; ++i)
    input[i] = 5 * i + 17;
  for (unsigned i = 0; i < count * 3; ++i)
    output[i] = sentinel;

  transform(output, input, blocks);

  bool passed = true;
  for (unsigned i = 0; i < count; ++i) {
    unsigned block = i / width;
    unsigned reversed = block * width + (width - 1 - i % width);
    unsigned expected = input[reversed * 2] + block;
    if (output[i * 3] != expected || output[i * 3 + 1] != sentinel ||
        output[i * 3 + 2] != sentinel) {
      std::fprintf(stderr, "Tile mismatch in block %u at index %u\n", block,
                   i % width);
      passed = false;
      break;
    }
  }

  delete[] output;
  delete[] input;
  return passed ? 0 : 1;
}
