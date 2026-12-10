// C++ (OpenCilk) versions of the Rust kernels in examples/zkp, for comparing
// the Rust and C++ front ends through the same Zera back end.
//
//   zkp-cxx KERNEL MODE LOG_N [REPS]    KERNEL: ntt|merkle|inner  MODE: cpu|gpu
//
// GPU variants are marked __attribute__((annotate("zera_gpu"))); the
// zera-tag-gpu-loops pass gives their cilk_for loops tapir.loop.target=cuda
// (what [[tapir::target("cuda")]] does in Zera's own front end).

#include <cilk/cilk.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr uint64_t P = 0xffffffff00000001ull;

// Same arithmetic as Zera's GoldilockField (cilk-kitsune/test_goldilocks.cpp).
struct Gl {
  uint64_t v;
  static inline Gl add(Gl a, Gl b) {
    uint64_t s = a.v + b.v;
    return {s < a.v || s < b.v || s >= P ? s - P : s};
  }
  static inline Gl sub(Gl a, Gl b) {
    uint64_t d = a.v - b.v;
    return {d > a.v ? d + P : d};
  }
  static inline Gl mul(Gl a, Gl b) {
    const uint32_t a0 = a.v, a1 = a.v >> 32, b0 = b.v, b1 = b.v >> 32;
    const uint64_t p0 = uint64_t(a0) * b0, p1 = uint64_t(a0) * b1,
                   p2 = uint64_t(a1) * b0, p3 = uint64_t(a1) * b1;
    const uint32_t cy = ((p0 >> 32) + uint32_t(p1) + uint32_t(p2)) >> 32;
    const uint64_t x = p0 + (p1 << 32) + (p2 << 32),
                   y = p3 + (p1 >> 32) + (p2 >> 32) + cy;
    const uint32_t c0 = x, c1 = x >> 32, c2 = y, c3 = y >> 32;
    return add(sub(sub(Gl{c0}, Gl{c2}), Gl{c3}),
               add(Gl{uint64_t(c1) << 32}, Gl{uint64_t(c2) << 32}));
  }
  static Gl pow(Gl b, uint64_t e) {
    Gl acc{1};
    while (e) {
      if (e & 1) acc = mul(acc, b);
      b = mul(b, b);
      e >>= 1;
    }
    return acc;
  }
  uint64_t canon() const { return v >= P ? v - P : v; }
};

static std::vector<Gl> random_vec(size_t n, uint64_t seed) {
  std::vector<Gl> out(n);
  uint64_t s = seed | 1;
  for (auto &x : out) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    x = Gl{s % P};
  }
  return out;
}

static std::vector<Gl> twiddles(size_t n) {
  Gl w = Gl::pow(Gl{7}, (P - 1) / n), cur{1};
  std::vector<Gl> t(n / 2);
  for (auto &x : t) { x = cur; cur = Gl::mul(cur, w); }
  return t;
}

static inline size_t bitrev(size_t i, unsigned log_n) {
  return __builtin_bitreverse64(i) >> (64 - log_n);
}

// ---- Poseidon-shaped permutation (same constants as the Rust version) ----
static constexpr int WIDTH = 8, FULL = 8, PARTIAL = 22, ROUNDS = FULL + PARTIAL;
static constexpr uint64_t MDS[WIDTH] = {1, 1, 2, 1, 8, 32, 4, 256};
struct RoundConstants {
  uint64_t c[ROUNDS * WIDTH];
  constexpr RoundConstants() : c{} {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    for (int i = 0; i < ROUNDS * WIDTH; i++) {
      s ^= s << 13; s ^= s >> 7; s ^= s << 17;
      c[i] = s % P;
    }
  }
};
static constexpr RoundConstants RC{};

static inline Gl sbox(Gl x) {
  Gl x2 = Gl::mul(x, x), x4 = Gl::mul(x2, x2);
  return Gl::mul(Gl::mul(x4, x2), x);
}
static inline Gl hash2(Gl l, Gl r) {
  Gl st[WIDTH] = {l, r};
  for (int i = 2; i < WIDTH; i++) st[i] = Gl{0};
  for (int rd = 0; rd < ROUNDS; rd++) {
    for (int i = 0; i < WIDTH; i++) st[i] = Gl::add(st[i], Gl{RC.c[rd * WIDTH + i]});
    bool full = rd < FULL / 2 || rd >= FULL / 2 + PARTIAL;
    if (full) for (int i = 0; i < WIDTH; i++) st[i] = sbox(st[i]);
    else st[0] = sbox(st[0]);
    Gl old[WIDTH];
    for (int i = 0; i < WIDTH; i++) old[i] = st[i];
    for (int i = 0; i < WIDTH; i++) {
      Gl acc{0};
      for (int j = 0; j < WIDTH; j++)
        acc = Gl::add(acc, Gl::mul(old[j], Gl{MDS[(j + WIDTH - i) % WIDTH]}));
      st[i] = acc;
    }
  }
  return st[0];
}

static void zero_u64(void *v) { *static_cast<uint64_t *>(v) = 0; }
static void add_u64(void *l, void *r) {
  auto *a = static_cast<uint64_t *>(l);
  *a = Gl::add(Gl{*a}, Gl{*static_cast<uint64_t *>(r)}).v;
}

#define DEFINE_KERNELS(SUFFIX, ATTR)                                           \
  ATTR void ntt_##SUFFIX(const Gl *in, Gl *out, const Gl *tw, size_t n) {     \
    unsigned log_n = __builtin_ctzll(n);                                       \
    cilk_for(size_t i = 0; i < n; i++) out[bitrev(i, log_n)] = in[i];          \
    for (unsigned s = 0; s < log_n; s++) {                                     \
      size_t half = size_t(1) << s;                                            \
      unsigned tw_shift = log_n - 1 - s;                                       \
      cilk_for(size_t j = 0; j < n / 2; j++) {                                 \
        size_t t = j & (half - 1);                                             \
        size_t i0 = ((j >> s) << (s + 1)) + t, i1 = i0 + half;                 \
        Gl w = tw[t << tw_shift];                                              \
        Gl u = out[i0], v = Gl::mul(out[i1], w);                               \
        out[i0] = Gl::add(u, v);                                               \
        out[i1] = Gl::sub(u, v);                                               \
      }                                                                        \
    }                                                                          \
  }                                                                            \
  ATTR Gl merkle_##SUFFIX(const Gl *leaves, Gl *scratch, size_t n_leaves) {    \
    size_t n = n_leaves / 2;                                                   \
    cilk_for(size_t i = 0; i < n; i++)                                         \
        scratch[i] = hash2(leaves[2 * i], leaves[2 * i + 1]);                  \
    size_t base = 0;                                                           \
    while (n > 1) {                                                            \
      const Gl *cur = scratch + base;                                          \
      Gl *nxt = scratch + base + n;                                            \
      cilk_for(size_t i = 0; i < n / 2; i++)                                   \
          nxt[i] = hash2(cur[2 * i], cur[2 * i + 1]);                          \
      base += n;                                                               \
      n /= 2;                                                                  \
    }                                                                          \
    return scratch[base];                                                      \
  }                                                                            \
  ATTR Gl inner_##SUFFIX(const Gl *a, const Gl *b, size_t n) {                 \
    uint64_t cilk_reducer(zero_u64, add_u64) acc = 0;                          \
    cilk_for(size_t i = 0; i < n; i++) acc =                                   \
        Gl::add(Gl{acc}, Gl::mul(a[i], b[i])).v;                               \
    return Gl{acc};                                                            \
  }                                                                            \
  /* Grain-size variant: n/grain threads, each striding over grain items. */   \
  ATTR Gl innerg_##SUFFIX(const Gl *a, const Gl *b, size_t n, size_t grain) {  \
    uint64_t cilk_reducer(zero_u64, add_u64) acc = 0;                          \
    size_t threads = (n + grain - 1) / grain;                                  \
    cilk_for(size_t t = 0; t < threads; t++) {                                 \
      for (size_t i = t; i < n; i += threads)                                  \
        acc = Gl::add(Gl{acc}, Gl::mul(a[i], b[i])).v;                         \
    }                                                                          \
    return Gl{acc};                                                            \
  }

DEFINE_KERNELS(cpu, )
DEFINE_KERNELS(gpu, __attribute__((annotate("zera_gpu"))))

template <typename F> static double time_best(int reps, F f) {
  f();
  double best = 1e30;
  for (int r = 0; r < reps; r++) {
    auto t = std::chrono::steady_clock::now();
    f();
    best = std::fmin(best, std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t).count());
  }
  return best;
}

int main(int argc, char **argv) {
  if (argc < 4) {
    fprintf(stderr, "usage: %s ntt|merkle|inner cpu|gpu LOG_N [REPS]\n", argv[0]);
    return 2;
  }
  const char *kernel = argv[1];
  bool gpu = !strcmp(argv[2], "gpu");
  unsigned log_n = atoi(argv[3]);
  int reps = argc > 4 ? atoi(argv[4]) : 5;
  size_t n = size_t(1) << log_n;
  double ms = 0;
  bool ok = false;
  uint64_t chk = 0;

  if (!strcmp(kernel, "ntt")) {
    auto in = random_vec(n, 1), tw = twiddles(n);
    std::vector<Gl> out(n), ref(n);
    ms = time_best(reps, [&] { (gpu ? ntt_gpu : ntt_cpu)(in.data(), out.data(), tw.data(), n); });
    ntt_cpu(in.data(), ref.data(), tw.data(), n);
    ok = true;
    for (size_t i = 0; i < n; i++) ok &= out[i].canon() == ref[i].canon();
    for (size_t i = 0; i < n; i++) chk = chk * 31 + out[i].canon();
  } else if (!strcmp(kernel, "merkle")) {
    auto leaves = random_vec(n, 2);
    std::vector<Gl> scratch(n), scratch2(n);
    Gl root{};
    ms = time_best(reps, [&] { root = (gpu ? merkle_gpu : merkle_cpu)(leaves.data(), scratch.data(), n); });
    ok = root.canon() == merkle_cpu(leaves.data(), scratch2.data(), n).canon();
    chk = root.canon();
  } else if (!strcmp(kernel, "inner")) {
    auto a = random_vec(n, 3), b = random_vec(n, 4);
    Gl r{};
    const char *g = getenv("GRAIN");
    size_t grain = g ? strtoull(g, nullptr, 10) : 1;
    if (grain > 1)
      ms = time_best(reps, [&] { r = (gpu ? innerg_gpu : innerg_cpu)(a.data(), b.data(), n, grain); });
    else
      ms = time_best(reps, [&] { r = (gpu ? inner_gpu : inner_cpu)(a.data(), b.data(), n); });
    Gl s{0};
    for (size_t i = 0; i < n; i++) s = Gl::add(s, Gl::mul(a[i], b[i]));
    ok = r.canon() == s.canon();
    chk = r.canon();
  }
  printf("%s %s n=2^%u: %.3f ms %s chk=%016llx\n", kernel, gpu ? "gpu" : "cpu", log_n, ms, ok ? "PASS" : "FAIL", (unsigned long long)chk);
  return !ok;
}
