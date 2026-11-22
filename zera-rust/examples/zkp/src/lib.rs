#![allow(unused_unsafe)]
//! Prover kernels over the Goldilocks field, written against the `zera` crate.
//!
//! Each parallel kernel is generic over `const GPU: bool` (GPU = Zera's CUDA
//! lowering, otherwise OpenCilk on the CPU) and has a plain serial reference
//! (`*_serial`) used to check results.

use zera::{par_for, par_for_grain, with_reducer, DisjointMut, Monoid, Target};


// Element access in kernels: unchecked by default; with the `checked`
// feature, ordinary bounds-checked indexing (panics become GPU traps).
#[cfg(not(feature = "checked"))]
macro_rules! at { ($s:expr, $i:expr) => { unsafe { *$s.get_unchecked($i) } } }
#[cfg(feature = "checked")]
macro_rules! at { ($s:expr, $i:expr) => { $s[$i] } }
#[cfg(not(feature = "checked"))]
macro_rules! wr { ($o:expr, $i:expr, $v:expr) => { unsafe { $o.write($i, $v) } } }
#[cfg(feature = "checked")]
macro_rules! wr { ($o:expr, $i:expr, $v:expr) => {{ let i = $i; assert!(i < $o.len()); unsafe { $o.write(i, $v) } }} }
#[cfg(not(feature = "checked"))]
macro_rules! rd { ($o:expr, $i:expr) => { unsafe { $o.read($i) } } }
#[cfg(feature = "checked")]
macro_rules! rd { ($o:expr, $i:expr) => {{ let i = $i; assert!(i < $o.len()); unsafe { $o.read(i) } }} }

// ---------------------------------------------------------------- field ---

pub const P: u64 = 0xffff_ffff_0000_0001;

/// Goldilocks field element; arithmetic is a line-for-line port of Zera's
/// C++ `GoldilockField` (cilk-kitsune/test_goldilocks.cpp).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(transparent)]
pub struct Gl(pub u64);

impl Gl {
    pub const ZERO: Gl = Gl(0);
    pub const ONE: Gl = Gl(1);

    #[inline(always)]
    pub fn add(self, o: Gl) -> Gl {
        let sum = self.0.wrapping_add(o.0);
        Gl(if sum < self.0 || sum < o.0 || sum >= P { sum.wrapping_sub(P) } else { sum })
    }

    #[inline(always)]
    pub fn sub(self, o: Gl) -> Gl {
        let diff = self.0.wrapping_sub(o.0);
        Gl(if diff > self.0 { diff.wrapping_add(P) } else { diff })
    }

    /// Idiomatic Rust: 128-bit product, then the Goldilocks reduction used by
    /// Plonky2/Plonky3 (`reduce128`).
    #[cfg(feature = "u128-mul")]
    #[inline(always)]
    pub fn mul(self, o: Gl) -> Gl {
        const EPSILON: u64 = 0xffff_ffff; // 2^64 - P
        let x = (self.0 as u128) * (o.0 as u128);
        let (x_lo, x_hi) = (x as u64, (x >> 64) as u64);
        let x_hi_hi = x_hi >> 32;
        let x_hi_lo = x_hi & EPSILON;
        let (mut t0, borrow) = x_lo.overflowing_sub(x_hi_hi);
        if borrow {
            t0 = t0.wrapping_sub(EPSILON);
        }
        let t1 = x_hi_lo * EPSILON;
        let (t2, carry) = t0.overflowing_add(t1);
        Gl(t2.wrapping_add(EPSILON * carry as u64))
    }

    #[cfg(not(feature = "u128-mul"))]
    #[inline(always)]
    pub fn mul(self, o: Gl) -> Gl {
        let (a0, a1) = (self.0 as u32 as u64, self.0 >> 32);
        let (b0, b1) = (o.0 as u32 as u64, o.0 >> 32);
        let p0 = a0 * b0;
        let p1 = a0 * b1;
        let p2 = a1 * b0;
        let p3 = a1 * b1;
        let cy = (((p0 >> 32) + (p1 as u32 as u64) + (p2 as u32 as u64)) >> 32) as u32 as u64;
        let x = p0.wrapping_add(p1 << 32).wrapping_add(p2 << 32);
        let y = p3 + (p1 >> 32) + (p2 >> 32) + cy;
        let (c0, c1, c2, c3) = (x as u32 as u64, x >> 32, y as u32 as u64, y >> 32);
        Gl(c0).sub(Gl(c2)).sub(Gl(c3)).add(Gl(c1 << 32).add(Gl(c2 << 32)))
    }

    #[inline(always)]
    pub fn square(self) -> Gl { self.mul(self) }

    pub fn pow(self, mut e: u64) -> Gl {
        let (mut base, mut acc) = (self, Gl::ONE);
        while e > 0 {
            if e & 1 == 1 {
                acc = acc.mul(base);
            }
            base = base.square();
            e >>= 1;
        }
        acc
    }

    pub fn inverse(self) -> Gl { self.pow(P - 2) }

    /// Canonical representative in [0, P).
    pub fn canon(self) -> u64 { if self.0 >= P { self.0 - P } else { self.0 } }
}

/// A primitive n-th root of unity (n a power of two up to 2^32).
pub fn root_of_unity(n: usize) -> Gl {
    assert!(n.is_power_of_two() && n <= 1 << 32);
    Gl(7).pow((P - 1) / n as u64)
}

/// Deterministic pseudo-random field elements (xorshift).
pub fn random_vec(n: usize, seed: u64) -> Vec<Gl> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            Gl(s % P)
        })
        .collect()
}

#[inline(always)]
fn target(gpu: bool) -> Target { if gpu { Target::Gpu } else { Target::Cpu } }

// ------------------------------------------------------------------ NTT ---

/// Twiddles w^0 .. w^(n/2 - 1) for the n-point transform.
pub fn twiddles(n: usize) -> Vec<Gl> {
    let w = root_of_unity(n);
    let mut t = Vec::with_capacity(n / 2);
    let mut cur = Gl::ONE;
    for _ in 0..n / 2 {
        t.push(cur);
        cur = cur.mul(w);
    }
    t
}

#[inline(always)]
fn bitrev(i: usize, log_n: u32) -> usize { i.reverse_bits() >> (usize::BITS - log_n) }

/// Forward radix-2 NTT (decimation in time): `out = NTT(input)`.
/// One parallel loop for the bit-reversal and one per stage.
pub fn ntt<const GPU: bool>(input: &[Gl], out: &mut [Gl], tw: &[Gl]) {
    let n = input.len();
    let log_n = n.trailing_zeros();
    let o = DisjointMut::new(out);
    par_for(target(GPU), 0..n, |i| wr!(o, bitrev(i, log_n), at!(input, i)));
    for s in 0..log_n {
        let half = 1usize << s;
        let tw_shift = log_n - 1 - s; // twiddle index = t * (n / 2^(s+1))
        par_for(target(GPU), 0..n / 2, |j| {
            let t = j & (half - 1);
            let i0 = ((j >> s) << (s + 1)) + t;
            let i1 = i0 + half;
            let w = at!(tw, t << tw_shift);
            let u = rd!(o, i0);
            let v = rd!(o, i1).mul(w);
            wr!(o, i0, u.add(v));
            wr!(o, i1, u.sub(v));
        });
    }
}

pub fn ntt_serial(input: &[Gl], out: &mut [Gl], tw: &[Gl]) {
    let n = input.len();
    let log_n = n.trailing_zeros();
    for i in 0..n {
        out[bitrev(i, log_n)] = input[i];
    }
    for s in 0..log_n {
        let half = 1usize << s;
        for j in 0..n / 2 {
            let t = j & (half - 1);
            let i0 = ((j >> s) << (s + 1)) + t;
            let i1 = i0 + half;
            let w = tw[t << (log_n - 1 - s)];
            let (u, v) = (out[i0], out[i1].mul(w));
            out[i0] = u.add(v);
            out[i1] = u.sub(v);
        }
    }
}

/// O(n^2) DFT, to validate the NTT algorithm itself on small inputs.
pub fn dft_naive(input: &[Gl]) -> Vec<Gl> {
    let n = input.len();
    let w = root_of_unity(n);
    (0..n)
        .map(|k| {
            let wk = w.pow(k as u64);
            let mut acc = Gl::ZERO;
            let mut x = Gl::ONE;
            for a in input {
                acc = acc.add(a.mul(x));
                x = x.mul(wk);
            }
            acc
        })
        .collect()
}

// ------------------------------------------------------- Merkle hashing ---

pub const WIDTH: usize = 8;
const FULL_ROUNDS: usize = 8;
const PARTIAL_ROUNDS: usize = 22;
const ROUNDS: usize = FULL_ROUNDS + PARTIAL_ROUNDS;
const MDS: [u64; WIDTH] = [1, 1, 2, 1, 8, 32, 4, 256];

const fn gen_round_constants() -> [u64; ROUNDS * WIDTH] {
    let mut rc = [0u64; ROUNDS * WIDTH];
    let mut s: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut i = 0;
    while i < ROUNDS * WIDTH {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        rc[i] = s % P;
        i += 1;
    }
    rc
}

/// Round constants. Generated, so this permutation has Poseidon's compute
/// shape (x^7 S-box, 8 full + 22 partial rounds, circulant MDS) but is not a
/// cryptographically vetted Poseidon instance.
pub static RC: [u64; ROUNDS * WIDTH] = gen_round_constants();

#[inline(always)]
fn sbox(x: Gl) -> Gl {
    let x2 = x.square();
    let x4 = x2.square();
    x4.mul(x2).mul(x)
}

#[inline(always)]
pub fn permute(state: &mut [Gl; WIDTH]) {
    for r in 0..ROUNDS {
        for i in 0..WIDTH {
            state[i] = state[i].add(Gl(RC[r * WIDTH + i]));
        }
        let full = r < FULL_ROUNDS / 2 || r >= FULL_ROUNDS / 2 + PARTIAL_ROUNDS;
        if full {
            for x in state.iter_mut() {
                *x = sbox(*x);
            }
        } else {
            state[0] = sbox(state[0]);
        }
        let old = *state;
        for i in 0..WIDTH {
            let mut acc = Gl::ZERO;
            for j in 0..WIDTH {
                acc = acc.add(old[j].mul(Gl(MDS[(j + WIDTH - i) % WIDTH])));
            }
            state[i] = acc;
        }
    }
}

#[inline(always)]
pub fn hash2(l: Gl, r: Gl) -> Gl {
    let mut st = [Gl::ZERO; WIDTH];
    st[0] = l;
    st[1] = r;
    permute(&mut st);
    st[0]
}

/// Merkle root of `leaves` (length a power of two): one parallel loop per
/// tree level. `scratch` must have at least `leaves.len()` elements.
pub fn merkle_root<const GPU: bool>(leaves: &[Gl], scratch: &mut [Gl]) -> Gl {
    let mut n = leaves.len() / 2;
    {
        let out = DisjointMut::new(&mut scratch[..n]);
        par_for(target(GPU), 0..n, |i| wr!(out, i, hash2(at!(leaves, 2 * i), at!(leaves, 2 * i + 1))));
    }
    // Levels ping-pong inside `scratch`: level at [base, base+n), next after it.
    let mut base = 0;
    while n > 1 {
        let (cur, rest) = scratch[base..].split_at_mut(n);
        let out = DisjointMut::new(&mut rest[..n / 2]);
        let cur: &[Gl] = cur;
        par_for(target(GPU), 0..n / 2, |i| wr!(out, i, hash2(at!(cur, 2 * i), at!(cur, 2 * i + 1))));
        base += n;
        n /= 2;
    }
    scratch[base]
}

pub fn merkle_root_serial(leaves: &[Gl]) -> Gl {
    let mut level: Vec<Gl> = leaves.chunks(2).map(|c| hash2(c[0], c[1])).collect();
    while level.len() > 1 {
        level = level.chunks(2).map(|c| hash2(c[0], c[1])).collect();
    }
    level[0]
}

// ---------------------------------------------------------- inner product ---

/// Field-addition monoid for reducers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct GlSum(pub Gl);

impl Monoid for GlSum {
    #[inline(always)]
    fn identity() -> Self { GlSum(Gl::ZERO) }
    #[inline(always)]
    fn combine(&mut self, other: Self) { self.0 = self.0.add(other.0) }
}

/// sum_i a[i] * b[i] with a reducer (the core of a sumcheck round).
pub fn inner_product<const GPU: bool>(a: &[Gl], b: &[Gl]) -> Gl {
    let n = a.len();
    let (GlSum(r), ()) = with_reducer(GlSum(Gl::ZERO), |acc| {
        par_for(target(GPU), 0..n, |i| {
            let p = at!(a, i).mul(at!(b, i));
            acc.update(|s| s.0 = s.0.add(p));
        });
    });
    r
}

/// Same, with a grain size: on the GPU, each thread handles `grain`
/// iterations, so the reducer is merged once per thread, not per element.
pub fn inner_product_grain<const GPU: bool>(a: &[Gl], b: &[Gl], grain: u32) -> Gl {
    let n = a.len();
    let (GlSum(r), ()) = with_reducer(GlSum(Gl::ZERO), |acc| {
        par_for_grain(target(GPU), 0..n, grain, |i| {
            let p = at!(a, i).mul(at!(b, i));
            acc.update(|s| s.0 = s.0.add(p));
        });
    });
    r
}

pub fn inner_product_serial(a: &[Gl], b: &[Gl]) -> Gl {
    a.iter().zip(b).fold(Gl::ZERO, |acc, (x, y)| acc.add(x.mul(*y)))
}

// ---------------------------------------------------------------- timing ---

/// Best wall time (ms) over `reps` runs, after one warm-up run.
pub fn time_best<R>(reps: usize, mut f: impl FnMut() -> R) -> (f64, R) {
    let mut r = f();
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let t = std::time::Instant::now();
        r = f();
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
    }
    (best, r)
}
