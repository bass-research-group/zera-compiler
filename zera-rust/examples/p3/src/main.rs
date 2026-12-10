//! Plonky3's Goldilocks field (crate `p3-goldilocks`, unmodified API) inside
//! Zera parallel loops: a field inner product (reducer) and an element-wise
//! multiply-add chain.
//!
//!   p3-bench inner|fma cpu|gpu LOG_N [REPS]     (GRAIN=g for the reducer)

use p3_field::{AbstractField, PrimeField64};
use p3_goldilocks::Goldilocks;
use zera::{par_for, par_for_grain, with_reducer, DisjointMut, Monoid, Target};

#[cfg(zera)]
#[global_allocator]
static ALLOC: zera::ManagedAlloc = zera::ManagedAlloc;

#[derive(Clone, Copy)]
#[repr(transparent)]
struct FSum(Goldilocks);

impl Monoid for FSum {
    #[inline(always)]
    fn identity() -> Self { FSum(Goldilocks::zero()) }
    #[inline(always)]
    fn combine(&mut self, other: Self) { self.0 += other.0 }
}

#[inline(always)]
fn target(gpu: bool) -> Target { if gpu { Target::Gpu } else { Target::Cpu } }

fn inner<const GPU: bool>(a: &[Goldilocks], b: &[Goldilocks], grain: u32) -> Goldilocks {
    let (FSum(r), ()) = with_reducer(FSum(Goldilocks::zero()), |acc| {
        par_for_grain(target(GPU), 0..a.len(), grain, |i| {
            let p = a[i] * b[i];
            acc.update(|s| s.0 += p);
        });
    });
    r
}

/// out[i] = (((c[i] * a[i] + b[i]) * a[i] + b[i]) ...), ROUNDS times, so the
/// kernel is compute-bound on field multiplication.
const ROUNDS: usize = 32;
fn fma<const GPU: bool>(a: &[Goldilocks], b: &[Goldilocks], c: &[Goldilocks], out: &mut [Goldilocks]) {
    let o = DisjointMut::new(out);
    par_for(target(GPU), 0..a.len(), |i| {
        let (x, y) = (a[i], b[i]);
        let mut acc = c[i];
        for _ in 0..ROUNDS {
            acc = acc * x + y;
        }
        assert!(i < o.len());
        unsafe { o.write(i, acc) };
    });
}

fn random_vec(n: usize, seed: u64) -> Vec<Goldilocks> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            Goldilocks::from_wrapped_u64(s)
        })
        .collect()
}

fn time_best<R>(reps: usize, mut f: impl FnMut() -> R) -> (f64, R) {
    let mut r = f();
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let t = std::time::Instant::now();
        r = f();
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
    }
    (best, r)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (kernel, gpu) = (args[1].as_str(), args[2] == "gpu");
    let log_n: u32 = args[3].parse().unwrap();
    let reps: usize = args.get(4).map_or(5, |s| s.parse().unwrap());
    let grain: u32 = std::env::var("GRAIN").ok().map_or(1, |s| s.parse().unwrap());
    let n = 1usize << log_n;
    let (a, b, c) = (random_vec(n, 3), random_vec(n, 4), random_vec(n, 5));
    let (ms, ok, chk) = match kernel {
        "inner" => {
            let (ms, r) = if gpu {
                time_best(reps, || inner::<true>(&a, &b, grain))
            } else {
                time_best(reps, || inner::<false>(&a, &b, grain))
            };
            let s = a.iter().zip(&b).fold(Goldilocks::zero(), |s, (x, y)| s + *x * *y);
            (ms, r == s, r.as_canonical_u64())
        }
        "fma" => {
            let mut out = vec![Goldilocks::zero(); n];
            let (ms, ()) = if gpu {
                time_best(reps, || fma::<true>(&a, &b, &c, &mut out))
            } else {
                time_best(reps, || fma::<false>(&a, &b, &c, &mut out))
            };
            let ok = (0..n).all(|i| {
                let mut acc = c[i];
                for _ in 0..ROUNDS {
                    acc = acc * a[i] + b[i];
                }
                acc == out[i]
            });
            (ms, ok, out.iter().fold(0u64, |h, x| h.wrapping_mul(31).wrapping_add(x.as_canonical_u64())))
        }
        _ => panic!("bad kernel"),
    };
    println!("p3-{kernel} {} n=2^{log_n}: {ms:.3} ms {} chk={chk:016x}",
             if gpu { "gpu" } else { "cpu" }, if ok { "PASS" } else { "FAIL" });
    std::process::exit((!ok) as i32);
}
