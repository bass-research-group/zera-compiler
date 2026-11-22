//! Sum of squares on the GPU with a reducer.
use zera::{par_for, with_reducer, Sum, Target};

#[cfg(zera)]
#[global_allocator]
static ALLOC: zera::ManagedAlloc = zera::ManagedAlloc;

fn main() {
    let n: usize = std::env::args().nth(1).map_or(1 << 24, |s| s.parse().unwrap());
    let v: Vec<u64> = (0..n as u64).collect();
    let (Sum(total), ()) = with_reducer(Sum(0u64), |sum| {
        let v = &v[..];
        par_for(Target::Gpu, 0..n, |i| sum.update(|s| s.0 = s.0.wrapping_add(v[i].wrapping_mul(v[i]))));
    });
    let expect = v.iter().fold(0u64, |acc, &x| acc.wrapping_add(x.wrapping_mul(x)));
    let ok = total == expect;
    println!("sumsq n={n}: {total} vs {expect}: {}", if ok { "PASS" } else { "FAIL" });
    std::process::exit((!ok) as i32);
}
