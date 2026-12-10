//! zkp-bench KERNEL MODE LOG_N [REPS]
//!   KERNEL: ntt | merkle | inner
//!   MODE:   serial | cpu | gpu
//! Checks the result against the serial reference and prints the best time.

use zera_zkp::*;

#[cfg(zera)]
#[global_allocator]
static ALLOC: zera::ManagedAlloc = zera::ManagedAlloc;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: {} ntt|merkle|inner serial|cpu|gpu LOG_N [REPS]", args[0]);
        std::process::exit(2);
    }
    let (kernel, mode) = (args[1].as_str(), args[2].as_str());
    let log_n: u32 = args[3].parse().unwrap();
    let reps: usize = args.get(4).map_or(5, |s| s.parse().unwrap());
    let n = 1usize << log_n;
    // GRAIN > 1 selects the grain-size variant of the reducer kernel.
    let grain: u32 = std::env::var("GRAIN").ok().map_or(1, |s| s.parse().unwrap());

    let (ms, ok, chk) = match kernel {
        "ntt" => {
            let input = random_vec(n, 1);
            let tw = twiddles(n);
            let mut out = vec![Gl::ZERO; n];
            let (ms, ()) = match mode {
                "serial" => time_best(reps, || ntt_serial(&input, &mut out, &tw)),
                "cpu" => time_best(reps, || ntt::<false>(&input, &mut out, &tw)),
                "gpu" => time_best(reps, || ntt::<true>(&input, &mut out, &tw)),
                _ => panic!("bad mode"),
            };
            let mut reference = vec![Gl::ZERO; n];
            ntt_serial(&input, &mut reference, &tw);
            let mut ok = out.iter().zip(&reference).all(|(a, b)| a.canon() == b.canon());
            if log_n <= 10 {
                // validate the algorithm itself against the definition
                let d = dft_naive(&input);
                ok &= reference.iter().zip(&d).all(|(a, b)| a.canon() == b.canon());
            }
            (ms, ok, out.iter().fold(0u64, |c, x| c.wrapping_mul(31).wrapping_add(x.canon())))
        }
        "merkle" => {
            let leaves = random_vec(n, 2);
            let mut scratch = vec![Gl::ZERO; n];
            let (ms, root) = match mode {
                "serial" => time_best(reps, || merkle_root_serial(&leaves)),
                "cpu" => time_best(reps, || merkle_root::<false>(&leaves, &mut scratch)),
                "gpu" => time_best(reps, || merkle_root::<true>(&leaves, &mut scratch)),
                _ => panic!("bad mode"),
            };
            (ms, root.canon() == merkle_root_serial(&leaves).canon(), root.canon())
        }
        "inner" => {
            let (a, b) = (random_vec(n, 3), random_vec(n, 4));
            let (ms, r) = match mode {
                "serial" => time_best(reps, || inner_product_serial(&a, &b)),
                "cpu" if grain > 1 => time_best(reps, || inner_product_grain::<false>(&a, &b, grain)),
                "gpu" if grain > 1 => time_best(reps, || inner_product_grain::<true>(&a, &b, grain)),
                "cpu" => time_best(reps, || inner_product::<false>(&a, &b)),
                "gpu" => time_best(reps, || inner_product::<true>(&a, &b)),
                _ => panic!("bad mode"),
            };
            (ms, r.canon() == inner_product_serial(&a, &b).canon(), r.canon())
        }
        _ => panic!("bad kernel"),
    };
    println!("{kernel} {mode} n=2^{log_n}: {ms:.3} ms {} chk={chk:016x}", if ok { "PASS" } else { "FAIL" });
    std::process::exit((!ok) as i32);
}
