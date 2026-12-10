#!/usr/bin/env python3
"""Reproduce Fig. 4(a) (Shockwave) on one machine, like zksnarks/benchmarks/benchmark.py
(same binaries, timers, environment variables and warm-up), without pandas.

  run_fig4a.py --types rust-serial,serial,rust,opencilk,kitsune,cuda --runs 5 --out results.csv

Types (paper curve):
  rust-serial  Rust (serial)          shockwave/target/release/snark, RAYON_NUM_THREADS=1
  serial       C++ port (serial)      zksnarks/<build>/cu-zksnark, CILK_NWORKERS=1
  rust         Rust (parallel)        shockwave snark (Rayon)
  opencilk     Zera CPU               zksnarks/<build>/cu-zksnark
  kitsune      Zera GPU               zksnarks/build_kitsune/cu-zksnark
  cuda         Handwritten CUDA       zksnarks/<build>/cu-zksnark, SPARTAN_CUDA=1
  rust-zera-serial / -cpu / -gpu      Rust Shockwave ported to zera-rust, built with
                                      cargo-zera (--rust-zera-bin), ZERA_TARGET=serial|cpu|gpu
Timers: "spartan_prove (Xs," for C++, "SNARK::prove X(s|ms)" for Rust (as utils.py).
"""
import argparse, csv, os, re, subprocess, sys, time
from pathlib import Path

HOME = Path.home()
ZK = HOME / "proj/zksnarks"
SHOCKWAVE = HOME / "proj/shockwave/target/release/snark"

CPP_TIMER = re.compile(r"spartan_prove \((?P<t>\d+\.\d+)s,")
RUST_TIMER = re.compile(r"SNARK::prove\s*(?P<t>\d+\.\d+)(?P<u>s|ms|us|ns)")
UNIT = {"s": 1, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}


def spec(t, args):
    cpp = [str(ZK / args.build / "cu-zksnark"), "test", "Spartan proof"]
    return {
        "rust-serial": ([str(SHOCKWAVE)], {"RAYON_NUM_THREADS": "1"}, RUST_TIMER),
        "rust": ([str(SHOCKWAVE)], {}, RUST_TIMER),
        "serial": (cpp, {"CILK_NWORKERS": "1"}, CPP_TIMER),
        "opencilk": (cpp, {}, CPP_TIMER),
        "cuda": (cpp, {"SPARTAN_CUDA": "1"}, CPP_TIMER),
        "kitsune": ([str(ZK / "build_kitsune/cu-zksnark"), "test", "Spartan proof"], {}, CPP_TIMER),
        "rust-zera-serial": ([args.rust_zera_bin], {"ZERA_TARGET": "serial"}, RUST_TIMER),
        "rust-zera-cpu": ([args.rust_zera_bin], {"ZERA_TARGET": "cpu"}, RUST_TIMER),
        "rust-zera-gpu": ([args.rust_zera_bin], {"ZERA_TARGET": "gpu"}, RUST_TIMER),
    }[t]


def run_once(t, n, args):
    cmd, env, timer = spec(t, args)
    env = os.environ | env | {"SPARTAN_N": str(n)}
    for attempt in range(2):  # benchmark.py retries a failed run once
        p = subprocess.run(cmd, env=env, capture_output=True, text=True,
                           cwd=ZK if cmd[0].startswith(str(ZK)) else None, timeout=3600)
        out = re.sub(r"\x1b\[[0-9;]*[mK]", "", p.stdout + p.stderr)
        times = [float(m["t"]) * UNIT.get(m.groupdict().get("u") or "s", 1) for m in timer.finditer(out)]
        ok = p.returncode == 0 and times and ("passed" in out or timer is RUST_TIMER)
        if ok:
            return sum(times) / len(times), out
        time.sleep(1)
    sys.exit(f"{t} n={n} failed (rc={p.returncode}):\n{out[-2000:]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--types", required=True)
    ap.add_argument("--min-n", type=int, default=16)
    ap.add_argument("--max-n", type=int, default=21)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--warmups", type=int, default=3)
    ap.add_argument("--build", default="build_cxh")
    ap.add_argument("--rust-zera-bin", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    new = not Path(args.out).exists()
    with open(args.out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["type", "n", "run", "prove_s", "host", "timestamp"])
        for t in args.types.split(","):
            for _ in range(args.warmups):
                run_once(t, 20, args)
            for n in range(args.min_n, args.max_n + 1):
                for r in range(args.runs):
                    s, _ = run_once(t, n, args)
                    w.writerow([t, n, r, f"{s:.6f}", os.uname().nodename, time.strftime("%Y-%m-%dT%H:%M:%S")])
                    f.flush()
                    print(f"{t} n=2^{n} run {r}: {s:.4f}s", flush=True)


if __name__ == "__main__":
    main()
