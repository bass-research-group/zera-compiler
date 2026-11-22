#!/usr/bin/env bash
# Rust vs C++ through Zera on fatality (20-core CPU, GTX 1080 Ti sm_61).
cd "$(dirname "$0")/.."
R=./target/release/zkp-bench      # stock rustc 1.86, serial reference
Z=./target/zera/release/zkp-bench # Rust through Zera
C=./target/cxx/zkp-cxx            # C++ (OpenCilk front end) through Zera
run() { timeout 600 "$@" 2>&1 | grep -vE '^kit(rt|cuda):'; }
for spec in "ntt 20" "ntt 22" "merkle 14" "merkle 16" "inner 22" "inner 24"; do
  set -- $spec
  echo "== $1 2^$2"
  echo -n "rust-serial "; run $R $1 serial $2 3
  for m in cpu gpu; do
    echo -n "rust-zera   "; run $Z $1 $m $2 5
    echo -n "cxx-zera    "; run $C $1 $m $2 5
  done
done
