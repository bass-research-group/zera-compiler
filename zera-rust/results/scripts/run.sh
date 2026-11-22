#!/usr/bin/env bash
# Rust vs C++ through Zera. Run from the bundle directory.
cd "$(dirname "$0")"
export LD_LIBRARY_PATH=$PWD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
R=bin/zkp-rust-serial; Z=bin/zkp-rust-zera; C=bin/zkp-cxx-zera
run() { timeout 600 "$@" 2>&1 | grep -vE '^kit(rt|cuda):'; }
echo "host $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) $(date -Is)"
for spec in "ntt 20" "ntt 22" "ntt 24" "merkle 14" "merkle 16" "merkle 18" "inner 22" "inner 24" "inner 25"; do
  set -- $spec
  echo "== $1 2^$2"
  if ! { [ "$1" = merkle ] && [ "$2" -ge 18 ]; }; then echo -n "rust-serial "; run $R $1 serial $2 3; fi
  for m in cpu gpu; do
    echo -n "rust-zera   "; run $Z $1 $m $2 5
    echo -n "cxx-zera    "; run $C $1 $m $2 5
  done
done
