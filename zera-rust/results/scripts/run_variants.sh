#!/usr/bin/env bash
# Idiomatic-Rust variants: default (unchecked indexing, 32-bit-limb mul),
# bounds-checked indexing, and u128 multiplication (Plonky3-style reduce128).
cd "$(dirname "$0")"; export LD_LIBRARY_PATH=$PWD/lib
run() { timeout 600 "$@" 2>&1 | grep -vE '^kit(rt|cuda):'; }
echo "host $(hostname) $(nvidia-smi --query-gpu=name,utilization.gpu --format=csv,noheader) $(date -Is)"
for spec in "ntt 22" "ntt 24" "merkle 16" "merkle 18" "inner 24" "inner 25"; do
  set -- $spec; echo "== $1 2^$2"
  for v in "" -checked -u128-mul; do
    for m in cpu gpu; do echo -n "rust${v:-  -default} "; run bin/zkp-rust-zera$v $1 $m $2 5; done
    if [ "$1" = inner ]; then echo -n "rust${v:-  -default} g64 "; GRAIN=64 run bin/zkp-rust-zera$v $1 gpu $2 5; fi
  done
done
