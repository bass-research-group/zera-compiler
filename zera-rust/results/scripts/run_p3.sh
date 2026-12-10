#!/usr/bin/env bash
# Plonky3 Goldilocks (p3-goldilocks 0.2, asm gated on not(zera)) in Zera loops.
cd "$(dirname "$0")"; export LD_LIBRARY_PATH=$PWD/lib
run() { timeout 600 "$@" 2>&1 | grep -vE '^kit(rt|cuda):'; }
echo "host $(hostname) $(nvidia-smi --query-gpu=name,utilization.gpu --format=csv,noheader) $(date -Is)"
for spec in "fma 20" "fma 22" "fma 24" "inner 22" "inner 24" "inner 25"; do
  set -- $spec; echo "== $1 2^$2"
  echo -n "p3 stock-rustc cpu(serial)  "; run bin/p3-serial $1 cpu $2 3
  echo -n "p3 zera cpu                 "; run bin/p3-zera $1 cpu $2 5
  echo -n "p3 zera gpu                 "; run bin/p3-zera $1 gpu $2 5
  if [ $1 = inner ]; then echo -n "p3 zera gpu grain64         "; GRAIN=64 run bin/p3-zera $1 gpu $2 5; fi
done
