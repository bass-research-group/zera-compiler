#!/usr/bin/env bash
# Build the ZeraRustTapirify pass plugin against a Zera (Kitsune fork) build.
#   ZERA_KITSUNE=/path/to/zera/build pass/build.sh
set -euo pipefail
: "${ZERA_KITSUNE:?set ZERA_KITSUNE to the Zera/Kitsune build directory}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CXX="${CXX:-c++}"
# The plugin must match the LLVM headers and ABI-breaking-checks setting of
# the build it is loaded into; llvm-config reports both.
"$CXX" $("$ZERA_KITSUNE/bin/llvm-config" --cxxflags) -std=c++17 -O2 -g -fPIC -shared \
  "$here/ZeraRustTapirify.cpp" -o "$here/ZeraRustTapirify.so"
echo "built $here/ZeraRustTapirify.so"
