#!/bin/sh
# Linux only. This test needs a C++17 compiler and no Python packages.
set -eu
umask 077
root=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
build=$(mktemp -d)
trap 'rm -f "$build/sampler.so" "$build/check"; rmdir "$build"' EXIT
compiler=${CXX:-c++}
"$compiler" -std=c++17 -O3 -fPIC -fno-fast-math -ffp-contract=off -shared \
    "$root/tool/sampler.cpp" -o "$build/sampler.so"
"$compiler" -std=c++17 -O2 "$root/tests/kernel_check.cpp" \
    -L"$build" -l:sampler.so -Wl,-rpath,'$ORIGIN' -o "$build/check"
"$build/check"
