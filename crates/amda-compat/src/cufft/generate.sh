#!/bin/sh
set -eu
cd "$(dirname "$0")"
for t in float double; do
    clang++ -x cuda --cuda-device-only -nocudainc -nocudalib --cuda-gpu-arch=sm_80 -O3 -DREAL=$t -S kernels.cu -o "$t.ptx"
done
