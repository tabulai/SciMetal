#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
xcrun -sdk macosx metal -std=metal3.1 -O2 -fno-fast-math -c kernels.metal -o build/kernels.air
xcrun -sdk macosx metallib build/kernels.air -o build/kernels.metallib
xcrun -sdk macosx clang++ -std=c++20 -O2 -Wall -Wextra -fobjc-arc -dynamiclib voigt.mm \
    -framework Foundation -framework Metal -o build/voigt.dylib
