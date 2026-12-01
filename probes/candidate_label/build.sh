#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p build
xcrun -sdk macosx metal -std=metal3.1 -O2 -c kernels.metal -o build/kernels.air
xcrun -sdk macosx metallib build/kernels.air -o build/kernels.metallib
xcrun -sdk macosx clang++ -std=c++20 -O3 -fobjc-arc -Wall -Wextra -dynamiclib label.mm \
    -framework Metal -framework Foundation -o build/liblabel.dylib
