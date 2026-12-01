#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
xcrun -sdk macosx metal -std=metal3.1 -O2 -c edt.metal -o build/edt.air
xcrun -sdk macosx metallib build/edt.air -o build/edt.metallib
xcrun -sdk macosx clang++ -std=c++20 -O3 -Wall -Wextra -fobjc-arc -dynamiclib \
    edt.mm -framework Metal -framework Foundation -o build/libedt.dylib
