#!/bin/sh
# Run after build_ccc_native.sh in the same output directory.
set -eu
out=$1
root=$(cd "$(dirname "$0")/.." && pwd)
metal="$root/src/dnn/modules/metal"
mlx=${MLX_ROOT:-"$JOB/vendor/mlx"}
torch=${ATEN_ROOT:-"$HOME/.venv-mesh-uv/lib/python3.12/site-packages/torch"}
export CCC_CPU_FLAGS=${CCC_CPU_FLAGS:--mcpu=native}
"${CXX:-c++}" -O3 -std=c++20 $CCC_CPU_FLAGS -DNDEBUG -fobjc-arc \
    -c "$metal/ccc_config.mm" -o "$out/ccc_config.o"
"${CXX:-c++}" -O3 -std=c++20 $CCC_CPU_FLAGS -DNDEBUG \
    -I"$root/src/data" -I"$metal" -isystem "$mlx/include" \
    "$root/tools/closure_atlas/ccc_train.cc" "$out/ccc_config.o" \
    "$out/ccc_training.o" "$root/src/data/ccc_integrity.cc" "$out/spectral.o" "$out/jpeg.a" "$out/mpeg.a" \
    -L"$torch/lib" -Wl,-rpath,"$torch/lib" -ltorch_cpu -lc10 \
    -L"$mlx/lib" -Wl,-rpath,"$mlx/lib" -lmlx \
    -framework Metal -framework Foundation -framework Accelerate -lz -o "$out/ccc_train"
