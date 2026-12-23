#!/bin/sh
# Build the vendored Basalt DeepSeek-V4.1-Flash engine for sm_120.
# Needs: cmake 3.24+, ninja or make, GCC 13+, CUDA nvcc 13.0+.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname "$0")/../.." && pwd)
SRC="$ROOT/engine/third_party/basalt"
BUILD="${STRATA_DSV41_BUILD:-$ROOT/build-dsv41}"
ARCH="${CMAKE_CUDA_ARCHITECTURES:-120}"

if [ ! -f "$SRC/CMakeLists.txt" ]; then
  echo "vendored basalt is missing: $SRC" >&2
  exit 1
fi

# Basalt builds src/kernels/cpu/nvfp4_avx2_vnni.cpp with -mavxvnniint8.
# Ubuntu 22.04 binutils 2.38 rejects vpdpbssd; fail before the long CUDA compile.
if command -v as >/dev/null 2>&1; then
  _as_tmp=$(mktemp)
  if ! printf '.text\nvpdpbssd %%ymm0, %%ymm1, %%ymm2\n' | as -o "$_as_tmp" >/dev/null 2>&1; then
    rm -f "$_as_tmp"
    echo "assembler cannot build vpdpbssd: $(command -v as) ($(as --version | head -1))" >&2
    echo "Put a newer as first on PATH. Ubuntu 22.04 binutils 2.38 is too old." >&2
    exit 1
  fi
  rm -f "$_as_tmp"
fi

GEN=""
if command -v ninja >/dev/null 2>&1; then
  GEN="-G Ninja"
fi

CC_BIN="${CC:-}"
CXX_BIN="${CXX:-}"
CUDA_HOST="${CUDAHOSTCXX:-}"
if [ -z "$CXX_BIN" ] && command -v g++-13 >/dev/null 2>&1; then
  CC_BIN="${CC_BIN:-gcc-13}"
  CXX_BIN="g++-13"
  CUDA_HOST="${CUDA_HOST:-g++-13}"
fi

set -- cmake -S "$SRC" -B "$BUILD" $GEN \
  -DCMAKE_BUILD_TYPE=Release \
  -DBASALT_MODELS=deepseek41 \
  -DBASALT_PYTHON_ENV=OFF \
  -DBUILD_TESTING=OFF \
  -DCMAKE_CUDA_ARCHITECTURES="$ARCH"
if [ -n "$CC_BIN" ]; then
  set -- "$@" -DCMAKE_C_COMPILER="$CC_BIN"
fi
if [ -n "$CXX_BIN" ]; then
  set -- "$@" -DCMAKE_CXX_COMPILER="$CXX_BIN"
fi
if [ -n "$CUDA_HOST" ]; then
  set -- "$@" -DCMAKE_CUDA_HOST_COMPILER="$CUDA_HOST"
fi
if [ -n "${CUDACXX:-}" ]; then
  set -- "$@" -DCMAKE_CUDA_COMPILER="$CUDACXX"
elif [ -x /usr/local/cuda/bin/nvcc ]; then
  set -- "$@" -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
fi

"$@"
cmake --build "$BUILD" -j "${STRATA_DSV41_JOBS:-}"
echo "engine: $SRC/bin/basalt"
"$SRC/bin/basalt" --version
