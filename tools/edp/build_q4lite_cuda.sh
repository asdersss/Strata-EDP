#!/bin/sh
# Build strata-q4-lite for this machine and the EDP layout test.
#
#   tools/edp/build_q4lite_cuda.sh
#   Q4LITE_CUDA_ARCH=120 JOBS=24 tools/edp/build_q4lite_cuda.sh
#
# RTX 5090 is sm_120. CUDA 13 is the toolkit that has that architecture.
# A release package that also covers older cards uses the arch list in
# tools/packaging/build_cuda_linux.sh (SHAPE=q4_lite). This script builds
# only the arch you name, into build-q4lite/ at the repo root.
set -eu

repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd -P)
arch=${Q4LITE_CUDA_ARCH:-120}
hw_cvt=0
jobs=${JOBS:-24}
build=${BUILD_DIR:-$repo/build-q4lite}

if [ -x /opt/sglang/bin/ninja ]; then
  PATH="/opt/sglang/bin:$PATH"
  export PATH
fi
if [ -d /usr/local/cuda/bin ]; then
  PATH="/usr/local/cuda/bin:$PATH"
  export PATH
fi

command -v cmake >/dev/null
command -v ninja >/dev/null
command -v nvcc >/dev/null

cudafull=$(nvcc --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -1)
case "$arch" in
  120|120a|120f)
    case "$cudafull" in
      13.*) ;;
      *)
        echo "build_q4lite_cuda.sh: sm_120 needs the CUDA 13 toolkit; nvcc here is ${cudafull:-missing}" >&2
        exit 2
        ;;
    esac
    ;;
esac

# cvt.rn.f16x2.e2m1x2 is an sm_120a / sm_120f instruction. Generic sm_120 keeps the FP16 table.
# Ask for sm_120a when this nvcc accepts it, and keep sm_120 in the same binary as the fallback image.
case "$arch" in
  120a|120f) hw_cvt=1 ;;
  120)
    probe=$(mktemp)
    printf '__global__ void k() {}\n' > "$probe.cu"
    if nvcc -arch=sm_120a -c "$probe.cu" -o "$probe.o" >/dev/null 2>&1; then
      arch="120;120a"
      hw_cvt=1
    fi
    rm -f "$probe" "$probe.cu" "$probe.o"
    ;;
esac

# CUDA 13 packages pass -DQ4LITE_BW_Q4=ON (tools/packaging/build_cuda_linux.sh). That compiles the
# NVIDIA paths in. They stay off until STRATA_NV_Q4=1 or STRATA_BW_Q4=1, so a start with neither
# switch is the stock engine. CUDA 12 packages do not pass the flag.
q4bw=""
case "$cudafull" in
  13.*) q4bw="-DQ4LITE_BW_Q4=ON" ;;
esac

cd "$repo"
cmake -G Ninja -S engine/src/q4lite -B "$build" -DCMAKE_BUILD_TYPE=Release \
  "-DQ4LITE_CUDA_ARCH=$arch" \
  -DQ4LITE_VENDORED_ZSTD=ON \
  -DCMAKE_CXX_FLAGS=-DSTRATA_GGUF_MAIN_DISABLED=1 \
  $q4bw
cmake --build "$build" --target strata-q4-lite q4_edp_format_test -j "$jobs"

"$build/q4_edp_format_test"
said=$("$build/strata-q4-lite" --version | head -n 1)
echo "build_q4lite_cuda.sh: $said"
if [ "$hw_cvt" = 1 ]; then
  echo "build_q4lite_cuda.sh: binary $build/strata-q4-lite (sm_$arch, CUDA $cudafull, sm_120a E2M1 cvt on)"
else
  echo "build_q4lite_cuda.sh: binary $build/strata-q4-lite (sm_$arch, CUDA $cudafull, E2M1 cvt table)"
fi
