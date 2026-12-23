# Build and run DeepSeek-V4.1-Flash-1214 on the pro6000 machine

This page is the recipe that built and ran the model on one Ubuntu 22.04 host with eight RTX PRO 6000 Blackwell cards.
It does not download the model. It does not change the pack files.

The machine: driver 580.178.04, CUDA toolkit `/usr/local/cuda/bin/nvcc` 13.2.78, system gcc 11.4, 128 CPU threads, 944 GiB RAM, `/dev/shm` 64 MiB.
At the start of that run, `cmake`, `git`, `gcc-13` and `g++-13` were missing. `ninja` 1.10.1 and `python3` 3.10.12 were present. `sudo` was missing; the session was root, so `apt-get` ran directly.

## 1. Packages

Need CMake 3.24 or newer, Ninja, GCC 13, Python `regex`, and a GNU assembler that accepts `vpdpbssd`.
Ubuntu 22.04's `cmake` package is 3.22, which is too old. Jammy apt has no `gcc-13`. GCC 11 cannot build Basalt.
Ubuntu 22.04's assembler is binutils 2.38. It rejects `vpdpbssd`, which Basalt compiles with `-mavxvnniint8`.

```sh
# root session; add sudo in front of apt-get if you are not root
apt-get update
apt-get install -y ninja-build python3 python3-pip python3-regex python3-dev \
  build-essential pkg-config curl ca-certificates git wget unzip \
  software-properties-common gnupg

# GCC 13: jammy apt does not ship it
add-apt-repository -y ppa:ubuntu-toolchain-r/test
apt-get install -y gcc-13 g++-13

# CMake 3.30.5, user-local
curl -fL --retry 4 --retry-delay 4 \
  -o /tmp/cmake-3.30.5-linux-x86_64.tar.gz \
  https://github.com/Kitware/CMake/releases/download/v3.30.5/cmake-3.30.5-linux-x86_64.tar.gz
mkdir -p "$HOME/.local/bin"
tar -xzf /tmp/cmake-3.30.5-linux-x86_64.tar.gz -C "$HOME/.local"
ln -sfn "$HOME/.local/cmake-3.30.5-linux-x86_64/bin/cmake" "$HOME/.local/bin/cmake"

# Newer assembler. On this host, conda-forge binutils 2.46.1 was installed with the existing miniconda.
# A system as that already accepts vpdpbssd can skip this step.
/root/miniconda3/bin/conda create -y -p "$HOME/.local/binutils-conda" -c conda-forge binutils
ln -sfn "$HOME/.local/binutils-conda/bin/as" "$HOME/.local/bin/as"

export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
cmake --version
g++-13 --version
nvcc --version
as --version
python3 -c "import regex; print(regex.__version__)"

# must print nothing and exit 0
printf '.text\nvpdpbssd %%ymm0, %%ymm1, %%ymm2\n' | as -o /tmp/vnni-test.o
```

If `python3-regex` is not packaged, `python3 -m pip install --user regex`.
If miniconda is not at `/root/miniconda3`, install any binutils whose `as` accepts `vpdpbssd`, and put that `as` first on `PATH`.

## 2. Source, without push access

The worker had no need to push. The branch tarball is enough:

```sh
curl -fsSL -o /tmp/strata-edp.tgz \
  https://github.com/asdersss/Strata-EDP/archive/refs/heads/cursor/deepseek41-flash-1214-8a03.tar.gz
mkdir -p "$HOME/src"
tar -C "$HOME/src" -xzf /tmp/strata-edp.tgz
cd "$HOME/src"/Strata-EDP-cursor-deepseek41-flash-1214-8a03
```

If the branch is not on GitHub, copy the tree with `scp` or a disk. Do not download the model.

## 3. Build for sm_120

```sh
export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
export CC=gcc-13 CXX=g++-13 CUDAHOSTCXX=g++-13 CUDACXX=/usr/local/cuda/bin/nvcc
export STRATA_DSV41_JOBS=32
tools/dsv41/build_linux.sh
```

The binary is `engine/third_party/basalt/bin/basalt`. On the successful rebuild, `basalt --version` printed `v0.11.0`.

The first build on this host stopped in `src/kernels/cpu/nvfp4_avx2_vnni.cpp` with `no such instruction: vpdpbssd`. After `as` 2.46.1 was first on `PATH`, the same script finished.

A full DeepSeek build is large. `-j 32` is enough; 128 parallel CUDA compiles can exhaust RAM even on this host.

## 4. Check the pack, without writing it

```sh
ls -l /mnt/disk1/model/DeepSeek-V4.1-Flash-1214-Basalt/
# expect:
#   DeepSeek-V4.1-Flash-1214-01.basalt  288792511757
#   DeepSeek-V4.1-Flash-1214-02.basalt  221954725700
python3 engine/dsv41/strata_dsv41.py \
  --model /mnt/disk1/model/DeepSeek-V4.1-Flash-1214-Basalt/DeepSeek-V4.1-Flash-1214-01.basalt \
  --prompt "Reply with the word ready." \
  --dry-tokenize
```

`--dry-tokenize` reads part 1, finds part 2 beside it, and prints token ids. It does not start the GPU.
On this pack the chat-encoded prompt printed:

```text
0,128803,19905,418,270,2004,7692,16,128804,128822
```

## 5. Generate

One 96 GiB card cannot hold this pack. Peer mode uses at most five cards.

```sh
python3 engine/dsv41/strata_dsv41.py \
  --model /mnt/disk1/model/DeepSeek-V4.1-Flash-1214-Basalt/DeepSeek-V4.1-Flash-1214-01.basalt \
  --prompt "Reply with the word ready." \
  --max-new 32 \
  --gpu 0,1,2,3,4
```

That command exited 0. The generated text was `ready<｜end▁of▁sentence｜>`. The generated ids were `3793,1`.
Leave the other three cards free. Loading reads hundreds of gigabytes; the first start is slow.

`/dev/shm` on this machine is 64 MiB. The run did not fail on shared memory.
