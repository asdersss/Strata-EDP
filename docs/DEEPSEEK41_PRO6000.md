# Build and run DeepSeek-V4.1-Flash-1214 on the pro6000 machine

This page is the recipe for one Ubuntu 22.04 host with eight RTX PRO 6000 Blackwell cards.
It does not download the model. It does not change the pack files.

The machine as given: driver 580.178.04, CUDA toolkit `/usr/local/cuda/bin/nvcc` 13.2.78, gcc 11.4, 128 CPU threads, 944 GiB RAM.
`git`, `cmake`, `tmux` and `docker` may be missing. The worker may have no GitHub push access.

## 1. Packages

Need CMake 3.24 or newer, Ninja, GCC 13, and Python `regex`. Ubuntu 22.04's `cmake` package is 3.22, which is too old.
GCC 11 cannot build Basalt.

```sh
sudo apt-get update
sudo apt-get install -y ninja-build g++-13 gcc-13 python3 python3-pip python3-regex curl ca-certificates
# CMake 3.24+: the Kitware binary, user-local, no root after download
curl -fsSL https://github.com/Kitware/CMake/releases/download/v3.30.5/cmake-3.30.5-linux-x86_64.tar.gz -o /tmp/cmake.tgz
mkdir -p "$HOME/.local"
tar -C "$HOME/.local" --strip-components=1 -xzf /tmp/cmake.tgz
export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
cmake --version
g++-13 --version
nvcc --version
python3 -c "import regex; print(regex.__version__)"
```

If `python3-regex` is not packaged, `python3 -m pip install --user regex`.

## 2. Source, without push access

From a machine that already has the branch, or from GitHub after the pull request is pushed:

```sh
# GitHub tarball of the branch (read-only; no git required)
curl -fsSL -o /tmp/strata-edp.tgz \
  https://github.com/asdersss/Strata-EDP/archive/refs/heads/cursor/deepseek41-flash-1214-8a03.tar.gz
mkdir -p "$HOME/src"
tar -C "$HOME/src" -xzf /tmp/strata-edp.tgz
cd "$HOME/src"/Strata-EDP-*
```

If the branch is not on GitHub yet, copy the tree with `scp` or a USB disk. Do not clone the 476 GB model.

## 3. Build for sm_120

```sh
export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
export CC=gcc-13 CXX=g++-13 CUDAHOSTCXX=g++-13 CUDACXX=/usr/local/cuda/bin/nvcc
tools/dsv41/build_linux.sh
```

The binary is `engine/third_party/basalt/bin/basalt`. `--version` should print.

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

## 5. Generate

One 96 GiB card cannot hold this pack. Peer mode uses at most five cards.

```sh
python3 engine/dsv41/strata_dsv41.py \
  --model /mnt/disk1/model/DeepSeek-V4.1-Flash-1214-Basalt/DeepSeek-V4.1-Flash-1214-01.basalt \
  --prompt "Reply with the word ready." \
  --max-new 32 \
  --gpu 0,1,2,3,4
```

Leave the other three cards free. Loading reads hundreds of gigabytes; the first start is slow.

`/dev/shm` on this machine is 64 MiB. The engine uses pinned host RAM, not a large POSIX shm segment, for the expert tier.
If a start fails with a shared-memory error, that is a blocker to record, not a reason to remount over the model disk.
