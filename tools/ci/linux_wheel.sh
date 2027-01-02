#!/usr/bin/env bash
# Runs INSIDE the manylinux_2_28 container: tools/ci/linux_wheel.sh <out-dir>
# Expects /src/torch-boltccl (this repository) and /src/boltccl (the BoltCCL core at the commit being released against). Builds the CUDA 13 core archive, then builds
# the wheel twice with the release recipe (build, auditwheel repair against manylinux_2_28, inspect) and compares the two; one wheel is left in <out-dir>.
set -euo pipefail
OUT=${1:?output directory}
SRC=/src
git config --global --add safe.directory '*'
HERE=$(cd "$(dirname "$0")" && pwd)
# The system bundle of the image still lists the emSign root revoked in October 2026 (emSign ECC Root CA - G3), and the pip of the interpreter used below must be 26.2.2 or later
bash "$HERE/distrust_emsign.sh"
bash "$HERE/bootstrap_pip.sh" /opt/python/cp313-cp313/bin/python
dnf config-manager --add-repo https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/cuda-rhel8.repo
# The CUDA toolkit follows the CUDA runtime of the PyTorch series being built against, so the headers and the runtime the wheel is repaired against agree (PyPI metadata, read 2027-01-02):
# torch 2.13 and 2.14 use CUDA 13.0; torch 2.16 uses CUDA 13.2 (cuda-toolkit==13.2.2). Other series are refused here rather than built with a guessed toolkit.
case "${TORCH_VERSION:?set TORCH_VERSION}" in
    2.13.*|2.14.*) CUDA_DIR=13.0; CUDA_PKGS="cuda-nvcc-13-0-13.0.88-1 cuda-cudart-devel-13-0-13.0.96-1 cuda-driver-devel-13-0-13.0.96-1" ;;
    2.16.*)        CUDA_DIR=13.2; CUDA_PKGS="cuda-nvcc-13-2-13.2.86-1 cuda-cudart-devel-13-2-13.2.86-1 cuda-driver-devel-13-2-13.2.86-1" ;;
    *) echo "no CUDA toolkit is defined for torch $TORCH_VERSION (tools/ci/linux_wheel.sh)" >&2; exit 1 ;;
esac
dnf install -y -q $CUDA_PKGS
export PATH=/usr/local/cuda-$CUDA_DIR/bin:/opt/python/cp313-cp313/bin:$PATH
# PyTorch $TORCH_VERSION from PyPI (the workflow passes it; the wheel is stamped with that torch series by setup.py): the Linux build brings the CUDA runtime as pip packages, which is what the wheel is repaired against
pip install -q "torch==${TORCH_VERSION:?set TORCH_VERSION}" "build==1.6.1" "auditwheel==6.8.2" "patchelf==0.17.2.4" numpy setuptools wheel
mkdir -p "$OUT/inputs" /w
pip freeze > "$OUT/build-environment.txt"; rpm -qa 'cuda*' 'libnv*' | sort >> "$OUT/build-environment.txt"
# Two BoltCCL cores: one TCP-only (no RDMA dependency) for torch_boltccl._C and one with the native Verbs transport for torch_boltccl._C_native. The native one needs the
# rdma-core headers and library at build time; the wheel records libibverbs.so.1 as a dependency of _C_native only (it is never bundled: the provider must match the
# host's rdma-core), and torch_boltccl/_loader.py uses that module only where the library loads.
dnf install -y -q rdma-core-devel
(cd "$SRC/boltccl" && scripts/package_native.sh --cuda --out /w/core)
(cd "$SRC/boltccl" && scripts/package_native.sh --cuda --native --out /w/core-native)
cp /w/core/boltccl-*.tar.gz /w/core-native/boltccl-*.tar.gz "$OUT/inputs/"
mkdir -p /w/pfx /w/pfx-native && tar -xzf /w/core/boltccl-*.tar.gz -C /w/pfx && tar -xzf /w/core-native/boltccl-*.tar.gz -C /w/pfx-native
export BOLTCCL_ROOT=$(ls -d /w/pfx/boltccl-*)
export BOLTCCL_NATIVE_ROOT=$(ls -d /w/pfx-native/boltccl-*)
for n in 1 2; do
    rm -rf "$SRC/torch-boltccl/build"
    (cd "$SRC/torch-boltccl" && tools/build_release_wheel.sh /w/wheel$n)
done
W1=$(ls /w/wheel1/*.whl); W2=$(ls /w/wheel2/*.whl)
[ "$(basename "$W1")" = "$(basename "$W2")" ] || { echo "the two builds produced different file names" >&2; exit 1; }
python "$SRC/torch-boltccl/tools/release_metadata.py" compare "$W1" "$W2" | tee "$OUT/reproducibility.txt"
cp "$W1" "$OUT/"
cp /w/wheel1/inspect.json "$OUT/inspect.json"
