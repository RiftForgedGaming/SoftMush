#!/usr/bin/env bash
# Linux build script for SoftMush CUDA backend (libsoftmush_cuda.so).
# Targets sm_86 (RTX 3060 / A10), sm_89 (RTX 4060 / RTX 4090 / L40S), sm_90 (H100),
# plus compute_89 PTX for forward compatibility.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-$SCRIPT_DIR}"
SRC="$SCRIPT_DIR/softmush_cuda.cu"
OUT_SO="$OUT_DIR/libsoftmush_cuda.so"

NVCC="${NVCC:-$(command -v nvcc || true)}"
if [[ -z "$NVCC" && -x /usr/local/cuda/bin/nvcc ]]; then
    NVCC=/usr/local/cuda/bin/nvcc
fi
if [[ -z "$NVCC" ]]; then
    echo "ERROR: nvcc not found on PATH or /usr/local/cuda/bin/nvcc" >&2
    exit 1
fi

echo "Using nvcc   : $NVCC"
echo "Building .so : $OUT_SO (targets: sm_86, sm_89, sm_90, compute_89 PTX)"

"$NVCC" \
    -O3 \
    --shared \
    -Xcompiler -fPIC \
    -gencode arch=compute_86,code=sm_86 \
    -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90 \
    -gencode arch=compute_89,code=compute_89 \
    -lcublas \
    -o "$OUT_SO" \
    "$SRC"

ls -lh "$OUT_SO"
