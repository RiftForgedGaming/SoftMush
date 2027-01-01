"""Python standard-library ctypes wrapper for SoftMush (and rust-softmax ABI).

Installable via `pip install -e .` (zero required Python dependencies) AND runnable directly:
    cargo build --release -j 1 -p softmush-ffi
    python python/softmush.py
"""

from __future__ import annotations

import ctypes
import math
import os
import pathlib
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SOFTMUSH_OK = 0
SOFTMUSH_NULL_POINTER = 1
SOFTMUSH_MISALIGNED = 2
SOFTMUSH_BAD_LENGTH = 3
SOFTMUSH_OVERLAP = 4
SOFTMUSH_INVALID_ARG = 5
SOFTMUSH_NO_GRAD = 6
SOFTMUSH_RUNTIME_ERR = 7

SOFTMUSH_GPU_BIT_CPU = 1 << 0
SOFTMUSH_GPU_BIT_CUDA = 1 << 1
SOFTMUSH_GPU_BIT_VULKAN = 1 << 2
SOFTMUSH_GPU_BIT_WGSL = 1 << 3
SOFTMUSH_GPU_BIT_OPENCL = 1 << 4

# CUDA backend status / op constants (mirrors cuda_backend/softmush_cuda.h)
SM_CUDA_OK = 0
SM_CUDA_ERR_INVALID_ARG = -1
SM_CUDA_ERR_RUNTIME = -2
SM_CUDA_ERR_CUBLAS = -3
SM_CUDA_ERR_NO_DEVICE = -4
SM_CUDA_ERR_UNSUPPORTED = -5

SM_CUDA_ACT_RELU = 0
SM_CUDA_ACT_GELU_TANH = 1
SM_CUDA_ACT_SILU = 2
SM_CUDA_ACT_SIGMOID = 3
SM_CUDA_ACT_TANH = 4

SM_CUDA_BINOP_ADD = 0
SM_CUDA_BINOP_SUB = 1
SM_CUDA_BINOP_MUL = 2
SM_CUDA_BINOP_DIV = 3

SM_CUDA_GATE_SIGMOID = 0
SM_CUDA_GATE_SILU = 1

# Vulkan backend status / op constants (mirrors vulkan_backend/softmush_vulkan.h)
SM_VK_OK = 0
SM_VK_ERR_INVALID_ARG = -1
SM_VK_ERR_RUNTIME = -2
SM_VK_ERR_NO_DEVICE = -4

SM_VK_ACT_RELU = 0
SM_VK_ACT_GELU = 1
SM_VK_ACT_SILU = 2
SM_VK_ACT_SIGMOID = 3
SM_VK_ACT_TANH = 4

SM_VK_BIN_ADD = 0
SM_VK_BIN_SUB = 1
SM_VK_BIN_MUL = 2
SM_VK_BIN_DIV = 3


class SmCudaDeviceInfo(ctypes.Structure):
    """Mirrors `SmCudaDeviceInfo` in `cuda_backend/softmush_cuda.h`."""

    _fields_ = [
        ("device_index", ctypes.c_int32),
        ("device_count", ctypes.c_int32),
        ("compute_major", ctypes.c_int32),
        ("compute_minor", ctypes.c_int32),
        ("multiprocessor_count", ctypes.c_int32),
        ("free_vram_bytes", ctypes.c_uint64),
        ("total_vram_bytes", ctypes.c_uint64),
        ("name", ctypes.c_char * 256),
    ]


class SmVkDeviceInfo(ctypes.Structure):
    """Mirrors `SmVkDeviceInfo` in `vulkan_backend/softmush_vulkan.h`."""

    _fields_ = [
        ("device_index", ctypes.c_int32),
        ("device_count", ctypes.c_int32),
        ("api_version", ctypes.c_uint32),
        ("vendor_id", ctypes.c_uint32),
        ("device_id", ctypes.c_uint32),
        ("vram_bytes", ctypes.c_uint64),
        ("subgroup_size", ctypes.c_uint32),
        ("name", ctypes.c_char * 256),
    ]


class SoftMushError(RuntimeError):
    """Raised when a SoftMush C API function returns a non-zero status or NULL."""


def _shared_lib_name(stem: str) -> str:
    if sys.platform == "win32":
        return f"{stem}.dll"
    if sys.platform == "darwin":
        return f"lib{stem}.dylib"
    return f"lib{stem}.so"


def _lib_filename() -> str:
    return _shared_lib_name("softmush_ffi")


def _repo_root_candidates() -> List[pathlib.Path]:
    here = pathlib.Path(__file__).resolve()
    candidates = [here.parents[1], here.parent, pathlib.Path.cwd()]
    out: List[pathlib.Path] = []
    seen = set()
    for p in candidates:
        key = str(p).lower()
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def _find_library(lib_path: Optional[os.PathLike[str] | str] = None) -> pathlib.Path:
    if lib_path is not None:
        p = pathlib.Path(lib_path)
        if not p.exists():
            raise FileNotFoundError(f"SoftMush shared library not found at {p}")
        return p

    env_path = os.environ.get("SOFTMUSH_LIB")
    if env_path:
        p = pathlib.Path(env_path)
        if p.exists():
            return p

    name = _lib_filename()
    candidates: List[pathlib.Path] = []
    for root in _repo_root_candidates():
        candidates.append(root / "target" / "release" / name)
        candidates.append(root / "target" / "debug" / name)
        candidates.append(root / name)
    for cand in candidates:
        if cand.exists():
            return cand

    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not locate {name}. Build it with `cargo build --release -j 1 -p softmush-ffi`. "
        f"Searched: {searched}"
    )


def _find_backend_dll(
    stem: str,
    subdir: str,
    env_var: str,
    dll_path: Optional[os.PathLike[str] | str] = None,
) -> pathlib.Path:
    if dll_path is not None:
        p = pathlib.Path(dll_path)
        if not p.exists():
            raise FileNotFoundError(f"SoftMush backend library not found at {p}")
        return p

    env_val = os.environ.get(env_var)
    if env_val:
        p = pathlib.Path(env_val)
        if p.exists():
            return p

    name = _shared_lib_name(stem)
    candidates: List[pathlib.Path] = []
    for root in _repo_root_candidates():
        candidates.append(root / subdir / name)
        candidates.append(root / "target" / "release" / name)
        candidates.append(root / name)
    for cand in candidates:
        if cand.exists():
            return cand

    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Could not locate {name}. Searched: {searched}")


def _configure_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_sz_p = ctypes.POINTER(ctypes.c_size_t)
    c_void_p = ctypes.c_void_p

    # rust-softmax compatible functions
    lib.rust_softmax_f32.argtypes = [c_f32_p, c_f32_p, ctypes.c_size_t]
    lib.rust_softmax_f32.restype = ctypes.c_int32
    lib.rust_softmax_in_place_f32.argtypes = [c_f32_p, ctypes.c_size_t]
    lib.rust_softmax_in_place_f32.restype = ctypes.c_int32
    lib.rust_softmax_f64.argtypes = [c_f64_p, c_f64_p, ctypes.c_size_t]
    lib.rust_softmax_f64.restype = ctypes.c_int32
    lib.rust_softmax_in_place_f64.argtypes = [c_f64_p, ctypes.c_size_t]
    lib.rust_softmax_in_place_f64.restype = ctypes.c_int32
    lib.rust_softmax_version.argtypes = []
    lib.rust_softmax_version.restype = ctypes.c_char_p

    # SoftMush primitives
    lib.softmush_version.argtypes = []
    lib.softmush_version.restype = ctypes.c_char_p
    lib.softmush_gpu_available_mask.argtypes = []
    lib.softmush_gpu_available_mask.restype = ctypes.c_uint32
    lib.softmush_gpu_backend_summary.argtypes = []
    lib.softmush_gpu_backend_summary.restype = ctypes.c_char_p
    lib.softmush_log_softmax_f32.argtypes = [c_f32_p, c_f32_p, ctypes.c_size_t]
    lib.softmush_log_softmax_f32.restype = ctypes.c_int32
    lib.softmush_log_softmax_f64.argtypes = [c_f64_p, c_f64_p, ctypes.c_size_t]
    lib.softmush_log_softmax_f64.restype = ctypes.c_int32

    # SoftMushTensor
    lib.softmush_tensor_from_f32.argtypes = [c_f32_p, c_sz_p, ctypes.c_size_t, ctypes.c_bool]
    lib.softmush_tensor_from_f32.restype = c_void_p
    lib.softmush_tensor_free.argtypes = [c_void_p]
    lib.softmush_tensor_free.restype = None
    lib.softmush_tensor_numel.argtypes = [c_void_p]
    lib.softmush_tensor_numel.restype = ctypes.c_size_t
    lib.softmush_tensor_copy_data.argtypes = [c_void_p, c_f32_p, ctypes.c_size_t]
    lib.softmush_tensor_copy_data.restype = ctypes.c_int32
    lib.softmush_tensor_copy_grad.argtypes = [c_void_p, c_f32_p, ctypes.c_size_t]
    lib.softmush_tensor_copy_grad.restype = ctypes.c_int32
    lib.softmush_tensor_set_requires_grad.argtypes = [c_void_p, ctypes.c_bool]
    lib.softmush_tensor_set_requires_grad.restype = ctypes.c_int32
    lib.softmush_tensor_add.argtypes = [c_void_p, c_void_p]
    lib.softmush_tensor_add.restype = c_void_p
    lib.softmush_tensor_mul.argtypes = [c_void_p, c_void_p]
    lib.softmush_tensor_mul.restype = c_void_p
    lib.softmush_tensor_matmul.argtypes = [c_void_p, c_void_p]
    lib.softmush_tensor_matmul.restype = c_void_p
    lib.softmush_tensor_softmax.argtypes = [c_void_p, ctypes.c_size_t]
    lib.softmush_tensor_softmax.restype = c_void_p
    lib.softmush_tensor_relu.argtypes = [c_void_p]
    lib.softmush_tensor_relu.restype = c_void_p
    lib.softmush_tensor_sum.argtypes = [c_void_p]
    lib.softmush_tensor_sum.restype = c_void_p
    lib.softmush_tensor_backward.argtypes = [c_void_p]
    lib.softmush_tensor_backward.restype = ctypes.c_int32
    lib.softmush_tensor_zero_grad.argtypes = [c_void_p]
    lib.softmush_tensor_zero_grad.restype = ctypes.c_int32

    return lib


def _cuda_signature_tables() -> Tuple[
    Dict[str, Tuple[List[Any], Any]], Dict[str, Tuple[List[Any], Any]]
]:
    c_vp = ctypes.c_void_p
    c_vp_p = ctypes.POINTER(ctypes.c_void_p)
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_f32 = ctypes.c_float
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_sz = ctypes.c_size_t
    c_info_p = ctypes.POINTER(SmCudaDeviceInfo)

    core: Dict[str, Tuple[List[Any], Any]] = {
        # Device Info & Lifecycle
        "sm_cuda_device_info": ([c_i32, c_info_p], c_i32),
        "sm_cuda_malloc": ([c_sz, c_vp_p], c_i32),
        "sm_cuda_free": ([c_vp], c_i32),
        "sm_cuda_htod": ([c_vp, c_vp, c_sz, c_vp], c_i32),
        "sm_cuda_dtoh": ([c_vp, c_vp, c_sz, c_vp], c_i32),
        "sm_cuda_sync": ([c_vp], c_i32),
        # Persistent Context & Pinned/Async Memory
        "sm_cuda_ctx_create": ([c_i32, c_vp_p], c_i32),
        "sm_cuda_ctx_destroy": ([c_vp], c_i32),
        "sm_cuda_ctx_cublas_handle": ([c_vp], c_vp),
        "sm_cuda_ctx_compute_stream": ([c_vp], c_vp),
        "sm_cuda_ctx_copy_stream": ([c_vp], c_vp),
        "sm_cuda_host_alloc": ([c_sz, c_vp_p], c_i32),
        "sm_cuda_host_free": ([c_vp], c_i32),
        "sm_cuda_dtod": ([c_vp, c_vp, c_sz, c_vp], c_i32),
        "sm_cuda_memset_zero": ([c_vp, c_sz, c_vp], c_i32),
        # CUDA Graph Capture & Replay
        "sm_cuda_graph_begin_capture": ([c_vp], c_i32),
        "sm_cuda_graph_end_capture": ([c_vp, c_vp_p], c_i32),
        "sm_cuda_graph_launch": ([c_vp, c_vp], c_i32),
        "sm_cuda_graph_destroy": ([c_vp], c_i32),
        # FP8
        "sm_cuda_fp8_quant_dequant_f32": ([c_vp, c_vp, c_i32, c_f32, c_vp], c_i32),
        # Dense GEMM
        "sm_cuda_gemm_f32": (
            [c_vp, c_vp, c_vp, c_i32, c_i32, c_i32, c_i32, c_i32, c_f32, c_f32, c_vp, c_vp],
            c_i32,
        ),
        "sm_cuda_gemm_bf16_tc": (
            [c_vp, c_vp, c_vp, c_i32, c_i32, c_i32, c_i32, c_i32, c_vp, c_vp],
            c_i32,
        ),
        # Softmax & Normalization
        "sm_cuda_softmax_f32": ([c_vp, c_vp, c_i32, c_i32, c_vp], c_i32),
        "sm_cuda_log_softmax_f32": ([c_vp, c_vp, c_i32, c_i32, c_vp], c_i32),
        "sm_cuda_layernorm_f32": ([c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_f32, c_vp], c_i32),
        "sm_cuda_rmsnorm_f32": ([c_vp, c_vp, c_vp, c_i32, c_i32, c_f32, c_vp], c_i32),
        # Activations & Elementwise
        "sm_cuda_activation_f32": ([c_vp, c_vp, c_i32, c_i32, c_vp], c_i32),
        "sm_cuda_binary_op_f32": ([c_vp, c_vp, c_vp, c_i32, c_i32, c_vp], c_i32),
        # Device Precision, Embeddings, Backward & Optimizers
        "sm_cuda_f32_to_bf16": ([c_vp, c_vp, c_i32, c_vp], c_i32),
        "sm_cuda_bf16_to_f32": ([c_vp, c_vp, c_i32, c_vp], c_i32),
        "sm_cuda_embedding_fwd_f32": ([c_vp, c_vp, c_vp, c_i32, c_i32, c_i32, c_vp], c_i32),
        "sm_cuda_embedding_bwd_f32": ([c_vp, c_vp, c_vp, c_i32, c_i32, c_i32, c_vp], c_i32),
        "sm_cuda_layernorm_bwd_f32": (
            [c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_f32, c_vp],
            c_i32,
        ),
        "sm_cuda_rmsnorm_bwd_f32": ([c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_f32, c_vp], c_i32),
        "sm_cuda_activation_bwd_f32": ([c_vp, c_vp, c_vp, c_i32, c_i32, c_vp], c_i32),
        "sm_cuda_softmax_bwd_f32": ([c_vp, c_vp, c_vp, c_i32, c_i32, c_vp], c_i32),
        "sm_cuda_gated_mul_fwd_f32": ([c_vp, c_vp, c_vp, c_i32, c_i32, c_vp], c_i32),
        "sm_cuda_gated_mul_bwd_f32": ([c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_vp], c_i32),
        "sm_cuda_adamw_step_f32": (
            [c_vp, c_vp, c_vp, c_vp, c_i32, c_f32, c_f32, c_f32, c_f32, c_f32, c_i32, c_vp],
            c_i32,
        ),
    }

    optional: Dict[str, Tuple[List[Any], Any]] = {
        "sm_cuda_gemm_bf16_out_bf16": (
            [c_vp, c_vp, c_vp, c_i32, c_i32, c_i32, c_i32, c_i32, c_vp, c_vp],
            c_i32,
        ),
        "sm_cuda_fp8_quantize_e4m3": ([c_vp, c_vp, c_i32, c_f32, c_vp], c_i32),
        "sm_cuda_fp8_dequantize_e4m3": ([c_vp, c_vp, c_i32, c_f32, c_vp], c_i32),
    }
    return core, optional


def _vulkan_signature_table() -> Dict[str, Tuple[List[Any], Any]]:
    c_vp = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_f32 = ctypes.c_float
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_info_p = ctypes.POINTER(SmVkDeviceInfo)

    return {
        "sm_vk_device_info": ([c_i32, c_info_p], c_i32),
        "sm_vk_init": ([c_i32], c_i32),
        "sm_vk_shutdown": ([], None),
        "sm_vk_gemm_f32": (
            [c_vp, c_vp, c_vp, c_i32, c_i32, c_i32, c_i32, c_i32, c_f32, c_f32],
            c_i32,
        ),
        "sm_vk_softmax_f32": ([c_vp, c_vp, c_i32, c_i32], c_i32),
        "sm_vk_log_softmax_f32": ([c_vp, c_vp, c_i32, c_i32], c_i32),
        "sm_vk_layernorm_f32": ([c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_f32], c_i32),
        "sm_vk_rmsnorm_f32": ([c_vp, c_vp, c_vp, c_i32, c_i32, c_f32], c_i32),
        "sm_vk_activation_f32": ([c_vp, c_vp, c_i32, c_i32], c_i32),
        "sm_vk_binary_op_f32": ([c_vp, c_vp, c_vp, c_i32, c_i32], c_i32),
        "sm_vk_fp8_quant_dequant_f32": ([c_vp, c_vp, c_i32, c_f32], c_i32),
    }


CUDA_CORE_EXPORTS, CUDA_OPTIONAL_EXPORTS = _cuda_signature_tables()
VULKAN_CORE_EXPORTS = _vulkan_signature_table()

_LIB_CACHE: Optional[ctypes.CDLL] = None
_CUDA_DLL_CACHE: Optional[ctypes.CDLL] = None
_VULKAN_DLL_CACHE: Optional[ctypes.CDLL] = None
_WIN_DLL_DIRS: List[object] = []


def _register_windows_cuda_dll_dirs() -> None:
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory") or _WIN_DLL_DIRS:
        return
    dirs: List[pathlib.Path] = []
    for env_key in ("CUDA_PATH", "CUDA_PATH_V13_3", "CUDA_PATH_V12_9", "CUDA_PATH_V12_8"):
        val = os.environ.get(env_key)
        if val:
            dirs.append(pathlib.Path(val) / "bin")
            dirs.append(pathlib.Path(val) / "bin" / "x64")
    for p in os.environ.get("PATH", "").split(os.pathsep):
        if p and "cuda" in p.lower():
            dirs.append(pathlib.Path(p))
    seen = set()
    for d in dirs:
        key = str(d).lower()
        if key not in seen and d.is_dir():
            seen.add(key)
            _WIN_DLL_DIRS.append(os.add_dll_directory(str(d)))


def _bind_symbol_table(
    lib: ctypes.CDLL,
    core_table: Dict[str, Tuple[List[Any], Any]],
    optional_table: Optional[Dict[str, Tuple[List[Any], Any]]] = None,
) -> Tuple[List[str], List[str], Dict[str, bool]]:
    available: List[str] = []
    missing_core: List[str] = []
    for name, (argtypes, restype) in core_table.items():
        fn = getattr(lib, name, None)
        if fn is None:
            missing_core.append(name)
        else:
            fn.argtypes = argtypes
            fn.restype = restype
            available.append(name)

    optional_status: Dict[str, bool] = {}
    if optional_table:
        for name, (argtypes, restype) in optional_table.items():
            fn = getattr(lib, name, None)
            if fn is not None:
                fn.argtypes = argtypes
                fn.restype = restype
                available.append(name)
                optional_status[name] = True
            else:
                optional_status[name] = False
    return available, missing_core, optional_status


def load_library(lib_path: Optional[os.PathLike[str] | str] = None) -> ctypes.CDLL:
    global _LIB_CACHE
    if lib_path is None and _LIB_CACHE is not None:
        return _LIB_CACHE
    _register_windows_cuda_dll_dirs()
    lib = _configure_lib(ctypes.CDLL(str(_find_library(lib_path))))
    if lib_path is None:
        _LIB_CACHE = lib
    return lib


def load_cuda_dll(
    dll_path: Optional[os.PathLike[str] | str] = None,
    *,
    strict: bool = False,
) -> ctypes.CDLL:
    """CPU-safe dynamic loader for `softmush_cuda.dll` (never initializes CUDA).

    Binds all 39 core `sm_cuda_*` symbols and gracefully probes optional BF16 TC / FP8
    exports (`sm_cuda_gemm_bf16_out_bf16`, `sm_cuda_fp8_quantize_e4m3`,
    `sm_cuda_fp8_dequantize_e4m3`).

    Attaches `.path`, `.available_exports`, `.missing_core_exports`, `.optional_exports`,
    and `.has_export(name)` to the returned `ctypes.CDLL`.
    """
    global _CUDA_DLL_CACHE
    if dll_path is None and _CUDA_DLL_CACHE is not None:
        return _CUDA_DLL_CACHE
    _register_windows_cuda_dll_dirs()
    resolved = _find_backend_dll("softmush_cuda", "cuda_backend", "SOFTMUSH_CUDA_LIB", dll_path)
    lib = ctypes.CDLL(str(resolved))
    available, missing_core, optional_status = _bind_symbol_table(
        lib, CUDA_CORE_EXPORTS, CUDA_OPTIONAL_EXPORTS
    )
    if strict and missing_core:
        raise SoftMushError(
            f"softmush_cuda missing {len(missing_core)} core exports: {missing_core}"
        )
    available_set = frozenset(available)
    lib.path = resolved  # type: ignore[attr-defined]
    lib.available_exports = tuple(available)  # type: ignore[attr-defined]
    lib.missing_core_exports = tuple(missing_core)  # type: ignore[attr-defined]
    lib.optional_exports = dict(optional_status)  # type: ignore[attr-defined]
    lib.has_export = lambda name: name in available_set  # type: ignore[attr-defined]
    if dll_path is None:
        _CUDA_DLL_CACHE = lib
    return lib


def load_vulkan_dll(
    dll_path: Optional[os.PathLike[str] | str] = None,
    *,
    strict: bool = False,
) -> ctypes.CDLL:
    """CPU-safe dynamic loader for `softmush_vulkan.dll` (never initializes Vulkan).

    Binds all 17 `sm_vk_*` symbols and attaches `.path`, `.available_exports`,
    `.missing_core_exports`, and `.has_export(name)` to the returned `ctypes.CDLL`.
    """
    global _VULKAN_DLL_CACHE
    if dll_path is None and _VULKAN_DLL_CACHE is not None:
        return _VULKAN_DLL_CACHE
    resolved = _find_backend_dll(
        "softmush_vulkan", "vulkan_backend", "SOFTMUSH_VULKAN_LIB", dll_path
    )
    lib = ctypes.CDLL(str(resolved))
    available, missing_core, _ = _bind_symbol_table(lib, VULKAN_CORE_EXPORTS)
    if strict and missing_core:
        raise SoftMushError(
            f"softmush_vulkan missing {len(missing_core)} core exports: {missing_core}"
        )
    available_set = frozenset(available)
    lib.path = resolved  # type: ignore[attr-defined]
    lib.available_exports = tuple(available)  # type: ignore[attr-defined]
    lib.missing_core_exports = tuple(missing_core)  # type: ignore[attr-defined]
    lib.has_export = lambda name: name in available_set  # type: ignore[attr-defined]
    if dll_path is None:
        _VULKAN_DLL_CACHE = lib
    return lib


def version(lib: Optional[ctypes.CDLL] = None) -> str:
    lib = lib or load_library()
    return lib.softmush_version().decode("utf-8")


def rust_softmax_version(lib: Optional[ctypes.CDLL] = None) -> str:
    lib = lib or load_library()
    return lib.rust_softmax_version().decode("utf-8")


def gpu_available_mask(lib: Optional[ctypes.CDLL] = None) -> int:
    """Returns 100% CPU-only GPU backend availability bitmask (SOFTMUSH_GPU_BIT_*)."""
    lib = lib or load_library()
    return int(lib.softmush_gpu_available_mask())


def gpu_backend_summary(lib: Optional[ctypes.CDLL] = None) -> str:
    """Returns 100% CPU-only static summary of loaded GPU libraries and shader packs."""
    lib = lib or load_library()
    return lib.softmush_gpu_backend_summary().decode("utf-8")


def softmax_f32(values: Sequence[float], lib: Optional[ctypes.CDLL] = None) -> List[float]:
    lib = lib or load_library()
    n = len(values)
    inp = (ctypes.c_float * n)(*values)
    out = (ctypes.c_float * n)()
    st = lib.rust_softmax_f32(inp, out, n)
    if st != SOFTMUSH_OK:
        raise SoftMushError(f"rust_softmax_f32 failed with status {st}")
    return list(out)


def softmax_f64(values: Sequence[float], lib: Optional[ctypes.CDLL] = None) -> List[float]:
    lib = lib or load_library()
    n = len(values)
    inp = (ctypes.c_double * n)(*values)
    out = (ctypes.c_double * n)()
    st = lib.rust_softmax_f64(inp, out, n)
    if st != SOFTMUSH_OK:
        raise SoftMushError(f"rust_softmax_f64 failed with status {st}")
    return list(out)


def log_softmax_f32(values: Sequence[float], lib: Optional[ctypes.CDLL] = None) -> List[float]:
    lib = lib or load_library()
    n = len(values)
    inp = (ctypes.c_float * n)(*values)
    out = (ctypes.c_float * n)()
    st = lib.softmush_log_softmax_f32(inp, out, n)
    if st != SOFTMUSH_OK:
        raise SoftMushError(f"softmush_log_softmax_f32 failed with status {st}")
    return list(out)


def log_softmax_f64(values: Sequence[float], lib: Optional[ctypes.CDLL] = None) -> List[float]:
    lib = lib or load_library()
    n = len(values)
    inp = (ctypes.c_double * n)(*values)
    out = (ctypes.c_double * n)()
    st = lib.softmush_log_softmax_f64(inp, out, n)
    if st != SOFTMUSH_OK:
        raise SoftMushError(f"softmush_log_softmax_f64 failed with status {st}")
    return list(out)


class _CallableGradList(list):
    """`list[float]` subclass that also supports legacy `tensor.grad()` call syntax."""

    def __call__(self) -> List[float]:
        return list(self)


def _infer_broadcast_shape(
    a: Optional[Tuple[int, ...]], b: Optional[Tuple[int, ...]]
) -> Optional[Tuple[int, ...]]:
    if a is None or b is None:
        return None
    ra, rb = list(reversed(a)), list(reversed(b))
    out: List[int] = []
    for i in range(max(len(ra), len(rb))):
        da = ra[i] if i < len(ra) else 1
        db = rb[i] if i < len(rb) else 1
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            return None
    out.reverse()
    return tuple(out)


def _infer_matmul_shape(
    a: Optional[Tuple[int, ...]], b: Optional[Tuple[int, ...]]
) -> Optional[Tuple[int, ...]]:
    if a is None or b is None or not a or not b:
        return None
    if len(a) == 1 and len(b) == 1:
        return ()
    if len(a) == 2 and len(b) == 2:
        return (a[0], b[1])
    if len(a) >= 2 and len(b) >= 2:
        batch = _infer_broadcast_shape(a[:-2], b[:-2])
        if batch is None:
            return None
        return batch + (a[-2], b[-1])
    return None


def _reshape_nested(flat: List[float], shape: Tuple[int, ...]) -> Any:
    if not shape:
        return flat[0] if flat else 0.0
    if len(shape) == 1:
        return list(flat)
    stride = 1
    for d in shape[1:]:
        stride *= d
    return [
        _reshape_nested(flat[i * stride : (i + 1) * stride], shape[1:]) for i in range(shape[0])
    ]


def _flatten_nested(obj: Any) -> Tuple[List[float], Tuple[int, ...]]:
    if isinstance(obj, (int, float)):
        return [float(obj)], ()
    if not isinstance(obj, (list, tuple)):
        raise TypeError(f"Expected nested list/tuple or float, got {type(obj).__name__}")
    if len(obj) == 0:
        return [], (0,)
    flat: List[float] = []
    sub_shape: Optional[Tuple[int, ...]] = None
    for item in obj:
        sub_flat, s = _flatten_nested(item)
        if sub_shape is None:
            sub_shape = s
        elif sub_shape != s:
            raise ValueError(f"Ragged nested sequence: {sub_shape} vs {s}")
        flat.extend(sub_flat)
    return flat, (len(obj),) + (sub_shape or ())


class Tensor:
    """RAII Python wrapper around an opaque `SoftMushTensor` autograd handle."""

    def __init__(
        self,
        data: Iterable[float] | None = None,
        shape: Optional[Sequence[int]] = None,
        requires_grad: bool = False,
        *,
        _handle: Optional[int] = None,
        _shape: Optional[Tuple[int, ...]] = None,
        lib: Optional[ctypes.CDLL] = None,
    ) -> None:
        self._lib = lib or load_library()
        self._requires_grad = bool(requires_grad)
        if _handle is not None:
            self._handle: Optional[int] = _handle
            self._shape: Optional[Tuple[int, ...]] = _shape
            return
        if data is None:
            raise ValueError("data must be provided when constructing Tensor")
        if shape is None:
            if isinstance(data, (list, tuple)) and data and isinstance(data[0], (list, tuple)):
                flat, inferred = _flatten_nested(data)
                shape_tuple = inferred
            else:
                flat = [float(v) for v in data]
                shape_tuple = (len(flat),)
        else:
            flat = [float(v) for v in data]
            shape_tuple = tuple(int(d) for d in shape)
        ndim = len(shape_tuple)
        c_data = (ctypes.c_float * len(flat))(*flat)
        c_shape = (ctypes.c_size_t * ndim)(*shape_tuple) if ndim > 0 else None
        h = self._lib.softmush_tensor_from_f32(c_data, c_shape, ndim, self._requires_grad)
        if not h:
            raise SoftMushError(
                f"softmush_tensor_from_f32 failed for shape={shape_tuple}, len(data)={len(flat)}"
            )
        self._handle = h
        self._shape = shape_tuple

    @classmethod
    def zeros(
        cls,
        shape: Sequence[int],
        *,
        requires_grad: bool = False,
        lib: Optional[ctypes.CDLL] = None,
    ) -> "Tensor":
        return cls.full(shape, 0.0, requires_grad=requires_grad, lib=lib)

    @classmethod
    def ones(
        cls,
        shape: Sequence[int],
        *,
        requires_grad: bool = False,
        lib: Optional[ctypes.CDLL] = None,
    ) -> "Tensor":
        return cls.full(shape, 1.0, requires_grad=requires_grad, lib=lib)

    @classmethod
    def full(
        cls,
        shape: Sequence[int],
        value: float,
        *,
        requires_grad: bool = False,
        lib: Optional[ctypes.CDLL] = None,
    ) -> "Tensor":
        shape_tuple = tuple(int(d) for d in shape)
        n = 1
        for d in shape_tuple:
            n *= d
        return cls([float(value)] * n, shape=shape_tuple, requires_grad=requires_grad, lib=lib)

    @classmethod
    def from_nested(
        cls,
        nested: Any,
        *,
        requires_grad: bool = False,
        lib: Optional[ctypes.CDLL] = None,
    ) -> "Tensor":
        flat, shape_tuple = _flatten_nested(nested)
        return cls(flat, shape=shape_tuple, requires_grad=requires_grad, lib=lib)

    @classmethod
    def from_numpy(
        cls,
        arr: Any,
        *,
        requires_grad: bool = False,
        lib: Optional[ctypes.CDLL] = None,
    ) -> "Tensor":
        import numpy as np

        a = np.ascontiguousarray(arr, dtype=np.float32)
        return cls(a.ravel().tolist(), shape=a.shape, requires_grad=requires_grad, lib=lib)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.softmush_tensor_free(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "Tensor":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @property
    def numel(self) -> int:
        return int(self._lib.softmush_tensor_numel(self._handle))

    @property
    def shape(self) -> Optional[Tuple[int, ...]]:
        return self._shape

    @property
    def requires_grad(self) -> bool:
        return self._requires_grad

    def data(self) -> List[float]:
        n = self.numel
        buf = (ctypes.c_float * n)()
        st = self._lib.softmush_tensor_copy_data(self._handle, buf, n)
        if st != SOFTMUSH_OK:
            raise SoftMushError(f"softmush_tensor_copy_data failed with status {st}")
        return list(buf)

    def to_list(self, *, nested: bool = False) -> Any:
        """Return tensor contents as a Python list (flat by default; nested if `nested=True`)."""
        flat = self.data()
        if nested and self._shape is not None:
            return _reshape_nested(flat, self._shape)
        return flat

    def to_numpy(self) -> Any:
        """Return tensor contents as a `numpy.ndarray` (requires optional `numpy`)."""
        import numpy as np

        arr = np.asarray(self.data(), dtype=np.float32)
        if self._shape is not None:
            arr = arr.reshape(self._shape)
        return arr

    def item(self) -> float:
        """Return scalar value of a 1-element tensor as a Python `float`."""
        n = self.numel
        if n != 1:
            raise ValueError(f"only 1-element tensors can be converted to Python scalars (numel={n})")
        return float(self.data()[0])

    def grad_list(self) -> Optional[List[float]]:
        """Explicit method returning the accumulated gradient list or `None`."""
        n = self.numel
        buf = (ctypes.c_float * n)()
        st = self._lib.softmush_tensor_copy_grad(self._handle, buf, n)
        if st == SOFTMUSH_NO_GRAD:
            return None
        if st != SOFTMUSH_OK:
            raise SoftMushError(f"softmush_tensor_copy_grad failed with status {st}")
        return list(buf)

    @property
    def grad(self) -> Optional[List[float]]:
        """Accumulated gradient as a `list[float]` (or `None` if unset).

        Also remains callable (`tensor.grad()`) when present for backwards compatibility.
        """
        g = self.grad_list()
        if g is None:
            return None
        return _CallableGradList(g)

    def set_requires_grad(self, requires_grad: bool) -> None:
        st = self._lib.softmush_tensor_set_requires_grad(self._handle, requires_grad)
        if st != SOFTMUSH_OK:
            raise SoftMushError(f"softmush_tensor_set_requires_grad failed with status {st}")
        self._requires_grad = bool(requires_grad)

    def zero_grad(self) -> None:
        st = self._lib.softmush_tensor_zero_grad(self._handle)
        if st != SOFTMUSH_OK:
            raise SoftMushError(f"softmush_tensor_zero_grad failed with status {st}")

    def backward(self) -> None:
        st = self._lib.softmush_tensor_backward(self._handle)
        if st != SOFTMUSH_OK:
            raise SoftMushError(f"softmush_tensor_backward failed with status {st}")

    def _wrap(
        self,
        h: Optional[int],
        op: str,
        *,
        shape: Optional[Tuple[int, ...]] = None,
        requires_grad: bool = False,
    ) -> "Tensor":
        if not h:
            raise SoftMushError(f"{op} returned NULL")
        return Tensor(
            _handle=h,
            _shape=shape,
            requires_grad=requires_grad,
            lib=self._lib,
        )

    def _coerce_other(self, other: Any) -> "Tensor":
        if isinstance(other, Tensor):
            return other
        if isinstance(other, (int, float)):
            return Tensor([float(other)], shape=(), requires_grad=False, lib=self._lib)
        raise TypeError(f"Unsupported operand type for Tensor: {type(other).__name__}")

    def __add__(self, other: Any) -> "Tensor":
        rhs = self._coerce_other(other)
        return self._wrap(
            self._lib.softmush_tensor_add(self._handle, rhs._handle),
            "softmush_tensor_add",
            shape=_infer_broadcast_shape(self._shape, rhs._shape),
            requires_grad=self._requires_grad or rhs._requires_grad,
        )

    def __radd__(self, other: Any) -> "Tensor":
        return self._coerce_other(other).__add__(self)

    def __mul__(self, other: Any) -> "Tensor":
        rhs = self._coerce_other(other)
        return self._wrap(
            self._lib.softmush_tensor_mul(self._handle, rhs._handle),
            "softmush_tensor_mul",
            shape=_infer_broadcast_shape(self._shape, rhs._shape),
            requires_grad=self._requires_grad or rhs._requires_grad,
        )

    def __rmul__(self, other: Any) -> "Tensor":
        return self._coerce_other(other).__mul__(self)

    def __matmul__(self, other: "Tensor") -> "Tensor":
        return self._wrap(
            self._lib.softmush_tensor_matmul(self._handle, other._handle),
            "softmush_tensor_matmul",
            shape=_infer_matmul_shape(self._shape, other._shape),
            requires_grad=self._requires_grad or other._requires_grad,
        )

    def softmax(self, dim: int = -1) -> "Tensor":
        resolved_dim = dim
        if dim < 0:
            if self._shape is None:
                raise ValueError("negative dim requires known Tensor.shape")
            resolved_dim = len(self._shape) + dim
        if resolved_dim < 0:
            raise ValueError(f"invalid softmax dim={dim} for shape={self._shape}")
        return self._wrap(
            self._lib.softmush_tensor_softmax(self._handle, resolved_dim),
            "softmush_tensor_softmax",
            shape=self._shape,
            requires_grad=self._requires_grad,
        )

    def relu(self) -> "Tensor":
        return self._wrap(
            self._lib.softmush_tensor_relu(self._handle),
            "softmush_tensor_relu",
            shape=self._shape,
            requires_grad=self._requires_grad,
        )

    def sum(self) -> "Tensor":
        return self._wrap(
            self._lib.softmush_tensor_sum(self._handle),
            "softmush_tensor_sum",
            shape=(),
            requires_grad=self._requires_grad,
        )

    def __repr__(self) -> str:
        return (
            f"Tensor(shape={self._shape}, numel={self.numel}, requires_grad={self._requires_grad})"
        )


# Re-export zero-dep PyTorch-like neural module & safetensors helpers cleanly.
from softmush_nn import (  # noqa: E402
    Linear,
    ReLU,
    SAFETENSORS_DTYPE_SIZES,
    SAFETENSORS_MAX_HEADER_BYTES,
    SOFTMUSH_CORE_SAFETENSORS_DTYPES,
    Sequential,
    SoftMushModule,
    Softmax,
    safetensors_info,
    write_safetensors_f32,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "SOFTMUSH_OK",
    "SOFTMUSH_NULL_POINTER",
    "SOFTMUSH_MISALIGNED",
    "SOFTMUSH_BAD_LENGTH",
    "SOFTMUSH_OVERLAP",
    "SOFTMUSH_INVALID_ARG",
    "SOFTMUSH_NO_GRAD",
    "SOFTMUSH_RUNTIME_ERR",
    "SOFTMUSH_GPU_BIT_CPU",
    "SOFTMUSH_GPU_BIT_CUDA",
    "SOFTMUSH_GPU_BIT_VULKAN",
    "SOFTMUSH_GPU_BIT_WGSL",
    "SOFTMUSH_GPU_BIT_OPENCL",
    "SM_CUDA_OK",
    "SM_CUDA_ERR_INVALID_ARG",
    "SM_CUDA_ERR_RUNTIME",
    "SM_CUDA_ERR_CUBLAS",
    "SM_CUDA_ERR_NO_DEVICE",
    "SM_CUDA_ERR_UNSUPPORTED",
    "SM_CUDA_ACT_RELU",
    "SM_CUDA_ACT_GELU_TANH",
    "SM_CUDA_ACT_SILU",
    "SM_CUDA_ACT_SIGMOID",
    "SM_CUDA_ACT_TANH",
    "SM_CUDA_BINOP_ADD",
    "SM_CUDA_BINOP_SUB",
    "SM_CUDA_BINOP_MUL",
    "SM_CUDA_BINOP_DIV",
    "SM_CUDA_GATE_SIGMOID",
    "SM_CUDA_GATE_SILU",
    "SM_VK_OK",
    "SM_VK_ERR_INVALID_ARG",
    "SM_VK_ERR_RUNTIME",
    "SM_VK_ERR_NO_DEVICE",
    "SM_VK_ACT_RELU",
    "SM_VK_ACT_GELU",
    "SM_VK_ACT_SILU",
    "SM_VK_ACT_SIGMOID",
    "SM_VK_ACT_TANH",
    "SM_VK_BIN_ADD",
    "SM_VK_BIN_SUB",
    "SM_VK_BIN_MUL",
    "SM_VK_BIN_DIV",
    "SmCudaDeviceInfo",
    "SmVkDeviceInfo",
    "CUDA_CORE_EXPORTS",
    "CUDA_OPTIONAL_EXPORTS",
    "VULKAN_CORE_EXPORTS",
    "SoftMushError",
    "load_library",
    "load_cuda_dll",
    "load_vulkan_dll",
    "version",
    "rust_softmax_version",
    "gpu_available_mask",
    "gpu_backend_summary",
    "softmax_f32",
    "softmax_f64",
    "log_softmax_f32",
    "log_softmax_f64",
    "Tensor",
    "SoftMushModule",
    "Linear",
    "ReLU",
    "Softmax",
    "Sequential",
    "safetensors_info",
    "write_safetensors_f32",
    "SAFETENSORS_DTYPE_SIZES",
    "SAFETENSORS_MAX_HEADER_BYTES",
    "SOFTMUSH_CORE_SAFETENSORS_DTYPES",
]


if __name__ == "__main__":
    print("softmush version:", version(), "| rust-softmax ABI:", rust_softmax_version())
    print(f"gpu mask: 0x{gpu_available_mask():02x} | summary: {gpu_backend_summary()}")
    probs = softmax_f64([1.0, 2.0, 3.0])
    lprobs = log_softmax_f64([1.0, 2.0, 3.0])
    print("softmax([1,2,3]):", [round(p, 6) for p in probs], "sum:", sum(probs))
    print("exp(log_softmax):", [round(math.exp(lp), 6) for lp in lprobs])

    x = Tensor([1.0, -2.0, 3.0, 4.0], shape=(2, 2), requires_grad=True)
    w = Tensor([0.5, -0.5, 1.0, 2.0], shape=(2, 2), requires_grad=True)
    loss = (x @ w).relu().sum()
    loss.backward()
    print("tensor loss:", loss.data(), "grad_x:", x.grad(), "grad_w:", w.grad())

