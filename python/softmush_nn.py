"""PyTorch-like zero-dependency neural module & safetensors helpers for SoftMush.

Uses only the Python standard library + `softmush.Tensor` (`ctypes` FFI into `softmush_ffi`).
Re-exported at top level from `softmush` so users can do either:

    import softmush as sm
    from softmush import SoftMushModule, Linear, Sequential, safetensors_info
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import random
import struct
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from softmush import Tensor

# Exact HuggingFace / softmush-core safetensors limits & dtype element sizes.
SAFETENSORS_MAX_HEADER_BYTES = 100 * 1024 * 1024
SAFETENSORS_DTYPE_SIZES: Dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}
SOFTMUSH_CORE_SAFETENSORS_DTYPES = frozenset(
    {"F32", "BF16", "F16", "F8_E4M3", "I8", "U8", "I32", "I64"}
)


def _tensor_cls() -> Any:
    import softmush

    return softmush.Tensor


class SoftMushModule:
    """Minimal PyTorch-style `nn.Module` base class backed by `softmush.Tensor`.

    Automatically registers any `Tensor` attribute with `requires_grad=True` as a
    parameter and any nested `SoftMushModule` attribute as a submodule.
    """

    def __init__(self) -> None:
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_modules", {})

    def _ensure_registries(self) -> None:
        if "_parameters" not in self.__dict__:
            object.__setattr__(self, "_parameters", {})
        if "_modules" not in self.__dict__:
            object.__setattr__(self, "_modules", {})

    def register_parameter(self, name: str, param: Optional["Tensor"]) -> None:
        self._ensure_registries()
        self._modules.pop(name, None)
        if param is None:
            self._parameters.pop(name, None)
        else:
            self._parameters[name] = param
        object.__setattr__(self, name, param)

    def register_module(self, name: str, module: Optional["SoftMushModule"]) -> None:
        self._ensure_registries()
        self._parameters.pop(name, None)
        if module is None:
            self._modules.pop(name, None)
        else:
            self._modules[name] = module
        object.__setattr__(self, name, module)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_parameters", "_modules"):
            object.__setattr__(self, name, value)
            return
        self._ensure_registries()
        tensor_cls = _tensor_cls()
        if isinstance(value, SoftMushModule):
            self._parameters.pop(name, None)
            self._modules[name] = value
        elif isinstance(value, tensor_cls) and getattr(value, "requires_grad", False):
            self._modules.pop(name, None)
            self._parameters[name] = value
        else:
            self._parameters.pop(name, None)
            self._modules.pop(name, None)
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        self._ensure_registries()
        self._parameters.pop(name, None)
        self._modules.pop(name, None)
        object.__delattr__(self, name)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(f"{type(self).__name__}.forward() is not implemented")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def children(self) -> Iterator["SoftMushModule"]:
        self._ensure_registries()
        yield from self._modules.values()

    def named_children(self) -> Iterator[Tuple[str, "SoftMushModule"]]:
        self._ensure_registries()
        yield from self._modules.items()

    def named_modules(self, prefix: str = "") -> Iterator[Tuple[str, "SoftMushModule"]]:
        self._ensure_registries()
        yield prefix, self
        for name, mod in self._modules.items():
            sub_prefix = f"{prefix}.{name}" if prefix else name
            yield from mod.named_modules(sub_prefix)

    def modules(self) -> Iterator["SoftMushModule"]:
        for _, mod in self.named_modules():
            yield mod

    def named_parameters(
        self, prefix: str = "", recurse: bool = True
    ) -> Iterator[Tuple[str, "Tensor"]]:
        self._ensure_registries()
        seen: set[int] = set()
        for name, param in self._parameters.items():
            pid = id(param)
            if pid not in seen:
                seen.add(pid)
                full = f"{prefix}.{name}" if prefix else name
                yield full, param
        if recurse:
            for mname, mod in self._modules.items():
                sub_prefix = f"{prefix}.{mname}" if prefix else mname
                for pname, param in mod.named_parameters(prefix=sub_prefix, recurse=True):
                    pid = id(param)
                    if pid not in seen:
                        seen.add(pid)
                        yield pname, param

    def parameters(self, recurse: bool = True) -> Iterator["Tensor"]:
        for _, p in self.named_parameters(recurse=recurse):
            yield p

    def num_parameters(self, recurse: bool = True) -> int:
        return sum(p.numel for p in self.parameters(recurse=recurse))

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def state_dict(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for name, param in self.named_parameters():
            out[name] = {
                "shape": list(param.shape) if param.shape is not None else [param.numel],
                "data": param.to_list(),
            }
        return out

    def extra_repr(self) -> str:
        return ""

    def __repr__(self) -> str:
        self._ensure_registries()
        extra = self.extra_repr()
        if not self._modules:
            return f"{type(self).__name__}({extra})"
        lines = [f"{type(self).__name__}("]
        if extra:
            lines.append(f"  {extra}")
        for name, mod in self._modules.items():
            mod_str = repr(mod).replace("\n", "\n  ")
            lines.append(f"  ({name}): {mod_str}")
        lines.append(")")
        return "\n".join(lines)


class Linear(SoftMushModule):
    """Affine linear layer `y = x @ weight + bias` backed by `softmush.Tensor`.

    Weight has shape `(in_features, out_features)` so forward is directly `x @ self.weight`
    with deterministic pure-Python Xavier-uniform initialization.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError(f"Linear dimensions must be positive, got ({in_features}, {out_features})")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        tensor_cls = _tensor_cls()
        rng = random.Random(seed)
        bound = math.sqrt(6.0 / (self.in_features + self.out_features))
        w_data = [rng.uniform(-bound, bound) for _ in range(self.in_features * self.out_features)]
        self.weight = tensor_cls(w_data, shape=(self.in_features, self.out_features), requires_grad=True)
        if bias:
            self.bias: Optional["Tensor"] = tensor_cls(
                [0.0] * self.out_features, shape=(1, self.out_features), requires_grad=True
            )
        else:
            self.bias = None

    def forward(self, x: "Tensor") -> "Tensor":
        y = x @ self.weight
        if self.bias is not None:
            y = y + self.bias
        return y

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}"
        )


class ReLU(SoftMushModule):
    """Elementwise ReLU activation module."""

    def forward(self, x: "Tensor") -> "Tensor":
        return x.relu()


class Softmax(SoftMushModule):
    """Softmax module along `dim`."""

    def __init__(self, dim: int = -1) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, x: "Tensor") -> "Tensor":
        return x.softmax(self.dim)

    def extra_repr(self) -> str:
        return f"dim={self.dim}"


class Sequential(SoftMushModule):
    """Sequential container chaining `SoftMushModule` layers in order."""

    def __init__(self, *modules: SoftMushModule) -> None:
        super().__init__()
        for idx, mod in enumerate(modules):
            if not isinstance(mod, SoftMushModule):
                raise TypeError(f"Sequential expects SoftMushModule, got {type(mod).__name__}")
            self.register_module(str(idx), mod)

    def forward(self, x: Any) -> Any:
        out = x
        for mod in self.children():
            out = mod(out)
        return out


def safetensors_info(path: os.PathLike[str] | str) -> Dict[str, Any]:
    """Pure-Python zero-dependency `.safetensors` header inspector.

    Matches `softmush-core`'s binary `safetensors` layout and validation rules:
      1. 8-byte little-endian unsigned header length `N` (`N <= 100 MiB`).
      2. `N` bytes of UTF-8 JSON header (`__metadata__` + tensor entries).
      3. Non-overlapping, in-bounds little-endian payload ranges matching `prod(shape) * elem_size`.

    Reads only the header (never loads tensor weights into RAM), so it is instantaneous
    even on multi-gigabyte checkpoints.
    """
    p = pathlib.Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"safetensors file not found: {p}")

    file_size = p.stat().st_size
    if file_size < 8:
        raise ValueError(f"safetensors file too small ({file_size} bytes < 8): {p}")

    with p.open("rb") as f:
        header_len_bytes = f.read(8)
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        if header_len > SAFETENSORS_MAX_HEADER_BYTES:
            raise ValueError(
                f"safetensors header length {header_len} exceeds max {SAFETENSORS_MAX_HEADER_BYTES}"
            )
        if 8 + header_len > file_size:
            raise ValueError(
                f"safetensors header length {header_len} exceeds file size {file_size}"
            )
        header_raw = f.read(header_len)

    try:
        header_obj = json.loads(header_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid safetensors JSON header in {p}: {exc}") from exc

    if not isinstance(header_obj, dict):
        raise ValueError("safetensors header JSON root must be an object")

    payload_bytes = file_size - (8 + header_len)
    metadata: Dict[str, str] = {}
    tensors: Dict[str, Dict[str, Any]] = {}
    spans: List[Tuple[int, int, str]] = []
    total_params = 0
    total_tensor_bytes = 0

    for name, entry in header_obj.items():
        if name == "__metadata__":
            if not isinstance(entry, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in entry.items()
            ):
                raise ValueError("safetensors __metadata__ must be a dict[str, str]")
            metadata = dict(entry)
            continue

        if not isinstance(entry, dict):
            raise ValueError(f"safetensors tensor entry '{name}' must be an object")

        dtype = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if not isinstance(dtype, str):
            raise ValueError(f"tensor '{name}' missing string 'dtype'")
        if not isinstance(shape, list) or not all(
            isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape
        ):
            raise ValueError(f"tensor '{name}' has invalid 'shape': {shape!r}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(o, int) and not isinstance(o, bool) and o >= 0 for o in offsets)
        ):
            raise ValueError(f"tensor '{name}' has invalid 'data_offsets': {offsets!r}")

        begin, end = offsets[0], offsets[1]
        if begin > end or end > payload_bytes:
            raise ValueError(
                f"tensor '{name}' offsets [{begin}, {end}] out of payload bounds [0, {payload_bytes}]"
            )

        numel = 1
        for dim in shape:
            numel *= dim
        nbytes = end - begin

        elem_size = SAFETENSORS_DTYPE_SIZES.get(dtype)
        if elem_size is not None and numel * elem_size != nbytes:
            raise ValueError(
                f"tensor '{name}' byte length mismatch: offsets span {nbytes} bytes "
                f"but shape {shape} x {dtype} ({elem_size} B) expects {numel * elem_size} bytes"
            )

        if nbytes > 0:
            spans.append((begin, end, name))

        tensors[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "numel": numel,
            "nbytes": nbytes,
            "data_offsets": [begin, end],
            "softmush_core_supported": dtype in SOFTMUSH_CORE_SAFETENSORS_DTYPES,
        }
        total_params += numel
        total_tensor_bytes += nbytes

    # Check for overlapping tensor data spans (matching softmush-core strict validation).
    spans.sort(key=lambda item: (item[0], item[1]))
    for idx in range(1, len(spans)):
        prev_begin, prev_end, prev_name = spans[idx - 1]
        cur_begin, cur_end, cur_name = spans[idx]
        if cur_begin < prev_end:
            raise ValueError(
                f"overlapping safetensors ranges: '{prev_name}' [{prev_begin}, {prev_end}] "
                f"and '{cur_name}' [{cur_begin}, {cur_end}]"
            )

    return {
        "path": str(p),
        "file_size": file_size,
        "header_size": header_len,
        "data_offset_base": 8 + header_len,
        "payload_bytes": payload_bytes,
        "metadata": metadata,
        "tensor_count": len(tensors),
        "total_params": total_params,
        "total_tensor_bytes": total_tensor_bytes,
        "tensors": tensors,
    }


def write_safetensors_f32(
    path: os.PathLike[str] | str,
    tensors: Mapping[str, Tuple[Sequence[int], Sequence[float]]],
    metadata: Optional[Mapping[str, str]] = None,
) -> pathlib.Path:
    """Zero-dependency pure-Python writer for F32 `.safetensors` files.

    Matches `softmush-core`'s binary `safetensors` format so checkpoints can be written
    in Python and loaded directly in Rust (`softmush_core::load_safetensors`) or HuggingFace.
    """
    p = pathlib.Path(path)
    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    payload_parts: List[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        shape_seq, values_seq = tensors[name]
        shape = [int(d) for d in shape_seq]
        values = [float(v) for v in values_seq]
        expected = 1
        for dim in shape:
            if dim < 0:
                raise ValueError(f"negative dimension in shape for '{name}': {shape}")
            expected *= dim
        if len(values) != expected:
            raise ValueError(
                f"tensor '{name}' value count {len(values)} != shape product {expected}"
            )
        raw = struct.pack(f"<{len(values)}f", *values) if values else b""
        end = offset + len(raw)
        header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [offset, end],
        }
        payload_parts.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for part in payload_parts:
            f.write(part)
    return p


__all__ = [
    "SAFETENSORS_DTYPE_SIZES",
    "SAFETENSORS_MAX_HEADER_BYTES",
    "SOFTMUSH_CORE_SAFETENSORS_DTYPES",
    "SoftMushModule",
    "Linear",
    "ReLU",
    "Softmax",
    "Sequential",
    "safetensors_info",
    "write_safetensors_f32",
]
