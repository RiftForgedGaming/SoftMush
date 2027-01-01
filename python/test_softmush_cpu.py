"""100% CPU-only unit tests for the SoftMush Python package.

Zero CUDA/Vulkan/PyTorch GPU calls. Uses only the Python standard library (`unittest`).
Run via:
    python python/test_softmush_cpu.py
"""

from __future__ import annotations

import json
import math
import pathlib
import struct
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import softmush as sm  # noqa: E402


class TestSoftMushCpu(unittest.TestCase):
    def test_versions_and_gpu_probe(self) -> None:
        self.assertEqual(sm.version(), "0.1.0")
        self.assertEqual(sm.rust_softmax_version(), "0.1.0")
        mask = sm.gpu_available_mask()
        self.assertTrue(mask & sm.SOFTMUSH_GPU_BIT_CPU)
        summary = sm.gpu_backend_summary()
        self.assertIn("cpu=ok", summary)

    def test_softmax(self) -> None:
        probs = sm.softmax_f64([1.0, 2.0, 3.0])
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        lprobs = sm.log_softmax_f64([1.0, 2.0, 3.0])
        for p, lp in zip(probs, lprobs):
            self.assertAlmostEqual(p, math.exp(lp), places=12)

    def test_tensor_ergonomics_and_autograd(self) -> None:
        x = sm.Tensor([1.0, -2.0, 3.0, 4.0], shape=(2, 2), requires_grad=True)
        w = sm.Tensor([0.5, -0.5, 1.0, 2.0], shape=(2, 2), requires_grad=True)
        self.assertIsNone(x.grad)
        self.assertEqual(x.shape, (2, 2))
        self.assertEqual(x.to_list(), [1.0, -2.0, 3.0, 4.0])
        self.assertEqual(x.to_list(nested=True), [[1.0, -2.0], [3.0, 4.0]])

        loss = ((x @ w) * 1.0 + 0.0).relu().sum()
        self.assertAlmostEqual(loss.item(), 12.0, places=5)
        loss.backward()

        # Both property `.grad` and legacy callable `.grad()` work identically.
        self.assertIsInstance(x.grad, list)
        self.assertEqual(x.grad, [0.0, 0.0, 0.0, 3.0])
        self.assertEqual(x.grad(), [0.0, 0.0, 0.0, 3.0])
        self.assertEqual(w.grad, [3.0, 3.0, 4.0, 4.0])
        self.assertEqual(w.grad(), [3.0, 3.0, 4.0, 4.0])

        x.zero_grad()
        self.assertIsNone(x.grad)

        with self.assertRaises(ValueError):
            x.item()

    def test_softmush_module_and_linear_mlp(self) -> None:
        net = sm.Sequential(
            sm.Linear(3, 4, bias=True, seed=7),
            sm.ReLU(),
            sm.Linear(4, 2, bias=True, seed=11),
        )
        # 3*4 + 4 + 4*2 + 2 = 26 parameters
        self.assertEqual(net.num_parameters(), 26)
        param_names = [name for name, _ in net.named_parameters()]
        self.assertEqual(param_names, ["0.weight", "0.bias", "2.weight", "2.bias"])

        x = sm.Tensor.from_nested([[1.0, -0.5, 2.0], [0.25, 1.5, -1.0]], requires_grad=True)
        out = net(x)
        self.assertEqual(out.shape, (2, 2))
        probs = sm.Softmax(dim=-1)(out)
        self.assertEqual(probs.shape, (2, 2))
        self.assertAlmostEqual(probs.sum().item(), 2.0, places=5)

        loss = out.sum()
        loss.backward()
        for _, p in net.named_parameters():
            self.assertIsNotNone(p.grad)
            self.assertEqual(len(p.grad), p.numel)
        sd = net.state_dict()
        self.assertEqual(set(sd.keys()), {"0.weight", "0.bias", "2.weight", "2.bias"})
        net.zero_grad()
        for p in net.parameters():
            self.assertIsNone(p.grad)

    def test_safetensors_info_roundtrip_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "tiny.safetensors"
            sm.write_safetensors_f32(
                p,
                {
                    "w": ([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                    "b": ([3], [0.1, 0.2, 0.3]),
                },
                metadata={"format": "pt", "engine": "softmush"},
            )
            info = sm.safetensors_info(p)
            self.assertEqual(info["tensor_count"], 2)
            self.assertEqual(info["total_params"], 9)
            self.assertEqual(info["total_tensor_bytes"], 36)
            self.assertEqual(info["metadata"], {"format": "pt", "engine": "softmush"})
            self.assertEqual(info["tensors"]["w"]["dtype"], "F32")
            self.assertEqual(info["tensors"]["w"]["shape"], [2, 3])
            self.assertTrue(info["tensors"]["w"]["softmush_core_supported"])

            # Overlapping offset rejection
            bad_overlap = pathlib.Path(tmp) / "overlap.safetensors"
            hdr = json.dumps(
                {
                    "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                    "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
                }
            ).encode("utf-8")
            bad_overlap.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 12)
            with self.assertRaises(ValueError):
                sm.safetensors_info(bad_overlap)

            # Byte length mismatch rejection
            bad_len = pathlib.Path(tmp) / "badlen.safetensors"
            hdr2 = json.dumps(
                {"a": {"dtype": "F32", "shape": [3], "data_offsets": [0, 8]}}
            ).encode("utf-8")
            bad_len.write_bytes(struct.pack("<Q", len(hdr2)) + hdr2 + b"\x00" * 8)
            with self.assertRaises(ValueError):
                sm.safetensors_info(bad_len)

    def test_cpu_safe_gpu_dll_loaders(self) -> None:
        cuda_lib = sm.load_cuda_dll(strict=True)
        self.assertEqual(len(cuda_lib.missing_core_exports), 0)
        self.assertTrue(cuda_lib.has_export("sm_cuda_gemm_bf16_tc"))
        self.assertIsInstance(cuda_lib.optional_exports, dict)

        vk_lib = sm.load_vulkan_dll(strict=True)
        self.assertEqual(len(vk_lib.missing_core_exports), 0)
        self.assertEqual(len(vk_lib.available_exports), 11)
        self.assertTrue(vk_lib.has_export("sm_vk_gemm_f32"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
