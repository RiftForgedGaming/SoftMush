# SoftMush Vulkan 1.1+ Compute Backend (`softmush_vulkan`)

Portable Vulkan 1.1 / SPIR-V 1.3 compute backend loaded at run time by `softmush-gpu`
(`VulkanBackend`). It uses no vendor extensions and enables `VK_KHR_portability_enumeration`
when present, so it runs on NVIDIA, AMD, Intel, Android and macOS (MoltenVK).

## Shaders (`shaders/*.comp`)

| Shader | Operation |
|---|---|
| `gemm.comp` | 16x16 tiled SGEMM (`trans_a`, `trans_b`, `alpha`, `beta`) |
| `softmax.comp` | Row-wise softmax and log-softmax |
| `norm.comp` | LayerNorm and RMSNorm with optional weight/bias |
| `activations.comp` | Unary activations, binary ops, OCP FP8 E4M3FN quantize/dequantize |

The shaders are compiled offline with `glslc`, validated with `spirv-val`, and embedded into
`shaders_spv.h`, so there is no shader compilation at run time.

## C ABI (`softmush_vulkan.h`)

`sm_vk_device_info`, `sm_vk_init`, `sm_vk_shutdown`, `sm_vk_gemm_f32`, `sm_vk_softmax_f32`,
`sm_vk_log_softmax_f32`, `sm_vk_layernorm_f32`, `sm_vk_rmsnorm_f32`, `sm_vk_activation_f32`,
`sm_vk_binary_op_f32`, `sm_vk_fp8_quant_dequant_f32`.

## Build

```powershell
pwsh -File vulkan_backend/build_vulkan.ps1 [-OutDir out]   # needs Vulkan SDK + MSVC
```

The script regenerates `shaders_spv.h`, builds the DLL and checks its exports.
