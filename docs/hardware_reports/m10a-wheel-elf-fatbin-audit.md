# M10a Day-1 Upstream Wheel ELF & Fatbin PTX Audit

**Date:** 2026-12-17  
**Branch:** `feat/m10-pytorch-vllm-serving`  
**Scope:** Exact ELF `DT_NEEDED`, `DT_RPATH`, GNU symbol version (`SHT_GNU_verneed`), and `0xBA55ED50` fatbin `FATBIN_KIND_PTX` (`kind = 1`) / ELF cubin (`kind = 2`) audit of official PyPI PyTorch (`cu124`, `cu126`, `cu128`, `cu130`, `nightly/cu130`), Triton, and vLLM Linux `x86_64` wheels.

---

## 1. Critical Finding: Stable vs. Nightly PyTorch PTX Coverage

AMDA executes portable PTX (`kind = 1`) and native AMDGPU HSACOs (`0x414D`), not proprietary NVIDIA SASS cubins (`kind = 2`). Auditing official PyTorch `cp312-cp312-manylinux`/`linux_x86_64` wheels reveals:

| Wheel | File (`libtorch_cuda.so`) | Fatbins (`0xBA55ED50`) | PTX (`kind = 1`) | ELF SASS (`kind = 2`) | Compression / Arch |
| --- | --- | ---: | ---: | ---: | --- |
| `torch==2.6.0+cu124` (first 252 MiB) | `860.8 MiB` | `78` | **`0`** | `547` | SASS `[50, 60, 70, 75, 80, 86, 90]` |
| `torch==2.7.1+cu126` | full | — | **`0`** | `2,651` | SASS only |
| `torch==2.11.0+cu128` | `870.45 MiB` | `444` | **`0`** | `2,729` | SASS `[75, 80, 86, 89, 90, 100, 120]` |
| `torch==2.14.1+cu130` | `479.5 MiB` | `475` | **`0`** | `2,975` | SASS `[75..121]` (`code=sm_*`, no `+PTX`) |
| **`torch==2.16.0.dev20261102+cu130`** (`nightly/cu130`) | `581.2 MiB` | `535` | **`477`** | `3,045` | **`-gencode arch=compute_120,code=compute_120`**, `flags=0x8011` (`ZSTD`, magic `28 b5 2f fd`) |

### Upstream `vllm` Wheel Fatbin Audit

| Extension `.so` | Size | Fatbins | PTX (`kind = 1`) | PTX Archs | ELF Archs |
| --- | ---: | ---: | ---: | --- | --- |
| `_C_stable_libtorch.abi3.so` | `88.43 MiB` | `118` | **`21`** | `[80, 89, 90]` | `[75..120]` |
| `_moe_C_stable_libtorch.abi3.so` | `31.66 MiB` | `34` | **`11`** | `[80]` | `[75..120]` |
| `_vllm_fa2_C.abi3.so` | `41.83 MiB` | `76` | **`76`** | `[80]` | `[80]` |
| `_vllm_fa3_C.abi3.so` | `53.48 MiB` | `192` | `0` | `[]` | `[90]` |
| `_deepselect_C` / `_flashkda_C` / `_flashmla_C` | `0.21–4.69 MiB` | `1–78` | `0` | `[]` | `[90, 100, 120]` |

**Architectural Conclusion:**
1. **Unmodified upstream PyTorch target**: `nightly/cu130` (`torch-2.16.0.dev20261102+cu130` + `triton==3.9.0`) provides real ZSTD-compressed `compute_120` PTX (`477/535` fatbins) across ATen CUDA kernels, while `vllm` V1 with `VLLM_ATTENTION_BACKEND=TRITON_ATTN` avoids SASS-only FA3/FlashInfer cubins.
2. **Dual CUDA 12 & CUDA 13 ABI**: Supporting both `@...so.12` and `@...so.13` symbol versions across `amda-cuda`, `amda-cublas`, `amda-nvrtc`, and `amda-compat` satisfies both `cu128` extensions (`_C_stable_libtorch`, `_vllm_fa2_C`) and `cu130` PyTorch/vLLM wheels.
3. **Clear SASS-only guardrail**: `amda python-setup` stream-scans `torch/lib/libtorch_cuda.so` for `kind=1` PTX and warns immediately on SASS-only builds, while `amda-cuda` returns `CUDA_ERROR_NO_BINARY_FOR_GPU` (`209`) with guidance to `nightly/cu130` or `TORCH_CUDA_ARCH_LIST="8.9+PTX"`.

---

## 2. Exact ELF `DT_NEEDED`, `RPATH`, & `VERNEED` Closure

### `torch==2.11.0+cu128` & `torch==2.16.0.dev20261102+cu130`
- **DT_RPATH** in `libtorch_cuda.so`, `libtorch_python.so`, `libc10_cuda.so`, `libtorch_global_deps.so` embeds `$ORIGIN/../../nvidia/*/lib`, and `torch/__init__.py` `_preload_cuda_deps()` calls `ctypes.CDLL(abs_path, RTLD_GLOBAL)` directly on wheel `nvidia/*/lib/lib*.so*` files (bypassing `LD_LIBRARY_PATH`).
  - **Fix (`M10a`)**: `amda python-setup [--venv PATH]` overlays every `site-packages/{nvidia,cuda*,nvshmem}/**/lib/lib*.so*` with symlinks pointing to `/opt/amda/lib` AMDA shims.
- **Required SONAMEs & GNU Symbol Versions**:
  - `libamda_cuda.so`: `libcuda.so.1` (unversioned), `libcudart.so.12`, `libcudart.so.13`
  - `libamda_cublas.so`: `libcublas.so.12`, `libcublas.so.13`, `libcublasLt.so.12`, `libcublasLt.so.13` (`160` `libcublas.so.13` + `libcublasLt.so.13` undefined symbols audited in `libtorch_cuda.so` & `libtorch_cuda_linalg.so`)
  - `libamda_nccl.so`: `libnccl.so.2` (`38`–`59` unversioned `nccl*` symbols)
  - `libamda_nvml.so`: `libnvidia-ml.so.1` (`pynvml` / `vllm` platform discovery)
  - `libamda_nvrtc.so`: `libnvrtc.so.12`, `libnvrtc.so.13`, `libnvrtc-builtins.so` (`13` versioned `nvrtc*` symbols)
  - `libamda_compat.so`: `libcurand.so.10`, `libcudnn.so.9`, `libcusparse.so.12` (`98` symbols), `libcusparseLt.so.0` (`16` unversioned symbols), `libcusolver.so.11`, `libcusolver.so.12`, `libcufft.so.11`, `libcufft.so.12`, `libnvJitLink.so.12`, `libnvJitLink.so.13`, `libcufile.so.0`, `libcupti.so.12`, `libcupti.so.13`, `libnvToolsExt.so.1`, `libnvshmem_host.so.3` (`21` `NVSHMEM`-versioned symbols including `nvshmemx_cumodule_init`, required by `libtorch_nvshmem.so`)

### Upstream KFD DMA-BUF IPC UAPI (`include/uapi/linux/kfd_ioctl.h`)
- Verified struct sizes and ioctl numbers for mainline kernels without proprietary `amdgpu-dkms` `AMDKFD_IOC_IPC_*` ioctls:
  - `AMDKFD_IOC_IMPORT_DMABUF = _IOWR('K', 0x1D, 24B)` (`va_addr: u64, handle: u64, gpu_id: u32, dmabuf_fd: u32`)
  - `AMDKFD_IOC_EXPORT_DMABUF = _IOWR('K', 0x24, 16B)` (`handle: u64, flags: u32, dmabuf_fd: u32`, `O_RDWR | O_CLOEXEC`)
- Transported across OS processes over Unix domain sockets via `SCM_RIGHTS` (`amda_runtime::ipc`).
