# M10 Work-in-Progress Status (`feat/m10-pytorch-vllm-serving`)

- **Branch**: `feat/m10-pytorch-vllm-serving`
- **Draft PR**: `#18` (`https://github.com/cleett/amda/pull/18`)
- **Latest pushed commits prior to WIP**:
  - `ed18be2` — M10c multi-process xGMI4 / DMA-BUF NCCL IPC (`crates/amda-nccl/src/mp.rs`) + `include/amda_nccl.h`
  - `71a69de` — MI300X bring-up fixes (`cuMemGetAddressRange(_v2)`, `cuStreamWriteValue32(_v2)`, `cuStreamGetCtx(_v2)`, `cuKernelGetAttribute`, non-sticky `cudaGetDriverEntryPoint*` status, NVML telemetry/UUID/conf-compute/NVLink queries, Clang `.cu` same-version `.ll -> .o` lowering, serialized `amda-cuda` test lock)
  - `597c9f5` — `amda-compat` CUPTI symbols (`cuptiGetCallbackName`, `cuptiActivityEnableCudaEventDeviceTimestamps`)

---

## Uncommitted WIP Changes Included in This Checkpoint

1. **Lazy VA-only VMM reservations for KFD (`crates/amda-hal/src/{backend.rs,kfd.rs}`, `crates/amda-runtime/src/{memory.rs,context.rs}`)**:
   - Added `DeviceBackend::{reserve_va, release_va, alloc_vram_at}` (`KfdBackend` & `SharedKfdBackend`).
   - Added `hw_lazy` VMM tracking (`VmmRegistry::{register_lazy_reservation, is_lazy_va, record_lazy_bo, take_lazy_bos_overlapping}`) so `cuMemAddressReserve` under `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` no longer pre-allocates physical VRAM up front, instead allocating fixed-VA BOs on `cuMemMap` and re-sealing `PROT_NONE` holes on `cuMemUnmap` (preserving partial-unmap survivors).
   - Updated `Context::vmm_address_reserve` to cap VA-only reservations on hardware backends at `2x` device VRAM.
2. **NVML synthetic CUDA PCI Bus ID resolution (`crates/amda-nvml/src/lib.rs`)**:
   - `nvmlDeviceGetHandleByPciBusId_v2` now also resolves synthetic `0000:00:<ordinal>.0` bus IDs returned by `amda-cuda`'s `cuDeviceGetPCIBusId` (fixing PyTorch `c10/cuda/PeerToPeerAccess.cpp:102` assert).
3. **Lazy PTX dump hook (`crates/amda-runtime/src/module.rs`)**:
   - Added `AMDA_DUMP_PTX_DIR` debug env var in `LoadedModule::get_function` to capture lazily compiled PTX entries to disk for inspection.

---

## Verified Passing on Live `1× AMD Instinct MI300X` (`gfx942`, `amddeveloperclou-rocm102`)

- **Packaging & cleanroom gates**:
  - Core tarball `< 25 MiB` (`13.81 MiB` observed on `1× MI300X`)
  - Debian `.deb` `< 15 MiB` (`7,525,000` bytes / `7.18 MiB` observed on droplet `630881935`)
  - `BAD_LDD=0` across all `libamda_*.so` shims (zero `/opt/rocm` or NVIDIA `.so` dependencies)
  - `BAD_MAPS=0` in `/proc/self/maps` under PyTorch `2.16.0.dev20261102+cu130`
- **CLI & toolchain diagnostics**:
  - `amda doctor` reported `HEALTHY` (with Ubuntu `llvm` + `lld` installed; note DevCloud `amddeveloperclou-rocm102` omits standalone `llc` in `/opt/rocm/llvm/bin`, so `m10_{1x,8x}_verify.sh` ensure `llvm` and `lld` packages are present).
- **KFD Rust regression tests**:
  - Passed across `amda-cli` (3/3), `amda-compat` (2/2), `amda-cublas` (15/15), `amda-cuda` (6/6 + integration tests), `amda-elf` (7/7), `amda-hal` (16/16), `amda-nccl` (3/3), `amda-nvml` (6/6), `amda-nvrtc` (1/1), `amda-runtime` (38/38), `amda-compiler --lib` (48/48) with `DMESG_DELTA=0`.
- **Unmodified upstream Python stack (`torch nightly/cu130` + `vllm 0.35.0`)**:
  - `torch 2.16.0.dev20261102+cu130` imports cleanly; `torch.cuda.is_available() == True`, `AMD GPU (gfx942)`, default capability `(8, 9)`, `AMDA_CUDA_ARCH=80|90` overrides verified.
  - `vllm 0.35.0` imports cleanly (`--no-deps` + pure-Python deps only).
  - `pynvml` reports device count, `191 GiB` VRAM, PCI slot, temperature, power draw.
  - `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` VMM `alloc`/`fill_`/`empty_cache`/coalesce passes (`big[0] == 3.25`, `big[-1] == 3.25`).
  - Cross-process `cudaIpcGetMemHandle` / `cudaIpcOpenMemHandle` bit-exact (after passing 64-byte `cudaIpcMemHandle_t` struct by value in test worker).
  - Isolated CUDA Graph capture & replay on `FP16` matmul + add passes with `maxdiff = 0.0`.

---

## Remaining Bugs Found & Next Steps on Resume

### 1. Two Open PTX-to-AMDGPU Codegen Bugs (Observed on `1× MI300X`)
Note: Droplet `630881935` had already terminated (`active_droplets=0`, `[]`) before final log sync; set `AMDA_DUMP_PTX_DIR=/tmp/ptxd` to re-capture the exact `FillFunctorIb` and `reduce_kernel` PTX entries on demand.

1. **Sub-32-bit global store (`st.global.u8` / `FillFunctorIb`)**
   - **Symptom**: `torch.ones(7, dtype=torch.bool, device="cuda")` (and `torch.uint8`) produces `[1, 0, 0, 0, 1, 0, 0]` instead of all `1`s (`float16` works).
   - **PTX pattern** (`_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_11FillFunctorIbEE...`):
     `ld.param.u8 %rs2, [...];` followed by `st.global.u8 [%rd4], %rs2;` (tail loop) and `prmt.b32` + `st.global.u32` (vectorized loop). Suspect sub-32-bit `st.global.u8` / `%rs2` register width or address/store lowering under Tier 0/Tier 1; affects `torch.isfinite(x).all()` and boolean masks used in CUDA Graph verification (`m10_1x_suite.py`).

2. **Warp/Block Reduction Drop for `n >= 512` (`reduce_kernel`)**
   - **Symptom**: `torch.ones(n, device="cuda").sum().item()`:
     - `n in {32, 64, 128, 256}`: exact (`diff = 0`)
     - `n = 512`: `480.0` (drops `[481..512]`, `torch.arange(1, 513).sum()` diff = `15888.0`)
     - `n = 1000`: `960.0` (drops `40` elements, `torch.arange(1, 1001).sum()` diff = `23860.0`)
     - `n = 4096`: `4032.0` (diff = `64.0`)
     - `n = 65536`: `64512.0` (diff = `1024.0`, `torch.isfinite` of `256x256` fp16 = `65024 / 65536`)
   - **Isolation check**: Setting `AMDA_DISABLE_FAST_SHFL=1` gave the same `960.0` (`n=1000`) and `4032.0` (`n=4096`) results, suggesting the bug is in `reduce_kernel` wave32->wave64 emulation, shared-memory partial reduction / barrier / `shfl.sync.down.b32 %r2548|%p289, %r2547, %r528, 31, -1` predicated lane/mask handling, or ballot/warp-index calculation rather than fast DPP shuffle alone.

### 2. Resume Checklist
1. Diagnose & fix the `st.global.u8` / `FillFunctorIb` bug and the `n >= 512` `reduce_kernel` bug in `amda-compiler` with unit tests under `amda-compiler` / `amda-cuda`.
2. Re-run the full `1× MI300X` batch suite (`m10_1x_verify.sh` + `m10_1x_suite.py`: VMM, IPC, CUDA Graph, NVRTC, ATen FP32/FP16/BF16/FP64/`_scaled_mm` FP8/SDPA/SiLU/softmax/`curand`, Triton `3.9.0` `vector_add`/RMSNorm/FP8 GEMM/causal FA2, warm HSACO reload `< 25 µs`, `vLLM` V1 `TRITON_ATTN` single-GPU generation, post-workload `BAD_MAPS=0`, `DMESG_DELTA=0`), sync logs, and delete droplet immediately.
3. Run `8× MI300X` verification (`M10c` `torchrun --nproc_per_node=8` NCCL suite, `c_m9_nccl_bench` regression check, `vLLM` V1 `TRITON_ATTN` TP=8 head-to-head vs Stock ROCm 10.2 with default `CustomAllReduce` ON and `--disable-custom-all-reduce`, 25-round burn-in soak, `DMESG_DELTA=0`), sync logs, and delete droplet immediately.
4. Write `docs/hardware_reports/gfx942-20261217-m10.md`, update `docs/*` and `README.md`, run full CI/clippy/test checks, and confirm zero active cloud droplets (`do_gpu.py list == []`).
