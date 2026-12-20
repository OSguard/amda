#!/usr/bin/env bash
# 8x MI300X M10c + M10d sprint harness.
# Usage:
#   ./m10_8x_verify.sh [bootstrap|nccl|vllm|rocm|soak|all]
#
# Env overrides:
#   VLLM_MODEL=Qwen/Qwen2.5-7B-Instruct   (e.g. meta-llama/Llama-3.3-70B-Instruct)
#   VLLM_DTYPE=bfloat16
#   VLLM_TP=8
#   VLLM_MAX_MODEL_LEN=2048
#   VLLM_GPU_MEM_UTIL=0.80
set -euo pipefail

MODE="${1:-all}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-/root/amda}"
LOG_DIR="${LOG_DIR:-/root/m10_8x_logs}"
VENV_DIR="${VENV_DIR:-/root/venv-m10}"
OPT_AMDA="${OPT_AMDA:-/opt/amda}"
VLLM_MODEL="${VLLM_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
VLLM_DTYPE="${VLLM_DTYPE:-bfloat16}"
VLLM_TP="${VLLM_TP:-8}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-2048}"
VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.80}"

mkdir -p "${LOG_DIR}"
FAULT_REGEX='kfd|amdgpu.*fault|vm_fault|hang|gpu reset|MEMORY_FAULT'

record_dmesg() {
    dmesg 2>/dev/null | grep -iE "${FAULT_REGEX}" | wc -l || echo 0
}

run_bootstrap() {
    cd "${REPO_DIR}"
    export PATH="/root/.cargo/bin:/usr/local/cargo/bin:${PATH}"
    if ! command -v cargo >/dev/null 2>&1; then
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
        export PATH="/root/.cargo/bin:${PATH}"
    fi
    DEBIAN_FRONTEND=noninteractive apt-get update -qq >/dev/null
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
        build-essential pkg-config rsync curl python3-venv python3-pip llvm lld numactl >/dev/null

    echo "==> Building AMDA release workspace & packaging tarball..."
    cargo build --release --workspace 2>&1 | tee "${LOG_DIR}/build.log"
    ./scripts/package_release.sh --core-only --skip-build 2>&1 | tee "${LOG_DIR}/package_tar.log"

    rm -rf "${OPT_AMDA}" && mkdir -p "${OPT_AMDA}"
    tar -xzf dist/amda-core-linux-x86_64.tar.gz -C "${OPT_AMDA}" --strip-components=1

    echo "==> Auditing BAD_LDD=0 across libamda_*.so..."
    BAD_LDD=0
    : > "${LOG_DIR}/ldd.log"
    for so in "${OPT_AMDA}"/lib/libamda_*.so; do
        echo "--- ldd ${so} ---" >> "${LOG_DIR}/ldd.log"
        ldd "${so}" >> "${LOG_DIR}/ldd.log"
        if ldd "${so}" | grep -qiE '/opt/rocm|libamdhip|libhsa-runtime|librccl|libnvidia|libcuda|libcudart'; then
            BAD_LDD=$((BAD_LDD + 1))
        fi
    done
    echo "BAD_LDD=${BAD_LDD}" | tee -a "${LOG_DIR}/ldd.log"
    [[ "${BAD_LDD}" -eq 0 ]] || { echo "ERROR: BAD_LDD=${BAD_LDD}" >&2; exit 1; }

    echo "==> Creating venv with PyTorch nightly/cu130, Triton 3.9.0, torchvision, and vLLM..."
    rm -rf "${VENV_DIR}"
    python3 -m venv "${VENV_DIR}"
    # shellcheck disable=SC1091
    source "${VENV_DIR}/bin/activate"
    pip install -q --upgrade pip
    pip install --pre torch triton --index-url https://download.pytorch.org/whl/nightly/cu130 2>&1 | tee "${LOG_DIR}/pip_torch.log"
    pip install --pre --no-deps torchvision --index-url https://download.pytorch.org/whl/nightly/cu130 2>&1 | tee -a "${LOG_DIR}/pip_torch.log"
    pip install -q nvidia-ml-py 2>&1 | tee -a "${LOG_DIR}/pip_torch.log"
    pip install --no-deps vllm 2>&1 | tee "${LOG_DIR}/pip_vllm.log"

    # Install vLLM's pure-Python runtime deps from package metadata without replacing torch/triton or pulling GPU wheels.
    python3 - <<'EOF' > /tmp/vllm_pure_reqs.txt
from importlib.metadata import requires
import re
skip = re.compile(
    r'^(torch|torchaudio|torchvision|triton|nvidia|xformers|flashinfer|cupy|ray|vllm|'
    r'deep[-_]gemm|quack|cuda|tilelang|apache-tvm|nixl|flash[-_]attn)',
    re.I,
)
for r in requires('vllm') or []:
    if 'extra ==' in r:
        continue
    name = re.split(r'[\s;<>=!~\[]', r, 1)[0]
    if skip.match(name):
        continue
    print(r.split(';')[0].strip())
EOF
    pip freeze | grep -iE '^(torch|torchvision|triton)==' > /tmp/m10_pins.txt
    echo "Installing $(wc -l < /tmp/vllm_pure_reqs.txt) pure-Python vLLM deps (constraints: $(tr '\n' ' ' < /tmp/m10_pins.txt))..."
    pip install -r /tmp/vllm_pure_reqs.txt -c /tmp/m10_pins.txt 2>&1 | tee -a "${LOG_DIR}/pip_vllm.log" || true

    echo "==> Verifying torch/torchvision/triton/vllm versions and vLLM import..."
    pip list | grep -iE '^(torch|torchvision|triton|vllm|nvidia-ml-py) ' | tee "${LOG_DIR}/pip_versions.txt"
    python3 -c "from vllm import LLM, SamplingParams; print('VLLM_IMPORT_OK')" 2>&1 | tee -a "${LOG_DIR}/pip_vllm.log"

    echo "==> Running amda python-setup + info + doctor..."
    "${OPT_AMDA}/bin/amda" python-setup --venv "${VENV_DIR}" --lib-dir "${OPT_AMDA}/lib" 2>&1 | tee "${LOG_DIR}/python_setup.log"
    LD_LIBRARY_PATH="${OPT_AMDA}/lib" "${OPT_AMDA}/bin/amda" info 2>&1 | tee "${LOG_DIR}/amda_info.log"
    AMDA_DISABLE_EXTERNAL_LLVM=1 LD_LIBRARY_PATH="${OPT_AMDA}/lib" "${OPT_AMDA}/bin/amda" doctor 2>&1 | tee "${LOG_DIR}/amda_doctor.log"
    deactivate
}

activate_amda() {
    # shellcheck disable=SC1091
    source "${VENV_DIR}/bin/activate"
    export LD_LIBRARY_PATH="${OPT_AMDA}/lib"
    export PATH="${OPT_AMDA}/bin:${PATH}"
    export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-TRITON_ATTN}"
    export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
}

run_nccl() {
    activate_amda
    echo "==> [M10c] torchrun --nproc_per_node=8 NCCL functional + eager/graph latency + 128/256 MiB busbw..."
    torchrun --nproc_per_node=8 "${SCRIPT_DIR}/m10_8x_suite.py" 2>&1 | tee "${LOG_DIR}/torchrun_8x.log"
    echo "==> [M10c] amda-nccl KFD tests..."
    AMDA_BACKEND=kfd cargo test --release -p amda-nccl --manifest-path "${REPO_DIR}/Cargo.toml" 2>&1 | tee "${LOG_DIR}/cargo_nccl_kfd.log"
    deactivate || true
}

run_vllm() {
    activate_amda
    echo "==> [M10c/d] AMDA vLLM V1 TP=${VLLM_TP} (${VLLM_MODEL}, ${VLLM_DTYPE})..."
    python3 "${SCRIPT_DIR}/m10_8x_vllm_bench.py" \
        --backend amda \
        --model "${VLLM_MODEL}" \
        --dtype "${VLLM_DTYPE}" \
        --tp "${VLLM_TP}" \
        --max-model-len "${VLLM_MAX_MODEL_LEN}" \
        --gpu-memory-utilization "${VLLM_GPU_MEM_UTIL}" \
        --out "${LOG_DIR}/vllm_amda_custom_ar.json" \
        2>&1 | tee "${LOG_DIR}/vllm_amda_custom_ar.log"

    echo "==> [M10d] AMDA vLLM V1 TP=${VLLM_TP} (--disable-custom-all-reduce)..."
    python3 "${SCRIPT_DIR}/m10_8x_vllm_bench.py" \
        --backend amda \
        --model "${VLLM_MODEL}" \
        --dtype "${VLLM_DTYPE}" \
        --tp "${VLLM_TP}" \
        --max-model-len "${VLLM_MAX_MODEL_LEN}" \
        --gpu-memory-utilization "${VLLM_GPU_MEM_UTIL}" \
        --disable-custom-all-reduce \
        --out "${LOG_DIR}/vllm_amda_nccl_only.json" \
        2>&1 | tee "${LOG_DIR}/vllm_amda_nccl_only.log"
    deactivate || true
}

run_rocm() {
    # Expects a ROCm Python venv at ROCM_VENV_DIR if installed; skips cleanly otherwise.
    ROCM_VENV_DIR="${ROCM_VENV_DIR:-/root/venv-rocm}"
    if [[ ! -d "${ROCM_VENV_DIR}" ]]; then
        echo "ROCM_VENV_DIR=${ROCM_VENV_DIR} not found; skipping ROCm baseline."
        return 0
    fi
    # shellcheck disable=SC1091
    source "${ROCM_VENV_DIR}/bin/activate"
    unset AMDA_BACKEND AMDA_CUDA_ARCH VLLM_ATTENTION_BACKEND VLLM_USE_FLASHINFER_SAMPLER
    echo "==> [M10d] Stock ROCm 10.2 vLLM V1 TP=${VLLM_TP} (${VLLM_MODEL}, ${VLLM_DTYPE})..."
    python3 "${SCRIPT_DIR}/m10_8x_vllm_bench.py" \
        --backend rocm \
        --model "${VLLM_MODEL}" \
        --dtype "${VLLM_DTYPE}" \
        --tp "${VLLM_TP}" \
        --max-model-len "${VLLM_MAX_MODEL_LEN}" \
        --gpu-memory-utilization "${VLLM_GPU_MEM_UTIL}" \
        --out "${LOG_DIR}/vllm_rocm_default.json" \
        2>&1 | tee "${LOG_DIR}/vllm_rocm_default.log"

    python3 "${SCRIPT_DIR}/m10_8x_vllm_bench.py" \
        --backend rocm \
        --model "${VLLM_MODEL}" \
        --dtype "${VLLM_DTYPE}" \
        --tp "${VLLM_TP}" \
        --max-model-len "${VLLM_MAX_MODEL_LEN}" \
        --gpu-memory-utilization "${VLLM_GPU_MEM_UTIL}" \
        --disable-custom-all-reduce \
        --out "${LOG_DIR}/vllm_rocm_rccl_only.json" \
        2>&1 | tee "${LOG_DIR}/vllm_rocm_rccl_only.log"
    deactivate || true
}

run_soak() {
    activate_amda
    echo "==> [M10d] 25-round multi-process burn-in soak..."
    AMDA_SOAK_ROUNDS=25 torchrun --nproc_per_node=8 "${SCRIPT_DIR}/m10_8x_suite.py" --soak-only 2>&1 | tee "${LOG_DIR}/soak_8x.log"
    deactivate || true
}

DMESG_BEFORE=$(record_dmesg)
echo "DMESG_BEFORE=${DMESG_BEFORE} MODE=${MODE}" | tee -a "${LOG_DIR}/dmesg.txt"

case "${MODE}" in
    bootstrap) run_bootstrap ;;
    nccl) run_nccl ;;
    vllm) run_vllm ;;
    rocm) run_rocm ;;
    soak) run_soak ;;
    all)
        run_bootstrap
        run_nccl
        run_vllm
        run_rocm
        run_soak
        ;;
    *)
        echo "Usage: $0 [bootstrap|nccl|vllm|rocm|soak|all]" >&2
        exit 2
        ;;
esac

DMESG_AFTER=$(record_dmesg)
DMESG_DELTA=$((DMESG_AFTER - DMESG_BEFORE))
echo "DMESG_AFTER=${DMESG_AFTER} DMESG_DELTA=${DMESG_DELTA} MODE=${MODE}" | tee -a "${LOG_DIR}/dmesg.txt"
if [[ "${DMESG_DELTA}" -ne 0 ]]; then
    echo "ERROR: dmesg GPU/KFD faults increased by ${DMESG_DELTA}" >&2
    exit 1
fi
echo "M10_8X_DONE MODE=${MODE}"
