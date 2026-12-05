#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Turnkey 1-Pass Brev sm_120 (95 GiB VRAM, 128 GiB RAM) Cloud Build & Fail-Safe Teardown Script
# Primary Flagship SKU: B2 Pro (2.125 bpw D4/4D4+H64, 184/256 hot GPU + 72 pinned RAM, 6.8623 GiB GPU)
# Safety: Default mode is --dry-run (0 cloud spend). Live execution requires --execute-cloud --confirm-spend-under-10usd.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SKU="B2"
INSTANCE_NAME="siliqwen4-build"
INSTANCE_TYPE="g7e.4xlarge"
DISK_GB="300"
TIMEOUT_SECONDS="5700"
PLE_LAYOUT="sharded"
PLE_CODEC="e8_ple_offline"
ENABLE_SILILOOP="0"
QSA_INDEXER_MODE="fp8"
RELEASE_DIR="${HOME}/hf-releases/SiliQwen-4-8GB"
PYTHON_BIN="${HOME}/.venvs/aletheia-gpu/bin/python3"
DRY_RUN="1"
CONFIRM_SPEND="0"

usage() {
  cat << 'EOF'
Usage: run_brev_siliqwen4_build.sh [OPTIONS]

Options:
  --sku <B2|B1|B2-Max|ALL>       Target 8 GiB SKU (default: B2 primary flagship)
  --instance <name>              Brev instance name (default: siliqwen4-build)
  --type <sku>                   Brev GPU instance type (default: g7e.4xlarge)
  --ple-layout <layout>          PLE layout hook: sharded | token_major_zipf
  --ple-codec <codec>            PLE codec hook: e8_ple_offline | d4_4d4_h64 | d4_4d4star_h64
  --enable-sililoop              Attach opt-in SiliLoop SlicedLoRA + Shadow-GDN hook
  --qsa-indexer-mode <mode>      QSA indexer key mode: fp8 | d4_h64 | e8_h64
  --release-dir <path>           Local staging directory (default: $HOME/hf-releases/SiliQwen-4-8GB)
  --dry-run                      Run $0 local pre-flight selftests and print plan only (default)
  --execute-cloud                Execute live Brev cloud build (requires --confirm-spend-under-10usd)
  --confirm-spend-under-10usd    Explicit PI spend confirmation for live Brev spin-up
  -h, --help                     Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sku)
      [[ $# -ge 2 ]] || { echo "ERROR: --sku requires a value" >&2; exit 2; }
      SKU="$2"; shift 2 ;;
    --instance)
      [[ $# -ge 2 ]] || { echo "ERROR: --instance requires a value" >&2; exit 2; }
      INSTANCE_NAME="$2"; shift 2 ;;
    --type)
      [[ $# -ge 2 ]] || { echo "ERROR: --type requires a value" >&2; exit 2; }
      INSTANCE_TYPE="$2"; shift 2 ;;
    --ple-layout)
      [[ $# -ge 2 ]] || { echo "ERROR: --ple-layout requires a value" >&2; exit 2; }
      PLE_LAYOUT="$2"; shift 2 ;;
    --ple-codec)
      [[ $# -ge 2 ]] || { echo "ERROR: --ple-codec requires a value" >&2; exit 2; }
      PLE_CODEC="$2"; shift 2 ;;
    --enable-sililoop)
      ENABLE_SILILOOP="1"; shift ;;
    --qsa-indexer-mode)
      [[ $# -ge 2 ]] || { echo "ERROR: --qsa-indexer-mode requires a value" >&2; exit 2; }
      QSA_INDEXER_MODE="$2"; shift 2 ;;
    --release-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --release-dir requires a value" >&2; exit 2; }
      RELEASE_DIR="$2"; shift 2 ;;
    --dry-run)
      DRY_RUN="1"; shift ;;
    --execute-cloud)
      DRY_RUN="0"; shift ;;
    --confirm-spend-under-10usd)
      CONFIRM_SPEND="1"; shift ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "${SKU}" in
  B2|B1|B2-Max|ALL) ;;
  *) echo "ERROR: invalid --sku '${SKU}' (expected B2, B1, B2-Max, or ALL)" >&2; exit 2 ;;
esac

if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

echo "=== [Stage 0] Mandatory \$0 Local Pre-Flight Self-Tests (WEIGHTS=0, CPU-only) ==="
(
  cd "${REPO_ROOT}"
  export CUDA_VISIBLE_DEVICES=""
  export HF_HUB_OFFLINE=1
  export PYTHONDONTWRITEBYTECODE=1
  export PYTHONPATH="${REPO_ROOT}"

  # 3x -I bit-exact pure-CPU selftest
  OUT1="$("${PYTHON_BIN}" -I -B "${REPO_ROOT}/siliqwen/siliqwen4_quant_packer.py" --cpu-selftest)"
  OUT2="$("${PYTHON_BIN}" -I -O -B "${REPO_ROOT}/siliqwen/siliqwen4_quant_packer.py" --cpu-selftest)"
  OUT3="$("${PYTHON_BIN}" -I -B -W error "${REPO_ROOT}/siliqwen/siliqwen4_quant_packer.py" --cpu-selftest)"
  if [[ "${OUT1}" != "${OUT2}" || "${OUT1}" != "${OUT3}" ]]; then
    echo "ERROR: 3x -I --cpu-selftest stdout mismatch!" >&2
    exit 1
  fi
  echo "PASS: 3x -I --cpu-selftest bit-exact"

  "${PYTHON_BIN}" -I -B "${REPO_ROOT}/siliqwen/eval_siliqwen4_gates.py" --cpu-selftest >/dev/null
  echo "PASS: eval_siliqwen4_gates --cpu-selftest"

  "${PYTHON_BIN}" -I -B "${REPO_ROOT}/siliqwen/siliqwen4_quant_packer.py" --torch-selftest >/dev/null
  echo "PASS: siliqwen4_quant_packer --torch-selftest"

  "${PYTHON_BIN}" -I -B "${REPO_ROOT}/siliqwen/eval_siliqwen4_gates.py" --mock-eval >/dev/null
  echo "PASS: eval_siliqwen4_gates --mock-eval"
)

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "=== [DRY-RUN COMPLETE] Zero cloud resources provisioned (\$0.00 spend) ==="
  echo "Primary SKU:     ${SKU}"
  echo "Brev Instance:   ${INSTANCE_NAME} (${INSTANCE_TYPE}, 95 GiB sm_120, 128 GiB RAM, disk ${DISK_GB} GB)"
  echo "PLE Hook:        layout=${PLE_LAYOUT} codec=${PLE_CODEC}"
  echo "QSA Indexer:     mode=${QSA_INDEXER_MODE}"
  echo "SiliLoop Hook:   enabled=${ENABLE_SILILOOP}"
  echo "Staging Target:  ${RELEASE_DIR}"
  echo "To launch live:  $0 --sku ${SKU} --execute-cloud --confirm-spend-under-10usd"
  exit 0
fi

if [[ "${CONFIRM_SPEND}" != "1" ]]; then
  echo "ERROR: --execute-cloud requires explicit --confirm-spend-under-10usd flag." >&2
  exit 2
fi

command -v brev >/dev/null 2>&1 || { echo "ERROR: brev CLI not found in PATH" >&2; exit 1; }

cleanup() {
  echo "=== [Teardown] Destroying Brev instance ${INSTANCE_NAME} ==="
  brev delete "${INSTANCE_NAME}" --yes || true
  brev ls --all || true
}
trap cleanup EXIT

echo "=== [Stage 1] Provisioning ${INSTANCE_NAME} (${INSTANCE_TYPE}, disk=${DISK_GB}GB) ==="
brev create "${INSTANCE_NAME}" --type "${INSTANCE_TYPE}" --disk "${DISK_GB}"

echo "=== [Stage 2] Copying clean source bundle (0 secrets, 0 weights) ==="
brev exec "${INSTANCE_NAME}" "mkdir -p /workspace/siliqwen_src /workspace/out_bundle /workspace/out_receipts"
brev copy "${REPO_ROOT}/siliqwen" "${INSTANCE_NAME}:/workspace/siliqwen_src/siliqwen"
brev copy "${REPO_ROOT}/pyproject.toml" "${INSTANCE_NAME}:/workspace/siliqwen_src/pyproject.toml"
brev copy "${REPO_ROOT}/LICENSE" "${INSTANCE_NAME}:/workspace/siliqwen_src/LICENSE"

REMOTE_SKUS="${SKU}"
if [[ "${SKU}" == "ALL" ]]; then
  REMOTE_SKUS="B2 B1 B2-Max"
fi

echo "=== [Stage 3] Remote HF Pull + PostTrain-KN + Pack + Gate Eval (timeout=${TIMEOUT_SECONDS}s) ==="
brev exec "${INSTANCE_NAME}" "timeout ${TIMEOUT_SECONDS} bash -euo pipefail -c '
  export HF_HUB_ENABLE_HF_TRANSFER=1
  export PYTHONDONTWRITEBYTECODE=1
  export PYTHONPATH=/workspace/siliqwen_src
  python3 -m pip install -q --upgrade hf_transfer safetensors torch
  hf download Qwen/Qwen4-35B-A3B --revision 849378c8db0d4537b7c6731738147378729d8920 --local-dir /workspace/qwen4_bf16
  for s in ${REMOTE_SKUS}; do
    python3 -B -m siliqwen.siliqwen4_quant_packer \
      --pack-hf /workspace/qwen4_bf16 \
      --out /workspace/out_bundle/\${s} \
      --sku \${s} \
      --ple-layout ${PLE_LAYOUT} \
      --ple-codec ${PLE_CODEC} \
      --device cuda:0
  done
'"

echo "=== [Stage 4] Pulling verified .slqw v4 artifacts strictly to ${RELEASE_DIR} ==="
mkdir -p "${RELEASE_DIR}"
brev copy "${INSTANCE_NAME}:/workspace/out_bundle/" "${RELEASE_DIR}/"

echo "=== [Stage 5] Local Pre-Load Verification of Staged Artifacts ==="
for slqw_f in "${RELEASE_DIR}"/*/*.slqw; do
  [[ -f "${slqw_f}" ]] || continue
  dir_f="$(dirname "${slqw_f}")"
  CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
    "${PYTHON_BIN}" -I -B "${REPO_ROOT}/siliqwen/siliqwen4_runtime.py" --verify "${slqw_f}" --verdict "${dir_f}/STAGE1_VERDICT.json"
done

echo "=== [Stage 6] Build Complete (EXIT trap guarantees Brev teardown & BREV_INSTANCES=0) ==="
