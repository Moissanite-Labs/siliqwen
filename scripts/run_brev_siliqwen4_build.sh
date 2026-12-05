#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Turnkey 1-Pass Brev sm_120 (95 GiB VRAM, 128 GiB RAM) Cloud Build & Fail-Safe Teardown Script
# Primary Flagship SKU: B2 Pro (2.125 bpw D4/4D4+H64, 184/256 hot GPU + 72 pinned RAM, K=1 LoRA default,
# SLQW4PLE MXFP8 proj + 29.00 MiB GPU cache [39.31 MiB total], Q5 Block-4 D4+H64 85 B/tok QSA indexer -> combined 128K in 8 GiB VRAM)
# Step 1 on Brev runs diagnose_real_qwen4_ple.py (~60s) on real layers.1.ple & embed_tokens before packing.
# Safety: Default mode is --dry-run (0 cloud spend). Live execution requires --execute-cloud --confirm-spend-under-10usd.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SKU="B2"
INSTANCE_NAME="siliqwen4-b2pro"
INSTANCE_TYPE="massedcompute_RTXPro6000"
DISK_GB="300"
TIMEOUT_SECONDS="5700"
PLE_LAYOUT="centroid_tokenpage"
PLE_CODEC="d4_shift256_h64"
PLE_MODE="2"
PLE_MXFP8_PROJ="1"
RUN_PLE_DIAGNOSTIC="1"
ENABLE_SILILOOP="0"
QSA_INDEXER_MODE="q5_d4_h64"
RELEASE_DIR="${HOME}/hf-releases/SiliQwen-4-35B-A3B-8GB-B2-Pro"
PYTHON_BIN="${HOME}/.venvs/aletheia-gpu/bin/python3"
DRY_RUN="1"
CONFIRM_SPEND="0"

usage() {
  cat << 'EOF'
Usage: run_brev_siliqwen4_build.sh [OPTIONS]

Options:
  --sku <B2|B1|B2-Max|ALL>       Target 8 GiB SKU (default: B2 primary flagship, K=1 LoRA)
  --instance <name>              Brev instance name (default: siliqwen4-b2pro)
  --type <sku>                   Brev GPU instance type (default: massedcompute_RTXPro6000)
  --ple-layout <layout>          PLE layout: centroid_tokenpage | token_major_zipf | sharded
  --ple-codec <codec>            PLE codec: d4_shift256_h64 | d4_4d4_h64 | d4_4d4star_h64 | e8_ple_offline
  --ple-mode <0|1|2>             SLQW4PLE default mode before Step-1 auto-gate override (default: 2)
  --no-ple-mxfp8-proj            Disable MXFP8 8.25 bpw protection on ple.key_proj/value_proj
  --skip-ple-diagnostic          Skip Step-1 real layers.1.ple diagnostic (not recommended)
  --enable-sililoop              Opt-in SiliLoop hook (reserved for future BF16/4.125 bpw only; off for 2.0 bpw B2 Pro)
  --qsa-indexer-mode <mode>      QSA indexer mode: q5_d4_h64 (default, 128K in 8 GiB) | q5_e8_h64 | d4_h64 | e8_h64 | fp8
  --release-dir <path>           Local staging directory (default: $HOME/hf-releases/SiliQwen-4-35B-A3B-8GB-B2-Pro)
  --dry-run                      Run $0 local pre-flight selftests and print plan only (default)
  --execute-cloud                Execute live Brev cloud build (requires --confirm-spend-under-10usd)
  --confirm-spend-under-10usd    Explicit spend confirmation for live Brev spin-up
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
    --ple-mode)
      [[ $# -ge 2 ]] || { echo "ERROR: --ple-mode requires a value" >&2; exit 2; }
      PLE_MODE="$2"; shift 2 ;;
    --no-ple-mxfp8-proj)
      PLE_MXFP8_PROJ="0"; shift ;;
    --skip-ple-diagnostic)
      RUN_PLE_DIAGNOSTIC="0"; shift ;;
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

  # 3x -I bit-exact pure-CPU selftest (SLQW4PLE + Q5 + BANKAI budgets)
  OUT1="$("${PYTHON_BIN}" -I -B "${REPO_ROOT}/siliqwen/siliqwen4_quant_packer.py" --cpu-selftest)"
  OUT2="$("${PYTHON_BIN}" -I -O -B "${REPO_ROOT}/siliqwen/siliqwen4_quant_packer.py" --cpu-selftest)"
  OUT3="$("${PYTHON_BIN}" -I -B -W error "${REPO_ROOT}/siliqwen/siliqwen4_quant_packer.py" --cpu-selftest)"
  if [[ "${OUT1}" != "${OUT2}" || "${OUT1}" != "${OUT3}" ]]; then
    echo "ERROR: 3x -I --cpu-selftest stdout mismatch!" >&2
    exit 1
  fi
  echo "PASS: 3x -I --cpu-selftest bit-exact"

  # 3x -I Step-1 PLE diagnostic mock-selftest (Regime A + Regime B auto-gate)
  D1="$("${PYTHON_BIN}" -I -B "${REPO_ROOT}/scripts/diagnose_real_qwen4_ple.py" --mock-selftest)"
  D2="$("${PYTHON_BIN}" -I -O -B "${REPO_ROOT}/scripts/diagnose_real_qwen4_ple.py" --mock-selftest)"
  D3="$("${PYTHON_BIN}" -I -B -W error "${REPO_ROOT}/scripts/diagnose_real_qwen4_ple.py" --mock-selftest)"
  if [[ "${D1}" != "${D2}" || "${D1}" != "${D3}" ]]; then
    echo "ERROR: 3x -I diagnose_real_qwen4_ple --mock-selftest mismatch!" >&2
    exit 1
  fi
  echo "PASS: 3x -I diagnose_real_qwen4_ple --mock-selftest bit-exact"

  "${PYTHON_BIN}" -I -B "${REPO_ROOT}/scripts/build_qwen4_clusters.py" --self-test >/dev/null
  echo "PASS: build_qwen4_clusters --self-test"

  "${PYTHON_BIN}" -I -B "${REPO_ROOT}/siliqwen/eval_siliqwen4_gates.py" --cpu-selftest >/dev/null
  echo "PASS: eval_siliqwen4_gates --cpu-selftest"

  "${PYTHON_BIN}" -I -B "${REPO_ROOT}/siliqwen/siliqwen4_quant_packer.py" --torch-selftest >/dev/null
  echo "PASS: siliqwen4_quant_packer --torch-selftest"

  "${PYTHON_BIN}" -I -B "${REPO_ROOT}/siliqwen/eval_siliqwen4_gates.py" --mock-eval >/dev/null
  echo "PASS: eval_siliqwen4_gates --mock-eval"

  "${PYTHON_BIN}" -I -B "${REPO_ROOT}/siliqwen/siliqwen4_packed_engine.py" --kv-selftest >/dev/null
  echo "PASS: siliqwen4_packed_engine --kv-selftest"
)

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "=== [DRY-RUN COMPLETE] Zero cloud resources provisioned (\$0.00 spend) ==="
  echo "Primary SKU:     ${SKU} (default K=1 LoRA; SiliLoop opt-in=${ENABLE_SILILOOP})"
  echo "Brev Instance:   ${INSTANCE_NAME} (${INSTANCE_TYPE}, 95 GiB sm_120, 128 GiB RAM, disk ${DISK_GB} GB)"
  echo "Live Build Entry: scripts/brev_build_and_eval_b2pro.py (or siliqwen.siliqwen4_quant_packer)"
  echo "Step-1 Diag:     enabled=${RUN_PLE_DIAGNOSTIC} (scripts/diagnose_real_qwen4_ple.py ~60s on real layers.1.ple)"
  echo "SLQW4PLE Hook:   layout=${PLE_LAYOUT} codec=${PLE_CODEC} mode=${PLE_MODE} mxfp8_proj=${PLE_MXFP8_PROJ}"
  echo "Q5 QSA Indexer:  mode=${QSA_INDEXER_MODE}"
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
  brev delete "${INSTANCE_NAME}" || true
  brev ls || true
}
trap cleanup EXIT

echo "=== [Stage 1] Provisioning ${INSTANCE_NAME} (${INSTANCE_TYPE}) ==="
brev create "${INSTANCE_NAME}" --type "${INSTANCE_TYPE}" --timeout 600

echo "=== [Stage 2] Copying clean source bundle (0 secrets, 0 weights) ==="
brev exec "${INSTANCE_NAME}" "mkdir -p /workspace/siliqwen_src/scripts /workspace/out_bundle /workspace/out_receipts"
brev copy "${REPO_ROOT}/siliqwen" "${INSTANCE_NAME}:/workspace/siliqwen_src/siliqwen"
brev copy "${REPO_ROOT}/scripts/diagnose_real_qwen4_ple.py" "${INSTANCE_NAME}:/workspace/siliqwen_src/scripts/diagnose_real_qwen4_ple.py"
brev copy "${REPO_ROOT}/scripts/build_qwen4_clusters.py" "${INSTANCE_NAME}:/workspace/siliqwen_src/scripts/build_qwen4_clusters.py"
brev copy "${REPO_ROOT}/pyproject.toml" "${INSTANCE_NAME}:/workspace/siliqwen_src/pyproject.toml"
brev copy "${REPO_ROOT}/LICENSE" "${INSTANCE_NAME}:/workspace/siliqwen_src/LICENSE"

REMOTE_SKUS="${SKU}"
if [[ "${SKU}" == "ALL" ]]; then
  REMOTE_SKUS="B2 B1 B2-Max"
fi

MXFP8_FLAG=""
if [[ "${PLE_MXFP8_PROJ}" == "1" ]]; then
  MXFP8_FLAG="--ple-mxfp8-proj"
fi

echo "=== [Stage 3] Remote HF Pull + Step-1 Real PLE Diagnostic (~60s) + Pack + Gate Eval (timeout=${TIMEOUT_SECONDS}s) ==="
brev exec "${INSTANCE_NAME}" "timeout ${TIMEOUT_SECONDS} bash -euo pipefail -c '
  export HF_HUB_ENABLE_HF_TRANSFER=1
  export PYTHONDONTWRITEBYTECODE=1
  export PYTHONPATH=/workspace/siliqwen_src
  python3 -m pip install -q --upgrade hf_transfer safetensors torch pyarrow numpy
  hf download Qwen/Qwen4-35B-A3B --revision 849378c8db0d4537b7c6731738147378729d8920 --local-dir /workspace/qwen4_bf16

  DIAG_ARG=\"\"
  if [[ \"${RUN_PLE_DIAGNOSTIC}\" == \"1\" ]]; then
    TOK_JSON=\"/workspace/qwen4_bf16/tokenizer.json\"
    if [[ ! -f \"\${TOK_JSON}\" && -f \"/workspace/qwen4_bf16/tokenizer-compat/tokenizer.json\" ]]; then
      TOK_JSON=\"/workspace/qwen4_bf16/tokenizer-compat/tokenizer.json\"
    fi
    CLUST_ARG=\"\"
    if [[ -f \"\${TOK_JSON}\" ]]; then
      python3 -B /workspace/siliqwen_src/scripts/build_qwen4_clusters.py \
        --tokenizer \"\${TOK_JSON}\" \
        --out-dir /workspace/out_receipts/clusters
      CLUST_ARG=\"--clusters /workspace/out_receipts/clusters/qwen4_linguistic_clusters.parquet\"
    fi
    python3 -B /workspace/siliqwen_src/scripts/diagnose_real_qwen4_ple.py \
      --model-dir /workspace/qwen4_bf16 \
      \${CLUST_ARG} \
      --out-json /workspace/out_receipts/real_qwen4_ple_diagnostic.json
    DIAG_ARG=\"--ple-diagnostic-json /workspace/out_receipts/real_qwen4_ple_diagnostic.json\"
  fi

  for s in ${REMOTE_SKUS}; do
    python3 -B -m siliqwen.siliqwen4_quant_packer \
      --pack-hf /workspace/qwen4_bf16 \
      --out /workspace/out_bundle/\${s} \
      --sku \${s} \
      --ple-layout ${PLE_LAYOUT} \
      --ple-codec ${PLE_CODEC} \
      --ple-mode ${PLE_MODE} \
      ${MXFP8_FLAG} \
      \${DIAG_ARG} \
      --qsa-indexer-mode ${QSA_INDEXER_MODE} \
      --device cuda:0
  done
'"

echo "=== [Stage 4] Pulling verified .slqw v4 artifacts & real-PLE diagnostic receipts to ${RELEASE_DIR} ==="
mkdir -p "${RELEASE_DIR}/receipts"
brev copy "${INSTANCE_NAME}:/workspace/out_bundle/" "${RELEASE_DIR}/"
brev copy "${INSTANCE_NAME}:/workspace/out_receipts/" "${RELEASE_DIR}/receipts/"

echo "=== [Stage 5] Local Pre-Load Verification of Staged Artifacts ==="
for slqw_f in "${RELEASE_DIR}"/*/*.slqw; do
  [[ -f "${slqw_f}" ]] || continue
  dir_f="$(dirname "${slqw_f}")"
  CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
    "${PYTHON_BIN}" -I -B "${REPO_ROOT}/siliqwen/siliqwen4_runtime.py" --verify "${slqw_f}" --verdict "${dir_f}/STAGE1_VERDICT.json"
done

echo "=== [Stage 6] Build Complete (EXIT trap guarantees Brev teardown & BREV_INSTANCES=0) ==="
