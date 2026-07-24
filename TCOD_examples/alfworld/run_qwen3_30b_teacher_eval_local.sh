#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT="${OUTPUT:-/home/nvidia/rewrite-opsd/experiments/tcod_teacher_eval/local_vllm/alfworld_valid_seen_qwen3_30b_a3b_2507.jsonl}"
LOCAL_VLLM_BASE_URL="${LOCAL_VLLM_BASE_URL:-http://127.0.0.1:8008/v1}"

: "${ALFWORLD_DATA_ROOT:?Set ALFWORLD_DATA_ROOT to json_2.1.1 or its parent}"
export LOCAL_VLLM_API_KEY="${LOCAL_VLLM_API_KEY:-EMPTY}"
mkdir -p "$(dirname "${OUTPUT}")"

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/evaluate_teacher_openai.py" \
  --data-path "${SCRIPT_DIR}/alfworld_data/test.jsonl" \
  --alfworld-root "${ALFWORLD_DATA_ROOT}" \
  --output "${OUTPUT}" \
  --model qwen/qwen3-30b-a3b-instruct-2507 \
  --base-url "${LOCAL_VLLM_BASE_URL}" \
  --api-key-env LOCAL_VLLM_API_KEY \
  --provider "" \
  --temperature 0.4 \
  --max-tokens 4096 \
  --top-p 1.0 \
  --top-k -1 \
  --min-p 0.0 \
  --send-neutral-sampling-parameters \
  --max-env-steps 30 \
  --concurrency "${CONCURRENCY:-8}" \
  --resume \
  "$@"
