#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${ENV_FILE:-/home/nvidia/rewrite-opsd/.env}"
PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT="${OUTPUT:-/home/nvidia/rewrite-opsd/experiments/tcod_teacher_eval/alfworld_valid_seen_qwen3_30b_a3b_2507.jsonl}"

if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

: "${OPENROUTER_API_KEY:?Set OPENROUTER_API_KEY or point ENV_FILE to a file containing it}"
: "${ALFWORLD_DATA_ROOT:?Set ALFWORLD_DATA_ROOT to json_2.1.1 or its parent}"

mkdir -p "$(dirname "${OUTPUT}")"

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/evaluate_teacher_openai.py" \
  --data-path "${SCRIPT_DIR}/alfworld_data/test.jsonl" \
  --alfworld-root "${ALFWORLD_DATA_ROOT}" \
  --output "${OUTPUT}" \
  --model qwen/qwen3-30b-a3b-instruct-2507 \
  --provider WandB \
  --temperature 0.4 \
  --max-tokens 4096 \
  --top-p 1.0 \
  --top-k -1 \
  --min-p 0.0 \
  --seed 42 \
  --max-env-steps 30 \
  --concurrency "${CONCURRENCY:-8}" \
  --resume \
  "$@"
