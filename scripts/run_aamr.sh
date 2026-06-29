#!/usr/bin/env bash
set -euo pipefail

INPUT_FILE=${INPUT_FILE:-data/MMLongBench/samples.json}
DOCUMENTS_DIR=${DOCUMENTS_DIR:-data/MMLongBench/documents}
SUMMARIES_DIR=${SUMMARIES_DIR:-data/MMLongBench/summary/qwen25_32b/summaries}
PAGE_INDEX_FILE=${PAGE_INDEX_FILE:-outputs/aamr/indexes/page_visual_index.json}
BLOCK_INDEX_FILE=${BLOCK_INDEX_FILE:-outputs/aamr/indexes/block_region_index.json}
VERIFIER_DIR=${VERIFIER_DIR:-outputs/aamr/verifier}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs/aamr}

QA_MODEL=${QA_MODEL:-Qwen/Qwen3-VL-8B-Instruct}
QA_BASE_URL=${QA_BASE_URL:-http://127.0.0.1:8000/v1}
QA_API_KEY_FILE=${QA_API_KEY_FILE:-./local_vllm_api_key}
QA_MAX_TOKENS=${QA_MAX_TOKENS:-512}
QA_TIMEOUT=${QA_TIMEOUT:-120}

RETRIEVAL_MODEL=${RETRIEVAL_MODEL:-zcjgpt3}
RETRIEVAL_BASE_URL=${RETRIEVAL_BASE_URL:-http://61.172.169.173:10883/v1}
RETRIEVAL_API_KEY_FILE=${RETRIEVAL_API_KEY_FILE:-./zcjgpt_api_key}
RETRIEVAL_MAX_TOKENS=${RETRIEVAL_MAX_TOKENS:-1024}
RETRIEVAL_TIMEOUT=${RETRIEVAL_TIMEOUT:-60}
DEVICE=${DEVICE:-cpu}
TOPK_PAGES=${TOPK_PAGES:-8}
TOPK_BLOCKS=${TOPK_BLOCKS:-15}

SUBSAMPLE=${SUBSAMPLE:-}

mkdir -p "$OUTPUT_ROOT" "$OUTPUT_ROOT/cache"

MODES=(
  baseline_aamr_no_verifier
  aamr_with_verifier_no_calibration
  aamr_full
)

for MODE in "${MODES[@]}"; do
  OUT_FILE="$OUTPUT_ROOT/results_${MODE}.json"
  EVAL_FILE="$OUTPUT_ROOT/eval_${MODE}.jsonl"

  CMD=(
    python aamr/pipeline/run_aamr_chat.py
    --mode "$MODE"
    --input_file "$INPUT_FILE"
    --documents_dir "$DOCUMENTS_DIR"
    --summaries_dir "$SUMMARIES_DIR"
    --page_index_file "$PAGE_INDEX_FILE"
    --block_index_file "$BLOCK_INDEX_FILE"
    --verifier_dir "$VERIFIER_DIR"
    --output_file "$OUT_FILE"
    --qa_model "$QA_MODEL"
    --qa_base_url "$QA_BASE_URL"
    --qa_api_key_file "$QA_API_KEY_FILE"
    --qa_max_tokens "$QA_MAX_TOKENS"
    --qa_timeout "$QA_TIMEOUT"
    --retrieval_model "$RETRIEVAL_MODEL"
    --retrieval_base_url "$RETRIEVAL_BASE_URL"
    --retrieval_api_key_file "$RETRIEVAL_API_KEY_FILE"
    --max_tokens_retrieval "$RETRIEVAL_MAX_TOKENS"
    --retrieval_timeout "$RETRIEVAL_TIMEOUT"
    --topk_pages "$TOPK_PAGES"
    --topk_blocks "$TOPK_BLOCKS"
    --retrieval_cache_file "$OUTPUT_ROOT/cache/retrieval_cache.json"
    --qa_cache_file "$OUTPUT_ROOT/cache/qa_cache.json"
    --device "$DEVICE"
  )

  if [[ -n "$SUBSAMPLE" ]]; then
    CMD+=(--subsample "$SUBSAMPLE")
  fi

  "${CMD[@]}"

  set -a
  source .env.evaluate_simpledoc
  set +a
  printf "%s\n" "$EVAL_LLM_API_KEY" > "$OUTPUT_ROOT/eval_api_key"

  env -u ALL_PROXY -u all_proxy -u HTTP_PROXY -u http_proxy -u HTTPS_PROXY -u https_proxy \
  python evaluation/evaluate_responses.py \
    --results_file "$OUT_FILE" \
    --ground_truth_file "$INPUT_FILE" \
    --output_file "$EVAL_FILE" \
    --model "$EVAL_LLM_MODEL" \
    --base_url "$EVAL_LLM_SERVER" \
    --api_key_file "$OUTPUT_ROOT/eval_api_key" \
    --add_notanswerable \
    --n_jobs 1

  python evaluation/calc_sin_mul_una.py --eval_results_file "$EVAL_FILE" > "$OUTPUT_ROOT/sinmuluna_${MODE}.txt"

  python - <<'PY' "$MODE" "$OUT_FILE" "$EVAL_FILE" "$OUTPUT_ROOT/ablation_results.csv"
import sys
from aamr.utils.metrics_utils import compute_split_metrics, append_ablation_row
mode, qa_file, eval_file, csv_file = sys.argv[1:]
metrics = compute_split_metrics(eval_file)
append_ablation_row(csv_file, {
    "experiment_id": mode,
    "mode": mode,
    "qa_results_file": qa_file,
    "eval_results_file": eval_file,
    "overall_acc_pct": metrics.overall_acc_pct,
    "sin_acc_pct": metrics.sin_acc_pct,
    "mul_acc_pct": metrics.mul_acc_pct,
    "una_acc_pct": metrics.una_acc_pct,
    "other_acc_pct": metrics.other_acc_pct,
    "denominator_n": metrics.denominator_n,
    "correct_n": metrics.correct_n,
    "notes": "AAMR ablation",
})
print(f"[aamr] {mode}: overall={metrics.overall_acc_pct}% sin={metrics.sin_acc_pct}% mul={metrics.mul_acc_pct}% una={metrics.una_acc_pct}%")
PY

done

cp "$OUTPUT_ROOT/results_aamr_full.json" "$OUTPUT_ROOT/results.json"
cp "$OUTPUT_ROOT/eval_aamr_full.jsonl" "$OUTPUT_ROOT/eval_results.jsonl"

echo "[aamr] finished all ablations"
