#!/usr/bin/env bash
set -euo pipefail

INPUT_FILE=${INPUT_FILE:-data/MMLongBench/samples.json}
DOCUMENTS_DIR=${DOCUMENTS_DIR:-data/MMLongBench/documents}
SUMMARIES_DIR=${SUMMARIES_DIR:-data/MMLongBench/summary/qwen25_32b/summaries}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs/simpledoc_plus}
QUERY_TOP_PAGES_FILE=${QUERY_TOP_PAGES_FILE:-data/MMLongBench/query_top_pages/top_pages_k30_full.json}

QA_MODEL=${QA_MODEL:-Qwen/Qwen3-VL-8B-Instruct}
QA_BASE_URL=${QA_BASE_URL:-http://127.0.0.1:8000/v1}
RETRIEVAL_MODEL=${RETRIEVAL_MODEL:-zcjgpt3}
RETRIEVAL_BASE_URL=${RETRIEVAL_BASE_URL:-http://61.172.169.173:10883/v1}
API_KEY_FILE=${API_KEY_FILE:-./zcjgpt_api_key}

MAX_ITER=${MAX_ITER:-4}
MAX_PAGES=${MAX_PAGES:-25}
MAX_PAGE_RETRIEVAL=${MAX_PAGE_RETRIEVAL:-30}
QA_PAGE_BUDGET=${QA_PAGE_BUDGET:-10}
MAX_TOKENS_RETRIEVAL=${MAX_TOKENS_RETRIEVAL:-32768}
MAX_TOKENS_QA=${MAX_TOKENS_QA:-2048}
RETRIEVAL_TIMEOUT=${RETRIEVAL_TIMEOUT:-120}
QA_TIMEOUT=${QA_TIMEOUT:-240}
SUBSAMPLE=${SUBSAMPLE:-}

VERIFIER_MODE=${VERIFIER_MODE:-score_based}
VERIFIER_ANSWERABLE_THRESHOLD=${VERIFIER_ANSWERABLE_THRESHOLD:-0.45}
VERIFIER_INSUFFICIENT_THRESHOLD=${VERIFIER_INSUFFICIENT_THRESHOLD:-0.80}
VERIFIER_CONFLICT_THRESHOLD=${VERIFIER_CONFLICT_THRESHOLD:-0.85}

RERANK_TOPK=${RERANK_TOPK:-8}
RERANK_FEATURE_WEIGHTS=${RERANK_FEATURE_WEIGHTS:-'{"retrieval_rank":0.70,"token_overlap":0.15,"entity_match":0.08,"numeric_match":0.05,"title_caption_match":0.02}'}

LOCAL_EXPANSION_MAX_EXTRA_PAGES=${LOCAL_EXPANSION_MAX_EXTRA_PAGES:-1}
LOCAL_EXPANSION_MIN_SEED_CONFIDENCE=${LOCAL_EXPANSION_MIN_SEED_CONFIDENCE:-0.65}

if [[ ! -d "$SUMMARIES_DIR" ]]; then
  SUMMARIES_DIR="outputs/qwen25_32b/summaries"
fi

mkdir -p "$OUTPUT_ROOT"
ABLATION_CSV="$OUTPUT_ROOT/ablation_results.csv"
rm -f "$ABLATION_CSV"

set -a
source .env.evaluate_simpledoc
set +a
EVAL_KEY_FILE="$OUTPUT_ROOT/eval_api_key"
printf "%s\n" "$EVAL_LLM_API_KEY" > "$EVAL_KEY_FILE"

run_simpledoc_experiment() {
  local EXP_ID="$1"
  shift
  local OUT_DIR="$OUTPUT_ROOT/$EXP_ID"
  local OUT_FILE="$OUT_DIR/results.json"

  mkdir -p "$OUT_DIR"
  CMD=(
    python pipeline/run_simpledoc_plus_chat.py
    --experiment_id "$EXP_ID"
    --input_file "$INPUT_FILE"
    --output_file "$OUT_FILE"
    --summaries_dir "$SUMMARIES_DIR"
    --data_base_path "$DOCUMENTS_DIR"
    --retrieval_model "$RETRIEVAL_MODEL"
    --qa_model "$QA_MODEL"
    --api_key_file "$API_KEY_FILE"
    --base_url_retrieval "$RETRIEVAL_BASE_URL"
    --base_url_qa "$QA_BASE_URL"
    --retrieval_prompt_file prompts/page_retrieval_prompt.txt
    --qa_prompt_file prompts/doc_qa_prompt.txt
    --max_tokens_retrieval "$MAX_TOKENS_RETRIEVAL"
    --max_tokens_qa "$MAX_TOKENS_QA"
    --max_iter "$MAX_ITER"
    --max_pages "$MAX_PAGES"
    --max_page_retrieval "$MAX_PAGE_RETRIEVAL"
    --qa_page_budget "$QA_PAGE_BUDGET"
    --retrieval_timeout "$RETRIEVAL_TIMEOUT"
    --qa_timeout "$QA_TIMEOUT"
    --query_top_pages_file "$QUERY_TOP_PAGES_FILE"
    --use_embedding_based_retrieval
    --verifier_mode "$VERIFIER_MODE"
    --verifier_answerable_threshold "$VERIFIER_ANSWERABLE_THRESHOLD"
    --verifier_insufficient_threshold "$VERIFIER_INSUFFICIENT_THRESHOLD"
    --verifier_conflict_threshold "$VERIFIER_CONFLICT_THRESHOLD"
    --rerank_topk "$RERANK_TOPK"
    --rerank_feature_weights "$RERANK_FEATURE_WEIGHTS"
    --local_expansion_max_extra_pages "$LOCAL_EXPANSION_MAX_EXTRA_PAGES"
    --local_expansion_for_multihop_only
    --local_expansion_min_seed_confidence "$LOCAL_EXPANSION_MIN_SEED_CONFIDENCE"
  )
  if [[ -n "$SUBSAMPLE" ]]; then
    CMD+=(--subsample "$SUBSAMPLE")
  fi
  CMD+=("$@")
  env -u ALL_PROXY -u all_proxy -u HTTP_PROXY -u http_proxy -u HTTPS_PROXY -u https_proxy \
  "${CMD[@]}"
}

run_eval_and_log() {
  local EXP_ID="$1"
  local OUT_DIR="$OUTPUT_ROOT/$EXP_ID"
  local OUT_FILE="$OUT_DIR/results.json"
  local EVAL_FILE="$OUT_DIR/eval_results.jsonl"
  local STAT_FILE="$OUT_DIR/sinmuluna.txt"

  env -u ALL_PROXY -u all_proxy -u HTTP_PROXY -u http_proxy -u HTTPS_PROXY -u https_proxy \
  PYTHONPATH=. python evaluation/evaluate_responses.py \
    --results_file "$OUT_FILE" \
    --ground_truth_file "$INPUT_FILE" \
    --output_file "$EVAL_FILE" \
    --model "$EVAL_LLM_MODEL" \
    --base_url "$EVAL_LLM_SERVER" \
    --api_key_file "$EVAL_KEY_FILE" \
    --add_notanswerable \
    --n_jobs 1

  python evaluation/calc_sin_mul_una.py \
    --eval_results_file "$EVAL_FILE" | tee "$STAT_FILE"

  python - <<'PY' "$EXP_ID" "$OUT_FILE" "$EVAL_FILE" "$ABLATION_CSV"
import sys
from aamr.utils.metrics_utils import compute_split_metrics, append_ablation_row

exp_id, qa_file, eval_file, csv_file = sys.argv[1:]
metrics = compute_split_metrics(eval_file)
append_ablation_row(csv_file, {
    "experiment_id": exp_id,
    "mode": exp_id,
    "qa_results_file": qa_file,
    "eval_results_file": eval_file,
    "overall_acc_pct": metrics.overall_acc_pct,
    "sin_acc_pct": metrics.sin_acc_pct,
    "mul_acc_pct": metrics.mul_acc_pct,
    "una_acc_pct": metrics.una_acc_pct,
    "other_acc_pct": metrics.other_acc_pct,
    "denominator_n": metrics.denominator_n,
    "correct_n": metrics.correct_n,
    "notes": "simpledoc_plus ablation",
})
print(
    f"[simpledoc_plus] {exp_id}: "
    f"overall={metrics.overall_acc_pct}% "
    f"sin={metrics.sin_acc_pct}% mul={metrics.mul_acc_pct}% "
    f"una={metrics.una_acc_pct}% other={metrics.other_acc_pct}%"
)
PY
}

# 1) baseline_recheck
run_simpledoc_experiment \
  simpledoc_baseline_recheck \
  --disable_verifier \
  --verifier_mode none \
  --disable_page_rerank \
  --disable_local_expansion
run_eval_and_log simpledoc_baseline_recheck

# 2) verifier_only
run_simpledoc_experiment \
  simpledoc_plus_verifier_only \
  --enable_verifier \
  --disable_page_rerank \
  --disable_local_expansion
run_eval_and_log simpledoc_plus_verifier_only

# 3) rerank_only
run_simpledoc_experiment \
  simpledoc_plus_rerank_only \
  --disable_verifier \
  --verifier_mode none \
  --enable_page_rerank \
  --disable_local_expansion
run_eval_and_log simpledoc_plus_rerank_only

# 4) verifier_rerank
run_simpledoc_experiment \
  simpledoc_plus_verifier_rerank \
  --enable_verifier \
  --enable_page_rerank \
  --disable_local_expansion
run_eval_and_log simpledoc_plus_verifier_rerank

# 5) full
run_simpledoc_experiment \
  simpledoc_plus_full \
  --enable_verifier \
  --enable_page_rerank \
  --enable_local_expansion \
  --local_expansion_max_extra_pages 1 \
  --local_expansion_for_multihop_only
run_eval_and_log simpledoc_plus_full

# 6) verifier on existing results only (no retrieval/QA rerun)
EXISTING_EXP="simpledoc_plus_verifier_on_existing_results"
EXISTING_DIR="$OUTPUT_ROOT/$EXISTING_EXP"
mkdir -p "$EXISTING_DIR"
python scripts/run_simpledoc_plus_verifier_on_existing_results.py \
  --input_file outputs/simpledoc_chat/results.json \
  --output_file "$EXISTING_DIR/results.json" \
  --summaries_dir "$SUMMARIES_DIR" \
  --experiment_id "$EXISTING_EXP" \
  --enable_verifier \
  --verifier_mode "$VERIFIER_MODE" \
  --verifier_answerable_threshold "$VERIFIER_ANSWERABLE_THRESHOLD" \
  --verifier_insufficient_threshold "$VERIFIER_INSUFFICIENT_THRESHOLD" \
  --verifier_conflict_threshold "$VERIFIER_CONFLICT_THRESHOLD"
run_eval_and_log "$EXISTING_EXP"

echo "[simpledoc_plus] all experiments finished"
echo "[simpledoc_plus] summary csv: $ABLATION_CSV"
