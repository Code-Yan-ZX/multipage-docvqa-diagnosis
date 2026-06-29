#!/bin/bash
# CAAR: Confidence-Aware Active Retrieval experiment
#
# Requires:
#   192.168.180.190:8000   Qwen3-VL-8B (VLM QA)
#   61.172.169.173:10883   zcjgpt3 (retrieval LLM + sub-query generation)
#
# Optional (not needed with query_top_pages cache):
#   192.168.180.190:8001   ColQwen2.5 (embedding)

set -euo pipefail

export SSL_CERT_FILE="${SSL_CERT_FILE:-D:/soft/anaconda/envs/simpledoc/Lib/site-packages/certifi/cacert.pem}"
export PYTHONPATH="${PYTHONPATH:-.}"

# ---- Config -----------------------------------------------------------
DATASET="${1:-MMLongBench}"
SUBSAMPLE="${2:-}"   # set to e.g. 50 for quick test

SUMMARIES_DIR="data/${DATASET}/summary/qwen25_32b/summaries"
if [ ! -d "$SUMMARIES_DIR" ]; then
    SUMMARIES_DIR="outputs/qwen25_32b/summaries"
fi

# ---- CAAR-specific knobs ----------------------------------------------
ENABLE_CAAR="--enable_caar"
VERIFIER_MODE="score_based"
VERIFIER_INSUFFICIENT_THRESHOLD="0.20"
CAAR_RRF_K="60"
CAAR_MAX_SUBQUERIES="3"

OUTPUT_FILE="outputs/caar/results.json"

EXTRA_ARGS=()
if [ -n "$SUBSAMPLE" ]; then
    EXTRA_ARGS+=(--subsample "$SUBSAMPLE")
fi

echo "============================================"
echo "  CAAR Experiment"
echo "  Retrieval:  zcjgpt3 @ 61.172.169.173:10883"
echo "  QA (VLM):   Qwen3-VL-8B @ 192.168.180.190:8000"
echo "  Output:     $OUTPUT_FILE"
echo "  SubSample:  ${SUBSAMPLE:-full 1073}"
echo "============================================"

python pipeline/run_caar_chat.py \
    --input_file "data/${DATASET}/samples.json" \
    --output_file "$OUTPUT_FILE" \
    --summaries_dir "$SUMMARIES_DIR" \
    --data_base_path "data/${DATASET}/documents" \
    --query_top_pages_file "data/${DATASET}/query_top_pages/top_pages_k30_full.json" \
    \
    --retrieval_model zcjgpt3 \
    --retrieval_base_url http://61.172.169.173:10883/v1 \
    --retrieval_api_key_file .env.local \
    --retrieval_prompt_file prompts/page_retrieval_prompt.txt \
    --max_tokens_retrieval 32768 \
    --max_page_retrieval 30 \
    --retrieval_timeout 120 \
    \
    --qa_model Qwen/Qwen3-VL-8B-Instruct \
    --qa_base_url http://192.168.180.190:8000/v1 \
    --qa_api_key_file .api_key \
    --qa_prompt_file prompts/doc_qa_prompt.txt \
    --max_tokens_qa 2048 \
    --qa_timeout 300 \
    \
    --image_dpi 150 \
    --max_pages 25 \
    --cache_seed 42 \
    \
    $ENABLE_CAAR \
    --caar_rrf_k $CAAR_RRF_K \
    --caar_max_subqueries $CAAR_MAX_SUBQUERIES \
    \
    --enable_verifier \
    --verifier_mode "$VERIFIER_MODE" \
    --verifier_insufficient_threshold "$VERIFIER_INSUFFICIENT_THRESHOLD" \
    "${EXTRA_ARGS[@]}"

echo ""
echo "Done. Results → $OUTPUT_FILE"
echo ""
echo "Evaluate with:"
echo "  bash evaluation/evaluate_caar.sh  # (run after pipeline completes)"
