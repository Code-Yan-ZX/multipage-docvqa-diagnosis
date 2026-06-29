#!/usr/bin/env bash
set -euo pipefail

INPUT_FILE=${INPUT_FILE:-data/MMLongBench/samples.json}
SUMMARIES_DIR=${SUMMARIES_DIR:-data/MMLongBench/summary/qwen25_32b/summaries}
PAGE_INDEX_FILE=${PAGE_INDEX_FILE:-outputs/aamr/indexes/page_visual_index.json}
BLOCK_INDEX_FILE=${BLOCK_INDEX_FILE:-outputs/aamr/indexes/block_region_index.json}
QUERY_TOP_PAGES_FILE=${QUERY_TOP_PAGES_FILE:-data/MMLongBench/query_top_pages/top_pages_k30_full.json}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/aamr/verifier}
SUBSAMPLE=${SUBSAMPLE:-}
SEED=${SEED:-42}

mkdir -p "$OUTPUT_DIR"

PREP_CMD=(
  python preprocess/aamr_prepare_verifier_data.py
  --input_file "$INPUT_FILE"
  --summaries_dir "$SUMMARIES_DIR"
  --page_index_file "$PAGE_INDEX_FILE"
  --block_index_file "$BLOCK_INDEX_FILE"
  --query_top_pages_file "$QUERY_TOP_PAGES_FILE"
  --output_dir "$OUTPUT_DIR"
  --output_file "$OUTPUT_DIR/train_features.jsonl"
  --seed "$SEED"
)

if [[ -n "$SUBSAMPLE" ]]; then
  PREP_CMD+=(--subsample "$SUBSAMPLE")
fi

"${PREP_CMD[@]}"

python aamr/verifier/train_verifier.py \
  --train_features_file "$OUTPUT_DIR/train_features.jsonl" \
  --output_dir "$OUTPUT_DIR" \
  --seed "$SEED"

echo "[aamr] verifier training complete"
