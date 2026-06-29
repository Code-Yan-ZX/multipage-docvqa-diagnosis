#!/usr/bin/env bash
set -euo pipefail

INPUT_FILE=${INPUT_FILE:-data/MMLongBench/samples.json}
DOCUMENTS_DIR=${DOCUMENTS_DIR:-data/MMLongBench/documents}
SUMMARIES_DIR=${SUMMARIES_DIR:-data/MMLongBench/summary/qwen25_32b/summaries}
EMBEDDINGS_DIR=${EMBEDDINGS_DIR:-data/MMLongBench/embeddings}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/aamr/indexes}
SUBSAMPLE=${SUBSAMPLE:-}
SEED=${SEED:-42}

mkdir -p "$OUTPUT_DIR"

PAGE_CMD=(
  python preprocess/aamr_build_page_index.py
  --input_file "$INPUT_FILE"
  --documents_dir "$DOCUMENTS_DIR"
  --summaries_dir "$SUMMARIES_DIR"
  --embeddings_dir "$EMBEDDINGS_DIR"
  --output_dir "$OUTPUT_DIR"
  --output_file "$OUTPUT_DIR/page_visual_index.json"
  --seed "$SEED"
)

BLOCK_CMD=(
  python preprocess/aamr_build_block_region_index.py
  --input_file "$INPUT_FILE"
  --documents_dir "$DOCUMENTS_DIR"
  --output_dir "$OUTPUT_DIR"
  --page_index_file "$OUTPUT_DIR/page_visual_index.json"
  --output_file "$OUTPUT_DIR/block_region_index.json"
  --seed "$SEED"
)

if [[ -n "$SUBSAMPLE" ]]; then
  PAGE_CMD+=(--subsample "$SUBSAMPLE")
  BLOCK_CMD+=(--subsample "$SUBSAMPLE")
fi

"${PAGE_CMD[@]}"
"${BLOCK_CMD[@]}"

echo "[aamr] preprocess complete"
