#!/usr/bin/env bash
# R2-1: same-configuration multi-seed reliability audit (Reviewer 2, Major 1).
# Runs SimpleDoc+ with EXACTLY the same configuration (max_iter=4, T=0.6,
# identical prompts/caching) for N independent seeds. Independence stems from
# stochastic sampling (no fixed sampling seed), NOT from any config change.
# Usage: bash scripts/run_reliability_seeds.sh [number_of_seeds]
set -euo pipefail
cd "$(dirname "$0")/.."

NSEEDS="${1:-3}"
PYBIN=/home/dell/miniconda3/envs/qwen3vl/bin/python
BASE_CLI=(
  --input_file data/MMLongBench/samples.json
  --summaries_dir data/MMLongBench/summary/qwen25_32b/summaries
  --data_base_path data/MMLongBench/documents
  --retrieval_model Qwen/Qwen3-VL-8B-Instruct
  --qa_model Qwen/Qwen3-VL-8B-Instruct
  --api_key_file .api_key
  --base_url_retrieval http://127.0.0.1:8000/v1
  --base_url_qa http://127.0.0.1:8000/v1
  --retrieval_prompt_file prompts/page_retrieval_prompt.txt
  --qa_prompt_file prompts/doc_qa_prompt.txt
  --query_top_pages_file data/MMLongBench/query_top_pages/top_pages_k30_full.json
  --max_tokens_retrieval 4096
  --max_tokens_qa 2048
  --image_dpi 150
  --max_iter 4
  --max_pages 10
  --max_page_retrieval 30
  --retrieval_temperature 0.6
  --use_embedding_based_retrieval
)

mkdir -p outputs/r2_seeds
for i in $(seq 1 "$NSEEDS"); do
  OUT="outputs/r2_seeds/seed${i}/results.json"
  if [ -s "$OUT" ]; then
    n=$(PYTHONPATH=. $PYBIN -c "import json;print(len(json.load(open('$OUT'))))" 2>/dev/null || echo 0)
    if [ "$n" -ge 1073 ]; then echo "seed$i already complete ($n)"; continue; fi
  fi
  echo "[$(date '+%F %T')] starting seed $i"
  PYTHONPATH=. $PYBIN -u pipeline/run_simpledoc_chat.py "${BASE_CLI[@]}" \
    --output_file "$OUT" > "outputs/r2_seeds/seed${i}.log" 2>&1
  echo "[$(date '+%F %T')] seed $i done: $(grep -c 'saved' "outputs/r2_seeds/seed${i}.log" || true)"
done
echo "ALL SEEDS DONE"