#!/bin/bash
# =============================================================
# Feedback Loop — Full Experiment Suite
# Run on server with Qwen3-VL-8B for retrieval + QA.
# Evaluate with DeepSeek V4 Pro.
# =============================================================
set -e

# ---- Config ----
PYTHONPATH="${PYTHONPATH:-.}"
export PYTHONPATH

QWEN_BASE="http://192.168.180.190:8000/v1"
QWEN_MODEL="Qwen/Qwen3-VL-8B-Instruct"
QWEN_KEY=".api_key"
DATA_DIR="data/MMLongBench"
SUMMARY_DIR="${DATA_DIR}/summary/qwen25_32b/summaries"
TOP_PAGES="${DATA_DIR}/query_top_pages/top_pages_k30_full.json"
SAMPLES="${DATA_DIR}/samples.json"
MAX_PAGES=15
MAX_ITER=2

DEEPSEEK_BASE="https://api.deepseek.com"
DEEPSEEK_MODEL="deepseek-v4-pro"
DEEPSEEK_KEY=".eval_api_key"

OUTDIR="outputs/feedback_loop_final"
mkdir -p "${OUTDIR}"

echo "============================================"
echo "Experiment 1/3: Feedback Loop (full 1073)"
echo "============================================"
python pipeline/run_feedback_loop.py \
  --retrieval_model "${QWEN_MODEL}" \
  --retrieval_base_url "${QWEN_BASE}" \
  --retrieval_api_key_file "${QWEN_KEY}" \
  --qa_model "${QWEN_MODEL}" \
  --qa_base_url "${QWEN_BASE}" \
  --qa_api_key_file "${QWEN_KEY}" \
  --summaries_dir "${SUMMARY_DIR}" \
  --query_top_pages_file "${TOP_PAGES}" \
  --input_file "${SAMPLES}" \
  --output_file "${OUTDIR}/fb_loop_results.json" \
  --max_pages ${MAX_PAGES} \
  --fb_max_iter ${MAX_ITER} \
  --seed 42

echo ""
echo "============================================"
echo "Experiment 2/3: SimpleDoc baseline (Qwen3-VL-8B retrieval)"
echo "============================================"
python pipeline/run_feedback_loop.py \
  --retrieval_model "${QWEN_MODEL}" \
  --retrieval_base_url "${QWEN_BASE}" \
  --retrieval_api_key_file "${QWEN_KEY}" \
  --qa_model "${QWEN_MODEL}" \
  --qa_base_url "${QWEN_BASE}" \
  --qa_api_key_file "${QWEN_KEY}" \
  --summaries_dir "${SUMMARY_DIR}" \
  --query_top_pages_file "${TOP_PAGES}" \
  --input_file "${SAMPLES}" \
  --output_file "${OUTDIR}/simpledoc_baseline_results.json" \
  --max_pages ${MAX_PAGES} \
  --disable_feedback_loop \
  --seed 42

echo ""
echo "============================================"
echo "Experiment 3/3: GT Pages (upper bound)"
echo "============================================"
python modules/step03_target_page_qa.py \
  --input_file "${SAMPLES}" \
  --output_file "${OUTDIR}/gtpages_results.json" \
  --model "${QWEN_MODEL}" \
  --base_url "${QWEN_BASE}" \
  --api_key_file "${QWEN_KEY}" \
  --use_golden_retrieval \
  --n_jobs 1 \
  --max_pages 20 \
  --max_tokens 512

echo ""
echo "============================================"
echo "Evaluation: All three experiments"
echo "============================================"

for exp in fb_loop simpledoc_baseline gtpages; do
  echo ""
  echo "--- Evaluating: ${exp} ---"
  python evaluation/evaluate_responses.py \
    --results_file "${OUTDIR}/${exp}_results.json" \
    --output_file "${OUTDIR}/${exp}_eval.jsonl" \
    --model "${DEEPSEEK_MODEL}" \
    --base_url "${DEEPSEEK_BASE}" \
    --api_key_file "${DEEPSEEK_KEY}" \
    --add_notanswerable \
    --n_jobs 4
done

echo ""
echo "============================================"
echo "All experiments complete."
echo "Results in: ${OUTDIR}/"
echo "============================================"
