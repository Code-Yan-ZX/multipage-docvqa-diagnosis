#!/bin/bash
#
# MEGR (Missing-Evidence Guided Retrieval) Experiment
#
# Runs the MEGR pipeline on the first 50 samples of MMLongBench.
# Compares against: SimpleDoc, SimpleDoc+, Feedback Loop baselines.
#

set -euo pipefail

echo "=============================================="
echo "  MEGR Experiment — First 50 Samples"
echo "=============================================="

# Configuration
BASE_URL="http://192.168.180.190:8000/v1"
API_KEY_FILE=".api_key"
RETRIEVAL_MODEL="Qwen/Qwen3-VL-8B-Instruct"
QA_MODEL="Qwen/Qwen3-VL-8B-Instruct"
COLQWEN_URL="http://192.168.180.190:8001"
EMBEDDINGS_DIR="data/MMLongBench/embeddings"
SUMMARIES_DIR="data/MMLongBench/summary/qwen25_32b/summaries"
INPUT_FILE="data/MMLongBench/samples.json"
QUERY_TOP_PAGES="data/MMLongBench/query_top_pages/top_pages_k30_full.json"
DATA_BASE="data/MMLongBench/documents"

N_SAMPLES=50

# -------- MEGR (primary experiment) --------
echo ""
echo "--- Running MEGR ---"
PYTHONPATH=. python pipeline/run_megr_chat.py \
  --input_file ${INPUT_FILE} \
  --output_file outputs/megr/results.json \
  --summaries_dir ${SUMMARIES_DIR} \
  --data_base_path ${DATA_BASE} \
  --retrieval_model ${RETRIEVAL_MODEL} \
  --qa_model ${QA_MODEL} \
  --retrieval_base_url ${BASE_URL} \
  --qa_base_url ${BASE_URL} \
  --retrieval_api_key_file ${API_KEY_FILE} \
  --qa_api_key_file ${API_KEY_FILE} \
  --retrieval_prompt_file prompts/page_retrieval_prompt.txt \
  --qa_prompt_file prompts/doc_qa_prompt_nothinking.txt \
  --query_top_pages_file ${QUERY_TOP_PAGES} \
  --max_tokens_retrieval 4096 \
  --max_tokens_qa 2048 \
  --image_dpi 150 \
  --max_pages 25 \
  --max_page_retrieval 30 \
  --fb_max_iter 2 \
  --fb_max_subqueries 3 \
  --fb_rrf_k 60 \
  --fb_verifier_prompt_file prompts/feedback_verifier_prompt.txt \
  --megr_gap_extractor_prompt_file prompts/evidence_gap_extractor_prompt.txt \
  --megr_intent_generator_prompt_file prompts/retrieval_intent_generator_prompt.txt \
  --enable_megr \
  --enable_verifier \
  --colqwen_url ${COLQWEN_URL} \
  --colqwen_topk 15 \
  --embeddings_dir ${EMBEDDINGS_DIR} \
  --subsample ${N_SAMPLES} \
  --seed 42

# -------- Evaluation --------
echo ""
echo "--- Evaluating MEGR ---"
PYTHONPATH=. python evaluation/evaluate_responses.py \
  --results_file outputs/megr/results.json \
  --ground_truth_file data/MMLongBench/samples.json \
  --output_file outputs/megr/eval_output.jsonl \
  --model deepseek-chat \
  --base_url https://api.deepseek.com \
  --api_key_file .deepseek_api_key \
  --max_tokens 512 \
  --n_jobs 8 \
  --add_notanswerable

# -------- Generate Report --------
echo ""
echo "--- Generating MEGR Report ---"
PYTHONPATH=. python scripts/generate_megr_report.py \
  --megr_results outputs/megr/results.json \
  --megr_eval outputs/megr/eval_output.jsonl \
  --output_report outputs/megr/report.md \
  --n_samples ${N_SAMPLES}

echo ""
echo "=============================================="
echo "  MEGR experiment complete."
echo "  Results:   outputs/megr/results.json"
echo "  Eval:      outputs/megr/eval_output.jsonl"
echo "  Report:    outputs/megr/report.md"
echo "=============================================="
