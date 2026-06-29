#!/bin/bash
# VGDA ablation experiment — full 1073 samples, T=0 retrieval
# Run from SimpleDoc directory: bash scripts/run_vgda_ablation.sh
set -euo pipefail
export PYTHONPATH=.

RUN="${1:-both}"  # "maxsim_only" | "full_vgda" | "both"

BASE_ARGS=(
    --input_file data/MMLongBench/samples.json
    --summaries_dir data/MMLongBench/summary/qwen25_32b/summaries
    --data_base_path data/MMLongBench/documents
    --retrieval_model Qwen/Qwen3-VL-8B-Instruct
    --qa_model Qwen/Qwen3-VL-8B-Instruct
    --api_key_file .api_key
    --base_url_retrieval http://192.168.180.190:8000/v1
    --base_url_qa http://192.168.180.190:8000/v1
    --retrieval_prompt_file prompts/page_retrieval_prompt.txt
    --qa_prompt_file prompts/doc_qa_prompt.txt
    --query_top_pages_file data/MMLongBench/query_top_pages/top_pages_k30_full.json
    --max_tokens_retrieval 4096 --max_tokens_qa 2048 --image_dpi 150
    --max_iter 4 --max_pages 10 --max_page_retrieval 30
    --use_embedding_based_retrieval
    --retrieval_temperature 0.0
)

if [ "$RUN" = "maxsim_only" ] || [ "$RUN" = "both" ]; then
    echo "=== Ablation 1: SimpleDoc+ + MaxSim injection (T=0, no force) ==="
    python -u pipeline/run_simpledoc_chat.py \
        "${BASE_ARGS[@]}" \
        --use_maxsim_scores \
        --output_file outputs/vgda_ablation_maxsim/results.json
    echo "Done: outputs/vgda_ablation_maxsim/results.json"
fi

if [ "$RUN" = "full_vgda" ] || [ "$RUN" = "both" ]; then
    echo "=== Ablation 2: SimpleDoc+ + MaxSim injection + Force top-5 (Full VGDA) ==="
    python -u pipeline/run_simpledoc_chat.py \
        "${BASE_ARGS[@]}" \
        --use_maxsim_scores \
        --force_top5_maxsim \
        --output_file outputs/vgda_ablation_full/results.json
    echo "Done: outputs/vgda_ablation_full/results.json"
fi
