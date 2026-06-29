#!/bin/bash

echo "Running SimpleDoc AG2 Chat Pipeline"

# Server configuration
# VLM/LLM server: 192.168.180.190:8000 (Qwen3-VL-8B-Instruct)
BASE_URL="http://192.168.180.190:8000/v1"
API_KEY_FILE=".api_key"
RETRIEVAL_MODEL="Qwen/Qwen3-VL-8B-Instruct"
QA_MODEL="Qwen/Qwen3-VL-8B-Instruct"

# Pre-computed cache paths
QUERY_TOP_PAGES="data/MMLongBench/query_top_pages/top_pages_k30_full.json"

for dataset in MMLongBench; do
  for max_page_retrieval in 30; do
    summaries_dir="data/${dataset}/summary/qwen25_32b/summaries"
    if [ ! -d "${summaries_dir}" ]; then
      summaries_dir="outputs/qwen25_32b/summaries"
    fi

    python pipeline/run_simpledoc_chat.py \
      --input_file data/${dataset}/samples.json \
      --output_file outputs/simpledoc_chat/results.json \
      --summaries_dir ${summaries_dir} \
      --data_base_path data/${dataset}/documents \
      --retrieval_model ${RETRIEVAL_MODEL} \
      --qa_model ${QA_MODEL} \
      --api_key_file ${API_KEY_FILE} \
      --cache_seed 42 \
      --base_url_retrieval ${BASE_URL} \
      --base_url_qa ${BASE_URL} \
      --retrieval_prompt_file prompts/page_retrieval_prompt.txt \
      --qa_prompt_file prompts/doc_qa_prompt.txt \
      --query_top_pages_file ${QUERY_TOP_PAGES} \
      --max_tokens_retrieval 4096 \
      --max_tokens_qa 2048 \
      --image_dpi 150 \
      --max_iter 4 \
      --max_pages 10 \
      --max_page_retrieval ${max_page_retrieval} \
      --use_embedding_based_retrieval
  done
done
