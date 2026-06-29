# SimpleDoc smoke test — 2 QA samples with golden pages
# Run in PowerShell after starting vLLM on remote server:
#   .\smoke_test.ps1

$env:PYTHONPATH = "E:\doct\SimpleDoc"
$env:SSL_CERT_FILE = "D:\soft\anaconda\envs\simpledoc\Lib\site-packages\certifi\cacert.pem"
conda activate simpledoc

python modules/step03_target_page_qa.py `
  --input_file data/MMLongBench/samples.json `
  --data_base_path data/MMLongBench/documents `
  --output_file outputs/smoke_test_2samples.jsonl `
  --model Qwen/Qwen3-VL-8B-Instruct `
  --base_url http://192.168.180.190:8000/v1 `
  --api_key_file E:/doct/SimpleDoc/.api_key `
  --use_golden_retrieval `
  --n_jobs 1 `
  --subsample 2 `
  --max_pages 20 `
  --max_tokens 512

Write-Host "`n=== Results ===" -ForegroundColor Green
Get-Content outputs/smoke_test_2samples.jsonl
