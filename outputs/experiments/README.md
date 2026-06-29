# Experiment Results Summary

All evaluation results in `outputs/experiments/`. Each `.jsonl` file is one line per sample with `{"score": 0|1, ...}` from DeepSeek-Chat evaluation.

## Results Table

| Dataset | Method | Model | N | Correct | Accuracy |
|---------|--------|-------|---|---------|----------|
| MMLongBench | GT Pages 27B | Qwen3.5-VL-27B (zcj-vl3) | 1073 | 840 | **78.29%** |
| MMLongBench | GT Pages 8B v2 | Qwen3-VL-8B-Instruct | 1073 | 732 | **68.22%** |
| MMLongBench | SimpleDoc+ | Qwen3-VL-8B-Instruct | 1073 | 643 | **59.93%** |
| MMLongBench | VGDA MaxSim | Qwen3-VL-8B-Instruct | 1073 | 628 | **58.53%** |
| MMLongBench | VGDA Full (force) | Qwen3-VL-8B-Instruct | 1073 | 628 | **58.53%** |
| MMLongBench | FB (CAAR) | Qwen3-VL-8B-Instruct | 1073 | 618 | **57.60%** |
| MMLongBench | FB + NumExempt | Qwen3-VL-8B-Instruct | 1073 | 605 | **56.38%** |
| | | | | | |
| LongDocURL | GT Pages 8B v3 | Qwen3-VL-8B-Instruct | 2325 | 1719 | **73.94%** |
| LongDocURL | SimpleDoc+ T=0 | Qwen3-VL-8B-Instruct | 2325 | 1573 | **67.66%** |
| | | | | | |
| PaperTab | SimpleDoc+ T=0 | Qwen3-VL-8B-Instruct | 393 | 209 | **53.18%** |
| | | | | | |
| FetaTab | SimpleDoc+ T=0 | Qwen3-VL-8B-Instruct | 1016 | 759 | **74.70%** |

## File Mapping

| File | Dataset | Method | Notes |
|------|---------|--------|-------|
| `mm_gt27b.jsonl` | MMLongBench | GT Pages 27B | Upper bound, all 1073 truly run |
| `mm_gt8b.jsonl` | MMLongBench | GT Pages 8B v2 | MAX_TOKENS=2048 + gtpages prompt. v1 (65.98%) had truncation bug |
| `mm_simpledoc_plus.jsonl` | MMLongBench | SimpleDoc+ | Best retrieval method, max_iter=4, T=0.6 |
| `mm_vgda_maxsim.jsonl` | MMLongBench | VGDA MaxSim | T=0 + MaxSim scores |
| `mm_vgda_full.jsonl` | MMLongBench | VGDA Full | T=0 + MaxSim + force top-5 |
| `mm_fb_caar.jsonl` | MMLongBench | FB (CAAR) | Multi-round verification + RRF merge |
| `mm_fb_num_exempt.jsonl` | MMLongBench | FB + NumExempt | Numerical questions exempt |
| `ld_gt8b.jsonl` | LongDocURL | GT Pages 8B v3 | Fixed: 0-indexed pages + MAX_TOKENS=2048 |
| `ld_simpledoc_t0.jsonl` | LongDocURL | SimpleDoc+ T=0 | Retrieval T=0, max_iter=4 |
| `pt_simpledoc_t0.jsonl` | PaperTab | SimpleDoc+ T=0 | Retrieval T=0, max_iter=4 |
| `ft_simpledoc_t0.jsonl` | FetaTab | SimpleDoc+ T=0 | Retrieval T=0, max_iter=4 |

## Excluded (Buggy)

| Run | Issue | Accuracy |
|-----|-------|----------|
| MMLongBench GT Pages 8B v1 | MAX_TOKENS=512 truncation, 100 query_update | 65.98% |
| LongDocURL GT Pages 8B v1 | MAX_TOKENS=512 truncation | 23.78% |
| LongDocURL GT Pages 8B v2 | 0-indexed evidence_pages off-by-one | 24.13% |

## Key Findings

- **27B vs 8B scaling**: GT Pages 27B (78.29%) vs 8B (68.22%) = **+10.07pp** on MMLongBench
- **Retrieval gap (MMLongBench)**: GT 8B (68.22%) vs SimpleDoc+ (59.93%) = **+8.29pp** retrieval headroom
- **Retrieval gap (LongDocURL)**: GT 8B (73.94%) vs SimpleDoc+ T=0 (67.67%) = **+6.27pp**
- **VGDA**: MaxSim score injection + force top-5 provide zero gain over SimpleDoc+ T=0.6
- **FB (CAAR)**: Multi-round verification underperforms SimpleDoc+ by 2.33pp
- **Cross-dataset SimpleDoc+ T=0**: FetaTab 74.70% > LongDocURL 67.67% > MMLongBench 59.93% > PaperTab 53.18%
- **MMLongBench NA**: All GT methods score 99.10% NA, SimpleDoc+ only 71.95% — retrieval-based NA detection is the weakest link

## Eval Format

Each line is a JSON object from DeepSeek-Chat eval:
```json
{
  "score": 0|1,
  "doc_id": "...",
  "question": "...",
  "predicted_answer": "...",
  "ground_truth": "...",
  "evidence_pages": [...],
  "evidence_sources": [...],
  "is_notanswerable_gt": true|false,
  "explanation": "{\"binary_correctness\": 0|1}",
  "error": null
}
```

## Run Commands

### GT Pages (any dataset + model)
```bash
# MMLongBench 8B
PYTHONPATH=. python pipeline/run_gt_pages_8b.py
# LongDocURL 8B
PYTHONPATH=. python pipeline/run_gt_pages_8b_longdocurl.py
# MMLongBench 27B
PYTHONPATH=. python pipeline/run_gt_pages_27b.py
```

### SimpleDoc+
```bash
PYTHONPATH=. python pipeline/run_simpledoc_chat.py \
  --input_file <samples.json> --output_file <results.json> \
  --retrieval_temperature 0.0 --max_iter 4 \
  --use_embedding_based_retrieval ...
```

### DeepSeek Evaluation
```bash
PYTHONPATH=. python evaluation/evaluate_responses.py \
  --results_file <results.jsonl> --ground_truth_file <samples.json> \
  --output_file <eval.jsonl> --model deepseek-chat \
  --base_url https://api.deepseek.com --api_key_file .deepseek_api_key \
  --max_tokens 512 --n_jobs 8 --add_notanswerable
```
