# Multi-Page DocVQA Diagnosis

> Diagnosis and improvement of retrieval-augmented multi-page Document Visual Question Answering pipelines. This repository builds on the **SimpleDoc** baseline (Jain et al., 2025) and adds new retrieval, verification, and abstention modules.

[![Paper (baseline)](https://img.shields.io/badge/baseline-SimpleDoc-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2506.14035)

## What this repo contributes

On top of the SimpleDoc baseline, this project implements and ablates four directions:

| Module | Path | What it does |
|--------|------|--------------|
| **SimpleDoc+** | `pipeline/run_simpledoc_chat.py`, `agent/`, `modules/step0X_*.py` | Bug-fixed iterative loop (`max_iter=4`) that resolves the page–answer mismatch in the original `max_iter=3` design, plus the canonical run config used as the reference method. |
| **VGDA** | `scripts/run_vgda_ablation.sh`, `modules/step02_page_retrieval.py` | Injects normalized ColQwen MaxSim relevance scores into the LLM page-selection prompt. Two variants: *MaxSim only* and *force top-5*. |
| **FB / CAAR** | `pipeline/run_feedback_loop.py`, `modules/simpledoc_plus/caar.py`, `pipeline/run_caar_chat.py` | Clue-Aware Augmented Retrieval — a verifier checks round-1 evidence quality, generates sub-queries for missing clues, RRF-merges round-2 results, and re-runs QA. |
| **AAMR** | `aamr/` | Answerability-Aware Multi-granular Retrieval — visual late-interaction + structure-aware block/region retrieval + an evidence sufficiency verifier + a calibrated abstention policy. |
| **MEGR** | `pipeline/run_megr_chat.py`, `modules/simpledoc_plus/evidence_gap_extractor.py` | Missing-Evidence Guided Retrieval — extracts evidence gaps and re-retrieves. |

Baseline / upper-bound runners:
- `pipeline/run_gt_pages_8b*.py` — direct VLM QA on ground-truth evidence pages (8B Qwen3-VL), the retrieval upper bound.
- `pipeline/run_gt_pages_27b.py` — same protocol on the 27B VLM, the QA-capability upper bound.

## Main results

Evaluator: **DeepSeek-Chat** (T=0), binary correctness prompt (verbatim from the official SimpleDoc evaluation). All MMLongBench runs include the 221 not-answerable items (`--add_notanswerable`).

### MMLongBench (1073 samples = 852 answerable + 221 NA)

| Method | Accuracy | Answerable-only | NA-only | Config |
|--------|----------|-----------------|---------|--------|
| **GT Pages 27B** (upper bound) | **78.29%** (840/1073) | **72.89%** (621/852) | **99.10%** (219/221) | Golden evidence pages, 27B VLM |
| **GT Pages 8B** (upper bound) | **68.22%** (732/1073) | **60.21%** (513/852) | **99.10%** (219/221) | Golden evidence pages, 8B VLM |
| **SimpleDoc+** (main table) | **58.34%** (626/1073) | **55.28%** (471/852) | **70.14%** (155/221) | `max_iter=4`, retrieval **T=0** (deterministic), ColQwen cache |
| SimpleDoc+ (T=0.6) | 59.93% (643/1073) | 56.81% (484/852) | 71.95% (159/221) | Reliability/error analyses only (single-seed T=0.6) |
| VGDA MaxSim only | 58.53% (628/1073) | 56.92% (485/852) | 64.71% (143/221) | T=0, MaxSim scores in prompt, no force |
| VGDA Full (force top-5) | 58.53% (628/1073) | 56.92% (485/852) | 64.71% (143/221) | Same + force top-5 MaxSim pages |
| FB / CAAR | 57.60% | — | — | Multi-round retrieval + verification + QA |
| SimpleDoc (original baseline) | 57.04% | — | — | `max_iter=3`, no retry |

> Main-table numbers use deterministic `T=0` inference for the page-selection
> stage (Table 3 of the paper). The `T=0.6` SimpleDoc+ run (59.93%) is retained
> only for the single-seed subset-level and reliability analyses described in the
> paper, following the Reviewer-2 request for a single inference caliber.

### LongDocURL (2325 samples)

| Method | Accuracy | Config |
|--------|----------|--------|
| **GT Pages 8B v3** | **73.94%** (1719/2325) | Fixed 0-index off-by-one + MAX_TOKENS=2048 |
| **SimpleDoc+ T=0** | **67.66%** (1573/2325) | Retrieval T=0, ColQwen cache, `max_iter=4` |

Retrieval gap (GT 8B vs SimpleDoc+ T=0): **+6.27pp**.

Per-sample evaluation files and the cross-dataset summary live in [`outputs/experiments/`](outputs/experiments/README.md). Other artifacts: [`outputs/error_analysis/`](outputs/error_analysis/error_analysis_report.md) and [`outputs/simpledoc_plus_diagnosis.md`](outputs/simpledoc_plus_diagnosis.md).

### Key findings

- **VLM QA capability is the dominant bottleneck.** On answerable-only items, 8B→27B scaling gains **+12.68pp** (60.21% → 72.89%); the answerable retrieval gap between SimpleDoc+ and GT-8B is **+4.93pp** on MMLongBench (T=0), widening to **+6.27pp** on the multi-page-heavy LongDocURL.
- **VGDA score injection changes retrieval output but not correctness.** Force top-5 changes 95.1% of selected pages and 76.9% of answers, for a net +1 correctness flip — zero accuracy gain.
- **FB / CAAR underperforms SimpleDoc+ by 2.33pp.** Multi-round verification adds noise without recovering enough evidence.
- **MMLongBench NA is the weak link for retrieval-based methods.** All GT methods hit 99.10% NA accuracy; SimpleDoc+ only reaches 71.95% — retrieval-based abstention is far from solved.

## Project structure

```
├── agent/                    # AG2-compatible Retriever / Reasoning agents (SimpleDoc+ iterative loop)
├── pipeline/                 # Runners: SimpleDoc+, FB/CAAR, MEGR, GT-Pages (8B/27B, MMLongBench/LongDocURL)
├── modules/
│   ├── step02_page_retrieval.py
│   ├── step03_target_page_qa.py
│   └── simpledoc_plus/       # CAAR, verifier, query rewriter, evidence-gap extractor, retry gate, ...
├── aamr/                     # Answerability-aware multi-granular retrieval (retrieval, verifier, abstention)
├── prompts/                  # Retrieval, QA, summary, verifier, gap-extractor prompts
├── preprocess/               # Offline embedding + summary generation (27B and 32B backends)
├── server/                   # ColQwen2.5 embedding server + setup scripts
├── evaluation/               # DeepSeek-Chat binary-correctness evaluator
├── scripts/                  # Run/ablation/analysis shell + python entry points
├── outputs/                  # Results JSONs, eval JSONLs, analysis reports (public)
├── figures/                  # Architecture figures
└── install.sh                # pip install list
```

## Environment setup

Tested on Linux with conda. The pipeline assumes three GPU services are reachable; configure them via environment variables rather than hardcoded addresses.

```bash
conda create -n simpledoc python=3.12
conda activate simpledoc
bash install.sh
```

Required environment variables (set in your shell, never commit them):

| Variable | Purpose |
|----------|---------|
| `LLM_API_KEY` | API key for the vLLM endpoint serving Qwen3-VL-8B-Instruct / Qwen3.5-VL-27B |
| `LLM_SERVER` | Base URL of that vLLM endpoint (e.g. `http://<host>:8000/v1`) |
| `EVAL_LLM_API_KEY` | DeepSeek API key for the evaluator |
| `EVAL_LLM_SERVER` | `https://api.deepseek.com` |

Other endpoints (ColQwen embedding server, proxy) are passed via CLI flags such as `--colqwen_url`. All defaults in the code use placeholders like `192.168.180.190` — replace them with your own host before running.

### Model stack

| Role | Model | Notes |
|------|-------|-------|
| Page selection + QA | Qwen3-VL-8B-Instruct | Retrieval T=0.6 (default) / QA T=0.1, top_p=0.001 |
| QA upper bound | Qwen3.5-VL-27B (`zcj-vl3`) | GT-Pages-27B protocol |
| Page summaries | Qwen2.5-VL-32B-Instruct | Pre-generated offline, cached per page |
| Embedding / retrieval | ColQwen2.5-v0.2 (vidore) | MaxSim similarity, deterministic |
| Evaluation judge | DeepSeek-Chat | T=0; binary correctness |

## Running experiments

### SimpleDoc+ (reference method)

```bash
PYTHONPATH=. python pipeline/run_simpledoc_chat.py \
  --input_file data/MMLongBench/samples.json \
  --output_file outputs/simpledoc_chat/results.json \
  --summaries_dir data/MMLongBench/summary/qwen25_32b/summaries \
  --data_base_path data/MMLongBench/documents \
  --retrieval_model Qwen/Qwen3-VL-8B-Instruct \
  --qa_model Qwen/Qwen3-VL-8B-Instruct \
  --api_key_file .api_key \
  --base_url_retrieval http://192.168.180.190:8000/v1 \
  --base_url_qa         http://192.168.180.190:8000/v1 \
  --retrieval_prompt_file prompts/page_retrieval_prompt.txt \
  --qa_prompt_file      prompts/doc_qa_prompt.txt \
  --query_top_pages_file data/MMLongBench/query_top_pages/top_pages_k30_full.json \
  --max_tokens_retrieval 4096 --max_tokens_qa 2048 --image_dpi 150 \
  --max_iter 4 --max_pages 10 --max_page_retrieval 30 \
  --use_embedding_based_retrieval
```

### VGDA ablation

Same as SimpleDoc+ plus `--retrieval_temperature 0.0 --use_maxsim_scores` (add `--force_top5_maxsim` for the Full variant). Driver: `scripts/run_vgda_ablation.sh`.

### FB / CAAR

```bash
PYTHONPATH=. python pipeline/run_feedback_loop.py   # see pipeline file for full flag list
PYTHONPATH=. python pipeline/run_caar_chat.py       # alternative CAAR-only runner
```

### AAMR

```bash
bash scripts/preprocess_aamr.sh   # build visual + block/region indexes
bash scripts/run_aamr.sh
```

### GT Pages (upper bound, 8B / 27B)

```bash
PYTHONPATH=. python pipeline/run_gt_pages_8b.py        [--smoke_test]
PYTHONPATH=. python pipeline/run_gt_pages_27b.py       [--smoke_test]
PYTHONPATH=. python pipeline/run_gt_pages_8b_longdocurl.py
```

### Evaluation

```bash
PYTHONPATH=. python evaluation/evaluate_responses.py \
  --results_file   <results.json> \
  --ground_truth_file data/MMLongBench/samples.json \
  --output_file    <eval_output.jsonl> \
  --model deepseek-chat \
  --base_url "$EVAL_LLM_SERVER" \
  --api_key_file .deepseek_api_key \
  --max_tokens 512 --n_jobs 8 --add_notanswerable
```

## Datasets

The `data/` directory is intentionally not part of this repository. Please obtain the benchmarks directly from their original sources:

- **MMLongBench** — used for the main MMLongBench results (1073 samples). MMLongBench's `evidence_pages` are 1-indexed.
- **LongDocURL** — 2325 samples. `evidence_pages` are **0-indexed**; add `+1` before PDF rendering.
- **PaperTab / FetaTab** — table-heavy subsets.

Pre-computed artifacts (page summaries, ColQwen embeddings, query→top-pages cache) are also not shipped; regenerate them via `preprocess/` once the datasets are in place.

## Citation

If you use this repository, please cite both this work and the SimpleDoc baseline it builds on.

```bibtex
@article{jain2024simpledoc,
  title={SimpleDoc: Multi-Modal Document Understanding with Dual-Cue Page Retrieval and Iterative Refinement},
  author={Jain, Chelsi and Wu, Yiran and Zeng, Yifan and Liu, Jiale and Dai, Shengyu and Shao, Zhenwen and Wu, Qingyun and Wang, Huazheng},
  journal={arXiv preprint arXiv:2506.14035},
  year={2024}
}
```

## License

This project inherits the upstream SimpleDoc license for baseline code; new modules added by this repository are released under the MIT License.
