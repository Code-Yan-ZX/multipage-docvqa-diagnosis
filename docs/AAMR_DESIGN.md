# AAMR Design (Answerability-aware Multi-granular Retrieval)

## Goal
AAMR extends the existing SimpleDoc workflow without modifying legacy entrypoints. It introduces:
- Visual-native late-interaction retrieval (ColQwen2.5)
- Structure-aware block/region retrieval with routing
- Independent evidence sufficiency verifier
- Calibrated abstention policy

## Retrieval Stack
1. **Visual retrieval** (`aamr/retrieval/visual_late_interaction.py`):
   - Query embedding + page-image embeddings (late interaction)
   - Produces `vision_scores`
2. **Text retrieval + hybrid rerank**:
   - Local TF-IDF/BM25 page scoring from summaries
   - Optional `zcjgpt3` rerank on top candidates
   - Produces `text_scores` and `document_summary`
3. **Fusion** (`aamr/retrieval/fusion.py`):
   - `final_score = alpha * vision + (1-alpha) * text`
4. **Structure graph retrieval** (`aamr/retrieval/graph_retriever.py`):
   - Parses page blocks into `title/body/table/figure_caption`
   - Builds page↔block↔region graph
   - Routes question type to favor page-level or block-level evidence

## Verifier + Abstention
- `preprocess/aamr_prepare_verifier_data.py` builds weakly-supervised labels:
  - sufficient / insufficient / contradictory
- `aamr/verifier/train_verifier.py` trains LogisticRegression and saves artifacts
- `aamr/abstention/calibrate.py` fits temperature scaling
- `aamr/abstention/policy.py` decides abstention based on:
  - verifier class probabilities
  - calibrated score
  - margin
  - contradictory risk

## Outputs
- `outputs/aamr/indexes/*`: retrieval indexes
- `outputs/aamr/verifier/*`: training features, model, scaler, config, calibration
- `outputs/aamr/results.json`: final full-mode QA output
- `outputs/aamr/eval_results.jsonl`: full-mode evaluation
- `outputs/aamr/ablation_results.csv`: ablation comparison table
