"""
CAAR evaluation: compare R1 vs CAAR answers against ground truth.

Reads results.json from run_caar_chat.py, evaluates both R1 and CAAR answers,
and produces a comparison report.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def main():
    p = argparse.ArgumentParser(description="Evaluate CAAR two-round results")
    p.add_argument("--results_file", required=True)
    p.add_argument("--ground_truth_file", default="data/MMLongBench/samples.json")
    p.add_argument("--output_file", default=None,
                   help="If given, write per-sample eval JSONL")
    args = p.parse_args()

    with open(args.results_file, "r", encoding="utf-8") as f:
        results = json.load(f)

    with open(args.ground_truth_file, "r", encoding="utf-8") as f:
        gt_samples = json.load(f)

    # Build GT lookup
    gt_lookup = {}
    for s in gt_samples:
        gt_lookup[(s["doc_id"], s["question"])] = s

    # Evaluate
    r1_correct = 0
    caar_correct = 0
    caar_triggered_count = 0
    caar_improved = 0
    caar_degraded = 0
    total = 0

    eval_rows = []

    for r in results:
        inp = r.get("input", {})
        doc_id = inp.get("doc_id", "")
        question = inp.get("question", "")
        gt = gt_lookup.get((doc_id, question))
        if gt is None:
            continue

        total += 1
        r1_answer = r.get("r1_answer", "") or ""
        caar_answer = r.get("caar_answer", "") or ""
        triggered = bool(r.get("caar_triggered", False))

        if triggered:
            caar_triggered_count += 1

        # Simple exact-contains evaluation (placeholder — full eval uses LLM)
        gt_answer = str(gt.get("answer", "")).lower().strip()
        # Handle list-type answers (e.g. query_update)
        if isinstance(r1_answer, (list, tuple)):
            r1_answer = "; ".join(str(x) for x in r1_answer)
        r1_answer = str(r1_answer or "")
        if isinstance(caar_answer, (list, tuple)):
            caar_answer = "; ".join(str(x) for x in caar_answer)
        caar_answer = str(caar_answer or "")
        r1_hit = gt_answer in r1_answer.lower() if gt_answer else False
        caar_hit = gt_answer in caar_answer.lower() if gt_answer and caar_answer else (r1_hit if not triggered else False)

        if r1_hit:
            r1_correct += 1
        if caar_hit:
            caar_correct += 1
        if triggered:
            if caar_hit and not r1_hit:
                caar_improved += 1
            elif r1_hit and not caar_hit:
                caar_degraded += 1

        eval_rows.append({
            "doc_id": doc_id,
            "question": question[:120],
            "triggered": triggered,
            "r1_answer": r1_answer[:200],
            "caar_answer": caar_answer[:200],
            "r1_hit": r1_hit,
            "caar_hit": caar_hit,
            "missing_clues": r.get("missing_clues", [])[:3],
            "sub_queries": r.get("sub_queries", []),
        })

    # Report
    print(f"\n{'='*60}")
    print(f"CAAR Evaluation — {total} samples")
    print(f"{'='*60}")
    print(f"R1 accuracy:        {r1_correct}/{total} = {r1_correct/total*100:.2f}%")
    print(f"CAAR accuracy:      {caar_correct}/{total} = {caar_correct/total*100:.2f}%")
    print(f"Delta:              {caar_correct - r1_correct:+d} samples")
    print(f"{'='*60}")
    print(f"CAAR triggered:     {caar_triggered_count}/{total} ({caar_triggered_count/total*100:.1f}%)")
    print(f"  Improved:         {caar_improved}")
    print(f"  Degraded:         {caar_degraded}")
    print(f"  No change:        {caar_triggered_count - caar_improved - caar_degraded}")
    print(f"{'='*60}")

    if args.output_file:
        with open(args.output_file, "w", encoding="utf-8") as f:
            for row in eval_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Per-sample eval written to {args.output_file}")


if __name__ == "__main__":
    main()
