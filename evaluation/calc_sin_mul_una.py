#!/usr/bin/env python3
import argparse
import json
import statistics


def parse_args():
    parser = argparse.ArgumentParser(description="Calculate SIN/MUL/UNA accuracy from eval JSONL")
    parser.add_argument(
        "--eval_results_file",
        type=str,
        required=True,
        help="Path to evaluation JSONL file from evaluation/evaluate_responses.py",
    )
    return parser.parse_args()


def mean_pct(values):
    if not values:
        return 0.0
    return statistics.mean(values) * 100.0


def main():
    args = parse_args()
    rows = []
    with open(args.eval_results_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    sin_scores = []
    mul_scores = []
    una_scores = []
    other_scores = []

    for r in rows:
        score = r.get("score", 0)
        if not isinstance(score, (int, float)):
            continue

        is_una = bool(r.get("is_notanswerable_gt", False)) or str(r.get("ground_truth", "")) == "Not answerable"
        pages = r.get("evidence_pages", [])
        if not isinstance(pages, list):
            pages = []

        if is_una:
            una_scores.append(score)
        else:
            if len(pages) == 1:
                sin_scores.append(score)
            elif len(pages) >= 2:
                mul_scores.append(score)
            else:
                other_scores.append(score)

    overall_scores = [r.get("score", 0) for r in rows if isinstance(r.get("score", 0), (int, float))]

    print("=== SIN/MUL/UNA ACC ===")
    print(f"SIN ACC: {mean_pct(sin_scores):.2f}% (n={len(sin_scores)})")
    print(f"MUL ACC: {mean_pct(mul_scores):.2f}% (n={len(mul_scores)})")
    print(f"UNA ACC: {mean_pct(una_scores):.2f}% (n={len(una_scores)})")
    if other_scores:
        print(f"OTHER ACC (answerable & no_pages): {mean_pct(other_scores):.2f}% (n={len(other_scores)})")
    print(f"OVERALL ACC: {mean_pct(overall_scores):.2f}% (n={len(overall_scores)})")


if __name__ == "__main__":
    main()

