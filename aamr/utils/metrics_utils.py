import ast
import csv
import json
from dataclasses import dataclass


@dataclass
class SplitMetrics:
    overall_acc_pct: float
    sin_acc_pct: float
    sin_n: int
    mul_acc_pct: float
    mul_n: int
    una_acc_pct: float
    una_n: int
    other_acc_pct: float
    other_n: int
    denominator_n: int
    correct_n: int


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def compute_split_metrics(eval_results_file: str) -> SplitMetrics:
    rows = []
    with open(eval_results_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    sin_scores = []
    mul_scores = []
    una_scores = []
    other_scores = []
    all_scores = []

    for r in rows:
        score = r.get("score", 0)
        if not isinstance(score, (int, float)):
            continue
        all_scores.append(float(score))
        gt = str(r.get("ground_truth", ""))
        is_una = bool(r.get("is_notanswerable_gt", False)) or gt == "Not answerable"
        pages = r.get("evidence_pages", [])
        if isinstance(pages, str):
            try:
                pages = ast.literal_eval(pages)
            except Exception:
                pages = []
        if not isinstance(pages, list):
            pages = []

        if is_una:
            una_scores.append(float(score))
        elif len(pages) == 1:
            sin_scores.append(float(score))
        elif len(pages) >= 2:
            mul_scores.append(float(score))
        else:
            other_scores.append(float(score))

    overall_acc = _mean(all_scores)
    correct_n = sum(1 for x in all_scores if x >= 0.5)
    return SplitMetrics(
        overall_acc_pct=round(overall_acc * 100, 2),
        sin_acc_pct=round(_mean(sin_scores) * 100, 2),
        sin_n=len(sin_scores),
        mul_acc_pct=round(_mean(mul_scores) * 100, 2),
        mul_n=len(mul_scores),
        una_acc_pct=round(_mean(una_scores) * 100, 2),
        una_n=len(una_scores),
        other_acc_pct=round(_mean(other_scores) * 100, 2),
        other_n=len(other_scores),
        denominator_n=len(all_scores),
        correct_n=correct_n,
    )


def append_ablation_row(csv_file: str, row: dict) -> None:
    fieldnames = [
        "experiment_id",
        "mode",
        "qa_results_file",
        "eval_results_file",
        "overall_acc_pct",
        "sin_acc_pct",
        "mul_acc_pct",
        "una_acc_pct",
        "other_acc_pct",
        "denominator_n",
        "correct_n",
        "notes",
    ]
    exists = False
    try:
        with open(csv_file, "r", encoding="utf-8"):
            exists = True
    except FileNotFoundError:
        exists = False

    with open(csv_file, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})
