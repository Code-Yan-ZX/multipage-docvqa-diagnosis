"""
Generate automated MEGR comparison report in Markdown.

Compares MEGR against existing baselines (SimpleDoc, SimpleDoc+, Feedback Loop)
and produces a report with:
1. Metric comparison table
2. Success case examples
3. Failure case examples
4. MEGR rewrite query examples
5. Retrieval page change examples
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def parse_args():
    p = argparse.ArgumentParser(description="Generate MEGR comparison report")
    p.add_argument("--megr_results", default="outputs/megr/results.json")
    p.add_argument("--megr_eval", default="outputs/megr/eval_output.jsonl")
    p.add_argument("--fb_results", default="outputs/feedback_loop/results.json")
    p.add_argument("--fb_eval", default="outputs/feedback_loop/eval_output.jsonl")
    p.add_argument("--simpledoc_plus_results", default="outputs/simpledoc_plus/results.json")
    p.add_argument("--simpledoc_plus_eval", default="outputs/simpledoc_plus/eval_output.jsonl")
    p.add_argument("--simpledoc_results", default="outputs/simpledoc_original/results.json")
    p.add_argument("--simpledoc_eval", default="outputs/simpledoc_original/eval_output.jsonl")
    p.add_argument("--output_report", default="outputs/megr/report.md")
    p.add_argument("--n_samples", type=int, default=50,
                   help="Number of samples to show in examples")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_json(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: str) -> list[dict] | None:
    if not os.path.exists(path):
        return None
    results = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                results.append(json.loads(line))
    return results


def compute_metrics(eval_data: list[dict] | None) -> dict:
    """Compute accuracy and EM from evaluation data."""
    if not eval_data:
        return {"accuracy": 0.0, "em": 0.0, "n_evaluated": 0, "n_correct": 0}

    scores = [item.get("score", 0) for item in eval_data]
    n = len(scores)
    n_correct = sum(1 for s in scores if s >= 1.0)
    accuracy = n_correct / n * 100 if n > 0 else 0.0
    em = sum(1 for s in scores if s == 1.0) / n * 100 if n > 0 else 0.0
    return {
        "accuracy": round(accuracy, 2),
        "em": round(em, 2),
        "n_evaluated": n,
        "n_correct": n_correct,
    }


def analyze_retry_stats(results: list[dict] | None) -> dict:
    """Compute retry statistics from results data."""
    if not results:
        return {"n_total": 0, "loop_triggered": 0, "n_retry_success": 0}

    n_total = len(results)
    loop_triggered = sum(1 for r in results if r.get("loop_triggered"))
    multi_round = sum(1 for r in results if r.get("total_rounds", 1) > 1)

    # A retry is "successful" if a later round's answer was chosen as best
    n_retry_success = sum(
        1 for r in results
        if r.get("loop_triggered") and r.get("best_round", 1) > 1
    )

    return {
        "n_total": n_total,
        "loop_triggered": loop_triggered,
        "multi_round": multi_round,
        "n_retry_success": n_retry_success,
        "retry_success_rate": round(
            n_retry_success / loop_triggered * 100, 2
        ) if loop_triggered > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def generate_report(args):
    # Load data
    megr_results = load_json(args.megr_results)
    megr_eval = load_jsonl(args.megr_eval)

    fb_results = load_json(args.fb_results)
    fb_eval = load_jsonl(args.fb_eval)

    sd_plus_results = load_json(args.simpledoc_plus_results)
    sd_plus_eval = load_jsonl(args.simpledoc_plus_eval)

    sd_results = load_json(args.simpledoc_results)
    sd_eval = load_jsonl(args.simpledoc_eval)

    # Compute metrics
    metrics = {
        "MEGR": compute_metrics(megr_eval),
        "Feedback Loop": compute_metrics(fb_eval),
        "SimpleDoc+": compute_metrics(sd_plus_eval),
        "SimpleDoc": compute_metrics(sd_eval),
    }

    retry_stats = {
        "MEGR": analyze_retry_stats(megr_results),
        "Feedback Loop": analyze_retry_stats(fb_results),
    }

    lines: list[str] = []
    w = lines.append

    w("# MEGR (Missing-Evidence Guided Retrieval) Experiment Report")
    w("")
    w(f"*Auto-generated comparison report — {args.n_samples} samples*")
    w("")

    # ---- Section 1: Metric Comparison ----
    w("## 1. Metric Comparison")
    w("")
    w("| Method | Accuracy | EM | Evaluated | Correct |")
    w("|--------|----------|-----|-----------|---------|")
    for name, m in metrics.items():
        w(f"| {name} | {m['accuracy']:.2f}% | {m['em']:.2f}% | {m['n_evaluated']} | {m['n_correct']} |")
    w("")

    # ---- Section 2: Retry Statistics ----
    w("## 2. Retry Statistics")
    w("")
    w("| Method | Total | Loop Triggered | Multi-Round | Retry Success | Success Rate |")
    w("|--------|-------|----------------|-------------|---------------|-------------|")
    for name, rs in retry_stats.items():
        if rs["n_total"] > 0:
            w(f"| {name} | {rs['n_total']} | {rs['loop_triggered']} | "
              f"{rs['multi_round']} | {rs['n_retry_success']} | {rs['retry_success_rate']:.1f}% |")
    w("")

    # ---- Section 3: MEGR Detailed Analysis ----
    w("## 3. MEGR Detailed Analysis")
    w("")

    # Collect MEGR-specific artifacts
    rewrite_examples = []
    page_change_examples = []
    success_cases = []
    failure_cases = []

    if megr_results and megr_eval:
        # Build eval lookup
        eval_lookup = {}
        if megr_eval:
            for item in megr_eval:
                key = (item.get("doc_id", ""), item.get("question", ""))
                eval_lookup[key] = item

        for r in megr_results:
            doc_id = r.get("input", {}).get("doc_id", "")
            question = r.get("input", {}).get("question", "")
            key = (doc_id, question)
            eval_info = eval_lookup.get(key, {})
            score = eval_info.get("score", -1)
            is_correct = score >= 1.0

            # Collect rewrite query examples
            for rd in r.get("rounds", []):
                sub_queries = rd.get("sub_queries", [])
                megr_queries = rd.get("megr_queries", [])
                if megr_queries:
                    rewrite_examples.append({
                        "question": question[:120],
                        "round": rd["round"],
                        "queries": megr_queries,
                    })
                elif sub_queries and rd["round"] > 1:
                    rewrite_examples.append({
                        "question": question[:120],
                        "round": rd["round"],
                        "queries": sub_queries,
                    })

            # Page change examples (R1 vs later rounds)
            r1_pages = None
            later_pages = None
            for rd in r.get("rounds", []):
                if rd["round"] == 1:
                    r1_pages = rd.get("pages", [])
                elif rd["round"] == r.get("best_round", 1):
                    later_pages = rd.get("pages", [])

            if r1_pages and later_pages and later_pages != r1_pages:
                page_change_examples.append({
                    "question": question[:120],
                    "r1_pages": r1_pages[:10],
                    "later_pages": later_pages[:10],
                    "best_round": r.get("best_round", 1),
                })

            # Success/failure cases
            case = {
                "doc_id": doc_id[:60],
                "question": question[:150],
                "final_answer": (r.get("final_answer", "") or "")[:150],
                "ground_truth": eval_info.get("ground_truth", "")[:150],
                "best_round": r.get("best_round", 1),
                "total_rounds": r.get("total_rounds", 1),
            }
            if is_correct:
                success_cases.append(case)
            else:
                failure_cases.append(case)

    # --- Rewrite query examples ---
    w("### 3.1 MEGR Query Rewrite Examples")
    w("")
    n_show = min(5, len(rewrite_examples))
    for ex in rewrite_examples[:n_show]:
        w(f"**Q:** {ex['question']}")
        w(f"*Round {ex['round']} queries:*")
        for q in ex['queries']:
            w(f"- `{q}`")
        w("")
    if len(rewrite_examples) > n_show:
        w(f"*... and {len(rewrite_examples) - n_show} more rewrite examples*")
        w("")

    # --- Page change examples ---
    w("### 3.2 Retrieval Page Changes")
    w("")
    n_show = min(5, len(page_change_examples))
    for ex in page_change_examples[:n_show]:
        w(f"**Q:** {ex['question']}")
        w(f"- R1 pages: {ex['r1_pages']}")
        w(f"- R{ex['best_round']} pages: {ex['later_pages']}")
        w("")
    if len(page_change_examples) > n_show:
        w(f"*... and {len(page_change_examples) - n_show} more page change examples*")
        w("")

    # ---- Section 4: Success Cases ----
    w("## 4. MEGR Success Cases")
    w("")
    n_show = min(5, len(success_cases))
    for case in success_cases[:n_show]:
        w(f"**Doc:** `{case['doc_id']}`")
        w(f"**Q:** {case['question']}")
        w(f"**Answer:** {case['final_answer']}")
        w(f"**GT:** {case['ground_truth']}")
        w(f"**Rounds:** {case['total_rounds']} (best: R{case['best_round']})")
        w("")

    # ---- Section 5: Failure Cases ----
    w("## 5. MEGR Failure Cases")
    w("")
    n_show = min(5, len(failure_cases))
    for case in failure_cases[:n_show]:
        w(f"**Doc:** `{case['doc_id']}`")
        w(f"**Q:** {case['question']}")
        w(f"**Answer:** {case['final_answer']}")
        w(f"**GT:** {case['ground_truth']}")
        w(f"**Rounds:** {case['total_rounds']} (best: R{case['best_round']})")
        w("")

    # ---- Section 6: Summary ----
    w("## 6. Summary")
    w("")
    megr_acc = metrics["MEGR"]["accuracy"]
    fb_acc = metrics.get("Feedback Loop", {}).get("accuracy", 0.0)
    sd_plus_acc = metrics.get("SimpleDoc+", {}).get("accuracy", 0.0)
    sd_acc = metrics.get("SimpleDoc", {}).get("accuracy", 0.0)

    w(f"- **MEGR** accuracy: {megr_acc:.2f}%")
    if fb_acc > 0:
        delta = megr_acc - fb_acc
        w(f"- vs Feedback Loop: {fb_acc:.2f}% (Δ = {delta:+.2f}%)")
    if sd_plus_acc > 0:
        delta = megr_acc - sd_plus_acc
        w(f"- vs SimpleDoc+: {sd_plus_acc:.2f}% (Δ = {delta:+.2f}%)")
    if sd_acc > 0:
        delta = megr_acc - sd_acc
        w(f"- vs SimpleDoc: {sd_acc:.2f}% (Δ = {delta:+.2f}%)")

    megr_rs = retry_stats.get("MEGR", {})
    fb_rs = retry_stats.get("Feedback Loop", {})
    if megr_rs.get("n_total", 0) > 0:
        w(f"- MEGR retry success rate: {megr_rs.get('retry_success_rate', 0.0):.1f}%")
    if fb_rs.get("n_total", 0) > 0:
        w(f"- FB retry success rate: {fb_rs.get('retry_success_rate', 0.0):.1f}%")
    w("")

    # Objective verification
    w("### 6.1 Hypothesis Verification")
    w("")
    w("**Hypothesis:** Utilizing missing evidence information to guide retrieval (MEGR) "
      "is more effective than the original Feedback Loop.")
    w("")
    if megr_acc > fb_acc:
        w(f"- **Result:** MEGR ({megr_acc:.2f}%) outperforms Feedback Loop ({fb_acc:.2f}%) "
          f"by {megr_acc - fb_acc:.2f} percentage points — hypothesis **SUPPORTED**.")
    elif megr_acc < fb_acc:
        w(f"- **Result:** MEGR ({megr_acc:.2f}%) underperforms Feedback Loop ({fb_acc:.2f}%) "
          f"by {fb_acc - megr_acc:.2f} percentage points — hypothesis **NOT SUPPORTED**.")
    else:
        w(f"- **Result:** MEGR ({megr_acc:.2f}%) ties with Feedback Loop ({fb_acc:.2f}%) "
          f"— no significant difference.")
    w("")

    # Write report
    os.makedirs(os.path.dirname(args.output_report), exist_ok=True)
    report_text = "\n".join(lines)
    with open(args.output_report, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(f"Report written to {args.output_report}")
    print(report_text)


if __name__ == "__main__":
    generate_report(parse_args())
