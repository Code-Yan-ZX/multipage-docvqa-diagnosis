#!/usr/bin/env python3
"""
Comprehensive error analysis across 4 SimpleDoc experiments:
1. GT Pages (upper bound) - uses golden evidence pages, no retrieval
2. SimpleDoc+ (best method) - max_iter=4 with retry logic
3. Feedback Loop (FB) - multi-round retrieval+verification+QA
4. SimpleDoc Original (baseline) - max_iter=3, no retry

Key methodology:
- For retrieval methods, we cross-reference with GT Pages to determine
  if an error is due to retrieval failure vs. VLM limitation.
  If GT Pages got it right, the VLM CAN answer the question with correct pages,
  so a retrieval method's failure is likely a retrieval issue.
"""

import json
import os
import re
import sys
from collections import defaultdict, Counter

# ─── Config ────────────────────────────────────────────────────────────────

EXPERIMENTS = {
    "GT Pages (66.08%)": "outputs/qwen3vl8b_gtpages/eval_full_20250608_v2.jsonl",
    "SimpleDoc+ (59.93%)": "outputs/simpledoc_chat/eval_full.jsonl",
    "Feedback Loop (57.60%)": "outputs/feedback_loop/eval_full.jsonl",
    "SimpleDoc Orig (57.04%)": "outputs/simpledoc_original/eval_full.jsonl",
}

OUTPUT_FILE = "outputs/error_analysis/error_analysis_report.md"
DATA_DIR = "outputs/error_analysis"

# Domain mapping for doc_ids
DOC_DOMAINS = {}

# Will hold GT Pages results for cross-referencing
GT_PAGES_RESULTS = {}  # key -> score

# ─── Load data ─────────────────────────────────────────────────────────────

def load_eval_file(filepath):
    """Load a .jsonl eval file, return list of dicts."""
    samples = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                samples.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return samples


def load_samples_file(filepath="data/MMLongBench/samples.json"):
    """Load the main samples.json to get doc_id -> domain mapping."""
    global DOC_DOMAINS
    with open(filepath) as f:
        data = json.load(f)
    for sample in data:
        doc_id = sample.get("doc_id", "")
        domain = sample.get("doc_type", sample.get("domain", sample.get("category", "Unknown")))
        DOC_DOMAINS[doc_id] = domain
    return data


# ─── Utility functions ─────────────────────────────────────────────────────

def make_key(sample):
    """Create a unique key for matching samples across experiments."""
    doc_id = sample.get("doc_id", "")
    question = sample.get("question", "")
    return f"{doc_id}|{question}"


def load_gt_reference():
    """Load GT Pages results as reference for cross-referencing."""
    global GT_PAGES_RESULTS
    gt_file = EXPERIMENTS["GT Pages (66.08%)"]
    gt_samples = load_eval_file(gt_file)
    for s in gt_samples:
        key = make_key(s)
        GT_PAGES_RESULTS[key] = s.get("score", 0)
    print(f"  Loaded {len(GT_PAGES_RESULTS)} GT reference entries")
    return GT_PAGES_RESULTS


def looks_like_not_answerable(text):
    """Check if a predicted answer appears to say 'not answerable'."""
    if not text:
        return False
    text_lower = str(text).strip().lower()

    # Short exact matches
    short_patterns = [
        r"^(not answerable|unanswerable|n/a|unknown|cannot be determined)$",
        r"^(the question is not answerable|this question is not answerable)",
    ]
    for pat in short_patterns:
        if re.search(pat, text_lower):
            return True

    # For longer texts, check first sentence
    first_sentence = text_lower.split('.')[0]
    na_phrases = [
        r"not\s+answerable",
        r"cannot\s+(be\s+)?(answer|determin)",
        r"not\s+possible\s+to\s+(determine|answer|say)",
        r"unable\s+to\s+(determine|answer|find)",
        r"does\s+not\s+(contain|provide|specify|mention|include|state)\s+(the\s+)?(answer|information|data)",
        r"no\s+(relevant\s+)?information\s+(is\s+)?(available|provided|found|given)",
        r"question\s+cannot\s+be\s+answered",
    ]
    for pat in na_phrases:
        if re.search(pat, first_sentence):
            return True

    return False


def normalize_answer(text):
    """Normalize text for comparison."""
    if not text:
        return ""
    return str(text).strip().lower()


def answers_close(pred, gt):
    """Check if prediction and GT are semantically close (near miss)."""
    if not pred or not gt:
        return False
    p = normalize_answer(pred)
    g = normalize_answer(gt)

    if p == g:
        return True

    # GT embedded in prediction or vice versa (handles many MMLongBench cases)
    if g in p or p in g:
        return True

    # Handle numeric near-misses
    p_nums = re.findall(r'\d+\.?\d*', p)
    g_nums = re.findall(r'\d+\.?\d*', g)
    if p_nums and g_nums and set(p_nums) == set(g_nums):
        return True

    # Handle percentage equivalence
    if ('%' in p or 'percent' in p) and ('%' in g or 'percent' in g):
        p_nums = re.findall(r'\d+\.?\d*', p)
        g_nums = re.findall(r'\d+\.?\d*', g)
        if p_nums and g_nums and set(p_nums) == set(g_nums):
            return True

    # GT key words all appear in prediction
    gt_words = set(g.split())
    p_words = set(p.split())
    if len(gt_words) <= 5 and gt_words.issubset(p_words):
        return True

    return False


def count_evidence_pages(evidence_pages):
    """Count evidence pages, handling various formats."""
    if evidence_pages is None:
        return 0
    if isinstance(evidence_pages, list):
        return len([p for p in evidence_pages if p is not None])
    if isinstance(evidence_pages, (int, float)):
        return 1
    return 0


# ─── Error categorization (IMPROVED with GT cross-reference) ───────────────

def categorize_error_gt_pages(sample):
    """
    For GT Pages: ALL errors are VLM-related (golden pages are correct by definition).
    Categories:
    - NOT_ANSWERABLE_MISS: GT is "Not answerable" but VLM gave an answer
    - NOT_ANSWERABLE_FALSE_NEG: GT has answer but VLM said not answerable
    - NEAR_MISS: Close but not exact
    - VLM_HALLUCINATION: VLM gave wrong answer despite having correct pages
    - EMPTY/ERROR: Empty or error response
    """
    predicted = sample.get("predicted_answer", "")
    ground_truth = sample.get("ground_truth", "")
    is_na_gt = sample.get("is_notanswerable_gt", False)
    error = sample.get("error", None)

    # 1. EMPTY/ERROR
    if error or not predicted or predicted == "" or predicted is None:
        return "EMPTY/ERROR"

    # 2. NOT_ANSWERABLE_MISS: GT is NA, VLM answered
    if is_na_gt:
        return "NOT_ANSWERABLE_MISS"

    # 3. NOT_ANSWERABLE_FALSE_NEG: GT is NOT NA, VLM said NA
    if looks_like_not_answerable(predicted):
        return "NOT_ANSWERABLE_FALSE_NEG"

    # 4. NEAR_MISS
    if answers_close(predicted, ground_truth):
        return "NEAR_MISS"

    # 5. Default: VLM hallucination (had right pages, gave wrong answer)
    return "VLM_HALLUCINATION"


def categorize_error_retrieval_method(sample):
    """
    For retrieval-based methods (SD+, FB, SD Orig):
    Cross-reference with GT Pages to determine if error is retrieval or VLM.

    Categories:
    - RETRIEVAL_FAILURE: GT Pages got it right, so VLM CAN answer; this method's
      failure is due to bad retrieval.
    - VLM_HALLUCINATION: GT Pages also got it wrong, so this is a hard VLM case.
    - NOT_ANSWERABLE_MISS: GT is "Not answerable" but model gave an answer
    - NOT_ANSWERABLE_FALSE_NEG: GT is NOT "Not answerable" but model said not answerable
    - NEAR_MISS: Answer is close but not exact
    - EMPTY/ERROR: Model returned empty or errored
    """
    predicted = sample.get("predicted_answer", "")
    ground_truth = sample.get("ground_truth", "")
    is_na_gt = sample.get("is_notanswerable_gt", False)
    error = sample.get("error", None)
    key = make_key(sample)

    # 1. EMPTY/ERROR
    if error or not predicted or predicted == "" or predicted is None:
        return "EMPTY/ERROR"

    # 2. NOT_ANSWERABLE_MISS: GT is NA, model answered
    if is_na_gt:
        return "NOT_ANSWERABLE_MISS"

    # 3. NOT_ANSWERABLE_FALSE_NEG: GT is NOT NA, model said NA
    if looks_like_not_answerable(predicted):
        return "NOT_ANSWERABLE_FALSE_NEG"

    # 4. NEAR_MISS
    if answers_close(predicted, ground_truth):
        return "NEAR_MISS"

    # 5. Cross-reference with GT Pages
    gt_score = GT_PAGES_RESULTS.get(key, -1)
    if gt_score == 1:
        # GT Pages succeeded -> VLM can answer with correct pages
        # This method failed -> likely bad retrieval
        return "RETRIEVAL_FAILURE"
    elif gt_score == 0:
        # GT Pages also failed -> this is a hard VLM case
        # Even with perfect retrieval, VLM can't answer correctly
        return "VLM_HALLUCINATION"
    else:
        # GT result not found (should not happen with full dataset)
        # Fall back to heuristics
        return "VLM_HALLUCINATION"


# ─── Analysis ──────────────────────────────────────────────────────────────

def analyze_experiment(name, filepath, is_gt=False):
    """Full analysis of one experiment."""
    samples = load_eval_file(filepath)
    total = len(samples)
    correct = sum(1 for s in samples if s.get("score") == 1)
    wrong = sum(1 for s in samples if s.get("score") == 0)
    accuracy = correct / total * 100 if total > 0 else 0
    na_gt_count = sum(1 for s in samples if s.get("is_notanswerable_gt", False))

    # Categorize errors
    error_categories = Counter()
    wrong_samples = []
    domain_error_count = defaultdict(Counter)

    categorize_fn = categorize_error_gt_pages if is_gt else categorize_error_retrieval_method

    for s in samples:
        if s.get("score") != 1:
            cat = categorize_fn(s)
            error_categories[cat] += 1
            s_copy = dict(s)
            s_copy["_error_category"] = cat
            wrong_samples.append(s_copy)

            doc_id = s.get("doc_id", "")
            domain = DOC_DOMAINS.get(doc_id, "Unknown")
            domain_error_count[domain][cat] += 1

    # Domain accuracy
    domains_correct = defaultdict(lambda: {"correct": 0, "total": 0})
    for s in samples:
        doc_id = s.get("doc_id", "")
        domain = DOC_DOMAINS.get(doc_id, "Unknown")
        domains_correct[domain]["total"] += 1
        if s.get("score") == 1:
            domains_correct[domain]["correct"] += 1

    # Evidence page analysis for wrong samples
    avg_evidence_pages = 0
    if wrong_samples:
        avg_evidence_pages = sum(count_evidence_pages(s.get("evidence_pages", []))
                                 for s in wrong_samples) / len(wrong_samples)

    # Build key-indexed lookup
    samples_by_key = {}
    for s in samples:
        samples_by_key[make_key(s)] = s

    return {
        "name": name,
        "total": total,
        "correct": correct,
        "wrong": wrong,
        "accuracy": accuracy,
        "na_gt_count": na_gt_count,
        "error_categories": error_categories,
        "wrong_samples": wrong_samples,
        "domains_correct": dict(domains_correct),
        "domain_errors": dict(domain_error_count),
        "avg_evidence_pages_wrong": avg_evidence_pages,
        "samples_by_key": samples_by_key,
    }


# ─── Cross-experiment comparison ──────────────────────────────────────────

def compare_experiments(results_dict):
    """Cross-experiment comparison: align all experiments by question key."""
    all_keys = set()
    for exp_name, res in results_dict.items():
        for key in res["samples_by_key"]:
            all_keys.add(key)

    comparison_data = []
    for key in all_keys:
        row = {"key": key}
        for exp_name, res in results_dict.items():
            sample = res["samples_by_key"].get(key)
            if sample:
                row[f"{exp_name}_score"] = sample.get("score", -1)
                row[f"{exp_name}_predicted"] = sample.get("predicted_answer", "")
                row[f"{exp_name}_gt"] = sample.get("ground_truth", "")
                row[f"{exp_name}_category"] = sample.get("_error_category", "N/A")
                row["question"] = sample.get("question", "")
                row["doc_id"] = sample.get("doc_id", "")
                row["evidence_pages"] = sample.get("evidence_pages", [])
                row["evidence_sources"] = sample.get("evidence_sources", [])
                row["is_notanswerable_gt"] = sample.get("is_notanswerable_gt", False)
        comparison_data.append(row)

    return comparison_data


# ─── Report generation ─────────────────────────────────────────────────────

def generate_text_bar(value, max_width=25):
    """Generate a text-based bar chart."""
    filled = int(value * max_width / 100)
    return "█" * filled + "░" * (max_width - filled)


def generate_report(results_dict, comparison_data):
    """Generate the full markdown report."""
    lines = []

    lines.append("# SimpleDoc Error Analysis Report")
    lines.append("")
    lines.append("**Date:** 2026-06-11  ")
    lines.append("**Dataset:** MMLongBench (1073 samples, 221 Not-Answerable in GT)  ")
    lines.append("**Models:** Qwen3-VL-8B-Instruct (VLM) | DeepSeek-Chat (Evaluation) | ColQwen2.5-v0.2 (Embedding)  ")
    lines.append("")

    # ── Overview ──────────────────────────────────────────────────────
    lines.append("## 1. Overview: Accuracy per Method")
    lines.append("")

    headers = ["Experiment", "Samples", "Correct", "Wrong", "Accuracy", "vs GT Pages"]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")

    gt_acc = results_dict["GT Pages (66.08%)"]["accuracy"]

    for name in ["GT Pages (66.08%)", "SimpleDoc+ (59.93%)",
                 "Feedback Loop (57.60%)", "SimpleDoc Orig (57.04%)"]:
        res = results_dict[name]
        acc = res['accuracy']
        bar = generate_text_bar(acc, 20)
        delta = acc - gt_acc
        delta_str = f"---" if "GT" in name else f"{delta:+.2f}pp"
        lines.append(
            f"| {name} | {res['total']} | {res['correct']} | {res['wrong']} | {acc:.2f}% `{bar}` | {delta_str} |"
        )

    lines.append("")
    lines.append("**Key metrics:**")
    lines.append(f"- **Retrieval gap** (GT Pages -> SD+): {gt_acc - results_dict['SimpleDoc+ (59.93%)']['accuracy']:.2f}pp -- questions where better retrieval could help")
    lines.append(f"- **Retry boost** (SD Orig -> SD+): +{results_dict['SimpleDoc+ (59.93%)']['accuracy'] - results_dict['SimpleDoc Orig (57.04%)']['accuracy']:.2f}pp -- improvement from retry logic")
    lines.append(f"- **FB delta** (SD Orig -> FB): {results_dict['Feedback Loop (57.60%)']['accuracy'] - results_dict['SimpleDoc Orig (57.04%)']['accuracy']:+.2f}pp -- Feedback Loop vs baseline")
    lines.append(f"- **Hard questions** (GT Pages also fails): {results_dict['GT Pages (66.08%)']['wrong']} ({results_dict['GT Pages (66.08%)']['wrong']/1073*100:.1f}%) -- likely VLM capability limits")
    lines.append("")

    # ── Domain accuracy ────────────────────────────────────────────────
    lines.append("## 1.1 Accuracy by Domain")
    lines.append("")

    all_domains = set()
    for name, res in results_dict.items():
        for d in res["domains_correct"].keys():
            all_domains.add(d)
    all_domains = sorted(all_domains)

    headers_d = ["Domain"] + [name.split(" (")[0] for name in results_dict.keys()]
    lines.append("| " + " | ".join(headers_d) + " |")
    lines.append("|" + "|".join(["---"] * len(headers_d)) + "|")

    exp_names = list(results_dict.keys())
    for domain in all_domains:
        row = [domain]
        for name in exp_names:
            dd = results_dict[name]["domains_correct"].get(domain, {"correct": 0, "total": 0})
            if dd["total"] > 0:
                acc = dd["correct"] / dd["total"] * 100
                row.append(f"{acc:.1f}% ({dd['correct']}/{dd['total']})")
            else:
                row.append("-")
        lines.append("| " + " | ".join(row) + " |")

    lines.append("")

    # ── Per-method error breakdown ─────────────────────────────────────
    lines.append("## 2. Per-Method Error Category Breakdown")
    lines.append("")

    category_order = [
        "RETRIEVAL_FAILURE",
        "VLM_HALLUCINATION",
        "NOT_ANSWERABLE_MISS",
        "NOT_ANSWERABLE_FALSE_NEG",
        "NEAR_MISS",
        "EMPTY/ERROR",
    ]

    category_descriptions = {
        "RETRIEVAL_FAILURE": "GT Pages got this right, so VLM CAN answer; failure is due to wrong/missing pages",
        "VLM_HALLUCINATION": "GT Pages also failed; VLM cannot answer correctly even with perfect retrieval",
        "NOT_ANSWERABLE_MISS": "GT says 'Not answerable' but model gave a concrete answer (false positive)",
        "NOT_ANSWERABLE_FALSE_NEG": "GT has a concrete answer but model claimed 'not answerable' (false negative)",
        "NEAR_MISS": "Answer is semantically close but didn't match evaluation criteria exactly",
        "EMPTY/ERROR": "Model returned empty response or errored during generation",
    }

    for idx, name in enumerate(exp_names, 1):
        res = results_dict[name]
        lines.append(f"### 2.{idx} {name}")
        lines.append(f"**Wrong samples:** {res['wrong']} / {res['total']} ({res['wrong']/res['total']*100:.1f}%)")
        lines.append(f"**Avg evidence pages in wrong samples:** {res['avg_evidence_pages_wrong']:.1f}")
        lines.append("")

        lines.append("| Category | Count | % of Wrong | % of Total | Description |")
        lines.append("|----------|-------|-----------|-----------|-------------|")

        for cat in category_order:
            count = res["error_categories"].get(cat, 0)
            pct_wrong = count / res['wrong'] * 100 if res['wrong'] > 0 else 0
            pct_total = count / res['total'] * 100 if res['total'] > 0 else 0
            bar = generate_text_bar(pct_wrong, 15)
            lines.append(f"| {cat} | {count} | {pct_wrong:.1f}% `{bar}` | {pct_total:.1f}% | {category_descriptions.get(cat, '')} |")

        lines.append("")

        # Text pie chart
        lines.append("**Error distribution (text chart):**")
        lines.append("```")
        total_wrong = res['wrong']
        for cat in category_order:
            count = res["error_categories"].get(cat, 0)
            if count > 0:
                pct = count / total_wrong * 100 if total_wrong > 0 else 0
                bar = "=" * max(1, int(pct / 2))
                lines.append(f"  {cat:<30} {count:>4} ({pct:>5.1f}%) {bar}")
        lines.append("```")
        lines.append("")

    # ── NOT_ANSWERABLE analysis ────────────────────────────────────────
    lines.append("## 2.1 'Not Answerable' (NA) Analysis")
    lines.append("")

    headers_na = ["Method", "NA in GT", "NA correctly identified", "NA missed (gave answer)",
                  "False negatives (said NA wrongly)", "NA precision"]
    lines.append("| " + " | ".join(headers_na) + " |")
    lines.append("|" + "|".join(["---"] * len(headers_na)) + "|")

    for name in exp_names:
        res = results_dict[name]
        na_gt = res['na_gt_count']
        na_correct = sum(1 for s in res['samples_by_key'].values()
                        if s.get('is_notanswerable_gt') and s.get('score') == 1)
        na_missed = sum(1 for s in res['samples_by_key'].values()
                       if s.get('is_notanswerable_gt') and s.get('score') == 0)
        false_neg = res['error_categories'].get('NOT_ANSWERABLE_FALSE_NEG', 0)

        na_recall = na_correct / na_gt * 100 if na_gt > 0 else 0
        total_said_na = na_correct + false_neg
        na_precision = na_correct / total_said_na * 100 if total_said_na > 0 else 0

        lines.append(f"| {name} | {na_gt} | {na_correct} ({na_recall:.1f}%)" +
                    f" | {na_missed} ({na_missed/na_gt*100:.1f}% recall loss)" +
                    f" | {false_neg} | {na_precision:.1f}% |")

    lines.append("")

    # ── Cross-experiment comparison table ──────────────────────────────
    lines.append("## 3. Cross-Experiment Comparison: Interesting Wrong Cases")
    lines.append("")
    lines.append("The table below shows questions where methods produced different results.  ")
    lines.append("**Abbreviations:** GT=GT Pages, SD+=SimpleDoc+, FB=Feedback Loop, SDO=SimpleDoc Original.  ")
    lines.append("**Score legend:** 1=correct, 0=wrong.  ")
    lines.append("")

    # Find and categorize interesting cases
    interesting_cases = []
    for row in comparison_data:
        gt_score = row.get("GT Pages (66.08%)_score", -1)
        sdplus_score = row.get("SimpleDoc+ (59.93%)_score", -1)
        fb_score = row.get("Feedback Loop (57.60%)_score", -1)
        sdo_score = row.get("SimpleDoc Orig (57.04%)_score", -1)

        scores = [gt_score, sdplus_score, fb_score, sdo_score]
        valid_scores = [s for s in scores if s >= 0]

        if len(valid_scores) < 4:
            continue

        # Build score signature to classify
        sig = "".join(str(s) for s in scores)

        # Pattern categories
        if gt_score == 1 and (sdplus_score == 0 or fb_score == 0 or sdo_score == 0):
            interesting_cases.append(("Retrieval Gap", row))
        elif all(s == 0 for s in scores):
            interesting_cases.append(("All Failed (Hard)", row))
        elif gt_score == 0 and sum(1 for s in scores if s == 1) == 1:
            interesting_cases.append(("Unique Success", row))
        elif sdplus_score == 1 and fb_score == 0:
            interesting_cases.append(("SD+ beats FB", row))
        elif fb_score == 1 and sdplus_score == 0:
            interesting_cases.append(("FB beats SD+", row))

    # Group by pattern and select diverse set
    by_pattern = defaultdict(list)
    for pattern, row in interesting_cases:
        by_pattern[pattern].append(row)

    selected = []
    pattern_priority = ["Retrieval Gap", "All Failed (Hard)", "Unique Success", "SD+ beats FB", "FB beats SD+"]

    for pattern in pattern_priority:
        cases = by_pattern.get(pattern, [])
        # Deduplicate by question
        seen_q = set()
        unique_cases = []
        for c in cases:
            q = c.get("question", "")
            if q not in seen_q:
                seen_q.add(q)
                unique_cases.append(c)

        # Pick up to 8 per pattern, spread across the list
        n_available = len(unique_cases)
        n_pick = min(n_available, 8 if pattern == "Retrieval Gap" else 5)
        if n_pick > 0:
            step = max(1, n_available // n_pick)
            for i in range(0, n_available, step):
                if len(selected) >= 35:
                    break
                selected.append((pattern, unique_cases[i]))

    lines.append(f"**Showing {len(selected)} diverse cases across {len(by_pattern)} error patterns.**")
    lines.append("")

    # Score matrix
    lines.append("| # | Pattern | GT | SD+ | FB | SDO | Question (truncated) | GT Answer (trunc.) | Ground Truth |")
    lines.append("|---|---------|-----|-----|-----|-----|----------------------|-------------------|--------------|")

    for i, (pattern, row) in enumerate(selected[:35], 1):
        gt_sc = row.get("GT Pages (66.08%)_score", "?")
        sd_sc = row.get("SimpleDoc+ (59.93%)_score", "?")
        fb_sc = row.get("Feedback Loop (57.60%)_score", "?")
        sdo_sc = row.get("SimpleDoc Orig (57.04%)_score", "?")

        score_str = f"{gt_sc} | {sd_sc} | {fb_sc} | {sdo_sc}"

        question = str(row.get("question", ""))[:95]
        gt_pred = str(row.get("GT Pages (66.08%)_predicted", ""))[:55]
        ground_truth = str(row.get("GT Pages (66.08%)_gt", ""))[:55]

        # Escape pipes
        question = question.replace("|", "\\|").replace("\n", " ")
        gt_pred = gt_pred.replace("|", "\\|").replace("\n", " ")
        ground_truth = ground_truth.replace("|", "\\|").replace("\n", " ")

        lines.append(f"| {i} | {pattern} | {score_str} | {question} | {gt_pred} | {ground_truth} |")

    lines.append("")

    # ── Pattern summary ───────────────────────────────────────────────
    lines.append("## 3.1 Error Pattern Frequencies")
    lines.append("")

    pattern_counts = Counter()
    for pattern, _ in selected:
        pattern_counts[pattern] += 1

    for pattern in pattern_priority:
        total_in_pattern = len(by_pattern.get(pattern, []))
        if total_in_pattern > 0:
            lines.append(f"- **{pattern}**: {total_in_pattern} cases total ({pattern_counts.get(pattern, 0)} shown in table)")
    lines.append("")

    # ── Evidence page correlation ──────────────────────────────────────
    lines.append("## 4. Accuracy by Evidence Page Count")
    lines.append("")
    lines.append("How does the number of evidence pages affect accuracy?")
    lines.append("")

    for name in exp_names:
        res = results_dict[name]
        ep_correct = defaultdict(lambda: {"total": 0, "correct": 0})
        for s in res['samples_by_key'].values():
            ep_count = count_evidence_pages(s.get("evidence_pages", []))
            ep_correct[ep_count]["total"] += 1
            if s.get("score") == 1:
                ep_correct[ep_count]["correct"] += 1

        lines.append(f"### {name}")
        lines.append("")
        lines.append("| Evidence Pages | Total Samples | Correct | Accuracy |")
        lines.append("|----------------|---------------|---------|----------|")

        for ep in sorted(ep_correct.keys()):
            d = ep_correct[ep]
            acc = d["correct"] / d["total"] * 100 if d["total"] > 0 else 0
            bar = generate_text_bar(acc, 15)
            lines.append(f"| {ep} | {d['total']} | {d['correct']} | {acc:.1f}% `{bar}` |")

        lines.append("")

    # ── Retrieval vs VLM error breakdown ───────────────────────────────
    lines.append("## 5. Retrieval Failure vs. VLM Hallucination: Detailed Breakdown")
    lines.append("")
    lines.append("This section decomposes errors into two root causes:  ")
    lines.append("- **Retrieval failures**: GT Pages succeeded on this question, proving the VLM CAN answer it with correct pages. The retrieval pipeline failed to find the right pages.  ")
    lines.append("- **VLM Hallucination**: GT Pages also failed on this question. Even with perfect retrieval, the VLM cannot correctly answer. This is a VLM capability ceiling.  ")
    lines.append("")

    for name in exp_names:
        res = results_dict[name]
        rf = res['error_categories'].get('RETRIEVAL_FAILURE', 0)
        vh = res['error_categories'].get('VLM_HALLUCINATION', 0)
        nm = res['error_categories'].get('NEAR_MISS', 0)
        na_miss = res['error_categories'].get('NOT_ANSWERABLE_MISS', 0)
        na_fn = res['error_categories'].get('NOT_ANSWERABLE_FALSE_NEG', 0)
        emp = res['error_categories'].get('EMPTY/ERROR', 0)

        actual_errors = rf + vh + nm + na_miss + na_fn + emp - emp  # all except emp
        lines.append(f"### {name}")
        lines.append("")
        rf_pct = rf / res['wrong'] * 100 if res['wrong'] > 0 else 0
        vh_pct = vh / res['wrong'] * 100 if res['wrong'] > 0 else 0
        lines.append(f"- **Potentially fixable via better retrieval:** {rf} ({rf_pct:.1f}% of errors)")
        lines.append(f"- **VLM capability ceiling (hard cases):** {vh} ({vh_pct:.1f}% of errors)")
        lines.append(f"- **Near misses (eval sensitivity):** {nm}")
        lines.append(f"- **NA handling errors:** {na_miss + na_fn}")
        lines.append("")

    # ── Key findings ───────────────────────────────────────────────────
    lines.append("## 6. Key Findings and Optimization Opportunities")
    lines.append("")

    sdplus_res = results_dict["SimpleDoc+ (59.93%)"]
    sdo_res = results_dict["SimpleDoc Orig (57.04%)"]
    fb_res = results_dict["Feedback Loop (57.60%)"]
    gt_res = results_dict["GT Pages (66.08%)"]

    lines.append("### 6.1 Where Errors Come From (SimpleDoc+ breakdown)")
    lines.append("")
    total_err = sdplus_res['wrong']
    rf = sdplus_res['error_categories'].get('RETRIEVAL_FAILURE', 0)
    vh = sdplus_res['error_categories'].get('VLM_HALLUCINATION', 0)
    nm = sdplus_res['error_categories'].get('NEAR_MISS', 0)
    na_m = sdplus_res['error_categories'].get('NOT_ANSWERABLE_MISS', 0)
    na_fn = sdplus_res['error_categories'].get('NOT_ANSWERABLE_FALSE_NEG', 0)
    lines.append(f"Of {total_err} wrong answers from SimpleDoc+:  ")
    lines.append(f"1. **VLM Hallucinations: {vh} ({vh/total_err*100:.1f}%)** -- The single largest category. Even with golden evidence pages, the VLM gets these wrong. These are genuinely hard cases requiring better VLM reasoning, larger context windows, or better prompting. Represents the VLM capability ceiling.  ")
    lines.append(f"2. **Retrieval failures: {rf} ({rf/total_err*100:.1f}%)** -- The biggest *actionable* category. The VLM CAN answer these correctly (GT Pages proves it), but the retrieval pipeline failed. Improving retrieval quality would directly convert these to correct answers.  ")
    lines.append(f"3. **Near misses: {nm} ({nm/total_err*100:.1f}%)** -- Answers contain correct information but fail exact-match evaluation. Could be recovered with answer normalization or fuzzy scoring.  ")
    lines.append(f"4. **Not-Answerable misses: {na_m} ({na_m/total_err*100:.1f}%)** -- Model answers questions when GT says 'Not Answerable'. Needs better uncertainty estimation.  ")
    lines.append(f"5. **Not-Answerable false negatives: {na_fn} ({na_fn/total_err*100:.1f}%)** -- Model says 'not answerable' when GT has an answer. Premature abstention.  ")
    lines.append("")

    lines.append("### 6.2 Retrieval Gap Analysis")
    lines.append("")

    # Count GT-right cases lost by each retrieval method
    gt_right_keys = set(k for k, s in gt_res["samples_by_key"].items() if s.get("score") == 1)

    for name, res in [("SimpleDoc+", sdplus_res), ("Feedback Loop", fb_res), ("SimpleDoc Original", sdo_res)]:
        lost = sum(1 for k in gt_right_keys
                   if res["samples_by_key"].get(k, {}).get("score") == 0)
        lines.append(f"- **{name}** lost {lost} questions that GT Pages answered correctly")

    lines.append("")
    lines.append("This shows the maximum headroom available from perfect retrieval:  ")
    lines.append(f"- SimpleDoc+ could theoretically reach up to **{gt_res['accuracy']:.1f}%** if all retrieval failures were fixed")
    lines.append("")

    lines.append("### 6.3 Hard Question Analysis")
    lines.append("")

    gt_wrong_keys = set(k for k, s in gt_res["samples_by_key"].items() if s.get("score") == 0)
    lines.append(f"- **{len(gt_wrong_keys)} questions** are hard: GT Pages also fails on them")
    lines.append(f"- These represent the VLM capability ceiling at {(1073 - len(gt_wrong_keys)) / 1073 * 100:.1f}%")
    lines.append(f"- All retrieval methods get similar counts wrong on hard questions:")
    for name, res in [("SimpleDoc+", sdplus_res), ("Feedback Loop", fb_res), ("SimpleDoc Original", sdo_res)]:
        hard_wrong = sum(1 for k in gt_wrong_keys
                        if res["samples_by_key"].get(k, {}).get("score") == 0)
        lines.append(f"  - {name}: {hard_wrong} hard questions wrong")
    lines.append("")

    lines.append("### 6.4 Retry Logic Impact")
    lines.append("")

    sdo_wrong_keys = set(k for k, s in sdo_res["samples_by_key"].items() if s.get("score") == 0)
    recovered = sum(1 for k in sdo_wrong_keys
                    if sdplus_res["samples_by_key"].get(k, {}).get("score") == 1)
    still_wrong = len(sdo_wrong_keys) - recovered
    lines.append(f"- SD Orig wrong: {len(sdo_wrong_keys)}")
    lines.append(f"- **Recovered by retry logic:** {recovered} ({recovered/len(sdo_wrong_keys)*100:.1f}% recovery rate)")
    lines.append(f"- Still wrong in SD+: {still_wrong}")
    lines.append("")

    lines.append("### 6.5 Feedback Loop vs SimpleDoc Analysis")
    lines.append("")

    fb_wrong_keys = set(k for k, s in fb_res["samples_by_key"].items() if s.get("score") == 0)
    fb_unique_right = sum(1 for k in fb_res["samples_by_key"]
                         if fb_res["samples_by_key"][k].get("score") == 1
                         and sdo_res["samples_by_key"].get(k, {}).get("score") == 0
                         and sdplus_res["samples_by_key"].get(k, {}).get("score") == 0)
    fb_unique_wrong = sum(1 for k in fb_wrong_keys
                         if sdo_res["samples_by_key"].get(k, {}).get("score") == 1)
    lines.append(f"- Feedback Loop uniquely correct (SD Orig AND SD+ both wrong): {fb_unique_right}")
    lines.append(f"- Feedback Loop uniquely wrong (SD Orig correct): {fb_unique_wrong}")
    lines.append(f"- Net advantage of FB over SD Orig: {fb_unique_right - fb_unique_wrong:+d}")
    lines.append(f"- FB uses multi-round verification; its small net gain suggests verification doesn't consistently help")
    lines.append("")

    # ── Optimization recommendations ───────────────────────────────────
    lines.append("### 6.6 Prioritized Improvement Roadmap")
    lines.append("")
    lines.append("| Priority | Area | Potential Gain | Approach |")
    lines.append("|----------|------|---------------|----------|")
    lines.append(f"| **P0 (Highest)** | Retrieval Quality | Up to +{rf/total_err*gt_res['accuracy']:.1f}pp | Better embedding models, hybrid retrieval (BM25 + dense), query expansion, page re-ranking |")
    lines.append(f"| **P1** | VLM Reasoning | Up to +{vh/total_err*gt_res['accuracy']:.1f}pp | Chain-of-thought prompting, evidence grounding, multi-step verification, larger VLM |")
    lines.append(f"| **P2** | NA Detection | +{na_m/total_err*gt_res['accuracy']:.1f}pp | Explicit 'is this answerable?' pre-check, confidence scoring, abstention threshold |")
    lines.append(f"| **P3** | Answer Calibration | +{nm/total_err*gt_res['accuracy']:.1f}pp | Answer normalization, fuzzy evaluation, better output formatting |")
    lines.append("")

    # ── Summary ────────────────────────────────────────────────────────
    lines.append("## 7. Summary")
    lines.append("")
    lines.append(f"| Metric | Value |")
    lines.append(f"|--------|-------|")
    lines.append(f"| Best retrieval method | SimpleDoc+ at {sdplus_res['accuracy']:.2f}% |")
    lines.append(f"| Upper bound (GT Pages) | {gt_res['accuracy']:.2f}% |")
    lines.append(f"| Retrieval gap | {gt_res['accuracy'] - sdplus_res['accuracy']:.2f}pp |")
    lines.append(f"| Hard questions (GT also fails) | {len(gt_wrong_keys)} ({len(gt_wrong_keys)/1073*100:.1f}%) |")
    lines.append(f"| Potential retrieval gain | {rf} questions ({rf/total_err*100:.1f}% of errors) |")
    lines.append(f"| VLM ceiling (unfixable w/ current model) | {vh} questions ({vh/total_err*100:.1f}% of errors) |")
    lines.append(f"| Retry logic impact | +{sdplus_res['accuracy'] - sdo_res['accuracy']:.2f}pp |")
    lines.append(f"| FB impact vs SD Orig | {fb_res['accuracy'] - sdo_res['accuracy']:+.2f}pp |")
    lines.append(f"| Dominant error type (GT) | VLM_HALLUCINATION ({gt_res['error_categories'].get('VLM_HALLUCINATION', 0)}, {gt_res['error_categories'].get('VLM_HALLUCINATION', 0)/gt_res['wrong']*100:.1f}% of GT errors) |")
    lines.append(f"| Dominant error type (SD+) | VLM_HALLUCINATION ({vh}, {vh/total_err*100:.1f}% of errors) + RETRIEVAL_FAILURE ({rf}, {rf/total_err*100:.1f}% of errors) |")
    lines.append("")

    return "\n".join(lines)


# ─── Detailed wrong-case data dump ─────────────────────────────────────────

def dump_wrong_cases_details(results_dict):
    """Save detailed wrong-case data for each experiment."""
    for name, res in results_dict.items():
        safe_name = name.split(" (")[0].replace(" ", "_").replace("+", "plus").lower()
        output_path = f"{DATA_DIR}/wrong_cases_{safe_name}.jsonl"
        with open(output_path, 'w') as f:
            for s in res["wrong_samples"]:
                row = {
                    "doc_id": s.get("doc_id"),
                    "question": s.get("question"),
                    "predicted_answer": s.get("predicted_answer"),
                    "ground_truth": s.get("ground_truth"),
                    "error_category": s.get("_error_category"),
                    "evidence_pages": s.get("evidence_pages"),
                    "evidence_sources": s.get("evidence_sources"),
                    "is_notanswerable_gt": s.get("is_notanswerable_gt"),
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  Wrote {len(res['wrong_samples'])} wrong cases to {output_path}")

    # Also dump the full comparison data for all experiments
    comp_path = f"{DATA_DIR}/comparison_data.json"
    # Build simplified comparison
    comp_data = []
    for name, res in results_dict.items():
        for key, s in res["samples_by_key"].items():
            comp_data.append({
                "key": key,
                "experiment": name,
                "score": s.get("score"),
                "doc_id": s.get("doc_id"),
                "question": s.get("question"),
                "predicted_answer": s.get("predicted_answer"),
                "ground_truth": s.get("ground_truth"),
                "error_category": s.get("_error_category", "N/A"),
                "evidence_pages": s.get("evidence_pages"),
                "is_notanswerable_gt": s.get("is_notanswerable_gt"),
            })
    with open(comp_path, 'w') as f:
        json.dump(comp_data, f, indent=2, ensure_ascii=False, default=str)
    print(f"  Wrote {len(comp_data)} comparison entries to {comp_path}")


# ─── Main ──────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("SimpleDoc Error Analysis Pipeline")
    print("=" * 60)

    print("\n[1/5] Loading domain mappings from samples.json...")
    load_samples_file()
    print(f"  Loaded {len(DOC_DOMAINS)} document domains")

    print("\n[2/5] Loading GT Pages reference for cross-referencing...")
    load_gt_reference()

    print("\n[3/5] Analyzing experiments...")
    results_dict = {}
    for name, filepath in EXPERIMENTS.items():
        is_gt = "GT Pages" in name
        print(f"  Processing: {name} ...")
        results_dict[name] = analyze_experiment(name, filepath, is_gt=is_gt)

    print("\n[4/5] Cross-experiment comparison...")
    comparison_data = compare_experiments(results_dict)
    print(f"  Aligned {len(comparison_data)} questions across experiments")

    print("\n[5/5] Generating report and data files...")
    report = generate_report(results_dict, comparison_data)

    with open(OUTPUT_FILE, 'w') as f:
        f.write(report)
    print(f"  Report: {OUTPUT_FILE} ({len(report):,} chars, {len(report.splitlines())} lines)")

    dump_wrong_cases_details(results_dict)

    # Print summary
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE - SUMMARY")
    print("=" * 60)
    for name in ["GT Pages (66.08%)", "SimpleDoc+ (59.93%)",
                 "Feedback Loop (57.60%)", "SimpleDoc Orig (57.04%)"]:
        res = results_dict[name]
        cats = res['error_categories']
        print(f"\n{name}:")
        print(f"  Accuracy: {res['accuracy']:.2f}% ({res['correct']}/{res['total']}) | Wrong: {res['wrong']}")
        for cat in ['RETRIEVAL_FAILURE', 'VLM_HALLUCINATION', 'NOT_ANSWERABLE_MISS',
                     'NOT_ANSWERABLE_FALSE_NEG', 'NEAR_MISS', 'EMPTY/ERROR']:
            count = cats.get(cat, 0)
            pct = count / res['wrong'] * 100 if res['wrong'] > 0 else 0
            print(f"    {cat:<28}: {count:>4} ({pct:>5.1f}%)")


if __name__ == "__main__":
    main()
