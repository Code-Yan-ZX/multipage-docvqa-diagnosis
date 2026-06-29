"""
Quick analysis for VGDA ablation results.
Prints: full accuracy (requires eval), GT page hit rate on 85-subset, and
85-subset hit rate breakdown.
"""
import json
import sys
import os
import hashlib

WRONG_CASES_PATH = "outputs/error_analysis/wrong_cases_simpledocplus.jsonl"
SAMPLES_PATH = "data/MMLongBench/samples.json"


def _parse_evidence_pages(raw):
    if isinstance(raw, list):
        return set(int(p) for p in raw)
    if isinstance(raw, str):
        try:
            return set(int(p) for p in json.loads(raw))
        except (json.JSONDecodeError, ValueError, TypeError):
            return set()
    return set()


def load_85_rf_cases():
    """Return list of (doc_id, question, gt_pages) for the 85 RF cases."""
    with open(SAMPLES_PATH) as f:
        samples = json.load(f)
    gt_lookup = {(s["doc_id"], s["question"]): s for s in samples}

    with open(WRONG_CASES_PATH) as f:
        rf_cases = [
            json.loads(l) for l in f if l.strip()
            and json.loads(l).get("error_category") == "RETRIEVAL_FAILURE"
        ]

    cases = []
    for c in rf_cases:
        gt = gt_lookup.get((c["doc_id"], c["question"]), {})
        gt_pages = _parse_evidence_pages(gt.get("evidence_pages", "[]"))
        cases.append({
            "doc_id": c["doc_id"],
            "question": c["question"],
            "gt_pages": gt_pages,
        })
    return cases


def main():
    results_file = sys.argv[1] if len(sys.argv) > 1 else "outputs/vgda_ablation_maxsim/results.json"
    with open(results_file) as f:
        results = json.load(f)

    results_lookup = {(r["input"]["doc_id"], r["input"]["question"]): r for r in results}

    # --- 85-subset hit rate ---
    rf_cases = load_85_rf_cases()
    hits = 0
    total = 0
    miss_details = []
    for c in rf_cases:
        key = (c["doc_id"], c["question"])
        r = results_lookup.get(key)
        if r is None:
            continue
        total += 1
        selected = set(r.get("relevant_pages", []))
        if c["gt_pages"] & selected:
            hits += 1
        else:
            miss_details.append({
                "doc_id": c["doc_id"],
                "question": c["question"][:120],
                "gt_pages": sorted(c["gt_pages"]),
                "selected": sorted(selected),
            })

    print(f"=== {results_file} ===")
    print(f"Total results: {len(results)}")
    print(f"85-subset found: {total}")
    print(f"85-subset GT hit: {hits}/{total} = {hits/total*100:.1f}%" if total else "N/A")

    if total < 85:
        missing = 85 - total
        print(f"  ({missing}/85 RF cases not yet in results)")

    if miss_details:
        print(f"\n  Missed cases ({len(miss_details)}):")
        for m in miss_details[:5]:
            print(f"  ! {m['doc_id'][:50]} GT={m['gt_pages']} selected={m['selected']}")
        if len(miss_details) > 5:
            print(f"  ... and {len(miss_details)-5} more")


if __name__ == "__main__":
    main()
