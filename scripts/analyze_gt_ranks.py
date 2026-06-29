"""
Analyze GT page rank distribution for 85 RETRIEVAL_FAILURE cases
where GT pages ARE in the ColQwen top-30 cache.

Uses real-time ColQwen MaxSim scoring on ALL pages to find actual
rank of GT pages, not just top-30 presence.
"""

import json
import os
import sys
import hashlib
import torch
from collections import defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.remote_embedding_client import RemoteColQwenClient

EMBEDDINGS_DIR = "data/MMLongBench/embeddings"
SAMPLES_PATH = "data/MMLongBench/samples.json"
WRONG_CASES_PATH = "outputs/error_analysis/wrong_cases_simpledocplus.jsonl"
CACHE_PATH = "data/MMLongBench/query_top_pages/top_pages_k30_full.json"


def _parse_evidence_pages(raw):
    if isinstance(raw, list):
        return set(int(p) for p in raw)
    if isinstance(raw, str):
        try:
            return set(int(p) for p in json.loads(raw))
        except (json.JSONDecodeError, ValueError, TypeError):
            return set()
    return set()


def load_data():
    with open(SAMPLES_PATH) as f:
        samples = json.load(f)
    gt_lookup = {(s["doc_id"], s["question"]): s for s in samples}

    with open(CACHE_PATH) as f:
        cache = json.load(f)
    entries = cache.get("entries", cache)

    with open(WRONG_CASES_PATH) as f:
        rf_cases = [
            json.loads(l) for l in f if l.strip()
            and json.loads(l).get("error_category") == "RETRIEVAL_FAILURE"
        ]

    # Filter to cases where GT pages are in cache top-30
    valid_cases = []
    for c in rf_cases:
        cache_key = hashlib.sha1(
            f"{c['doc_id']}\n{c['question']}".encode()
        ).hexdigest()
        entry = entries.get(cache_key, {})
        cached = entry.get("top_pages", entry if isinstance(entry, list) else [])
        if isinstance(cached, dict):
            cached = cached.get("top_pages", [])
        cached = set(int(p) for p in cached[:30])

        gt = gt_lookup.get((c["doc_id"], c["question"]), {})
        gt_pages = _parse_evidence_pages(gt.get("evidence_pages", "[]"))

        if gt_pages & cached:
            valid_cases.append({
                "doc_id": c["doc_id"],
                "question": c["question"],
                "gt_pages": gt_pages,
            })

    return valid_cases


def score_all_pages(client, query, doc_id):
    """Score ALL pages of a document and return sorted (page, score) list."""
    pt_path = os.path.join(EMBEDDINGS_DIR, f"{doc_id}.pt")
    if not os.path.exists(pt_path):
        candidates = [
            f for f in os.listdir(EMBEDDINGS_DIR)
            if f.endswith(".pt") and doc_id.replace(".pdf", "") in f.replace(".pt", "")
        ]
        if candidates:
            pt_path = os.path.join(EMBEDDINGS_DIR, candidates[0])
        else:
            return []

    page_embeddings = torch.load(pt_path, map_location="cpu")
    if page_embeddings.dtype == torch.bfloat16:
        page_embeddings = page_embeddings.float()

    total_pages = page_embeddings.shape[0]
    try:
        ranked = client.score_pages(query, page_embeddings, max_pages=total_pages)
        return [(r["page"], r["score"]) for r in ranked]
    except Exception as exc:
        print(f"  ERROR: {exc}")
        return []


def main():
    cases = load_data()
    print(f"Cases to analyze: {len(cases)}")

    client = RemoteColQwenClient("http://192.168.180.190:8001", timeout=60)

    # Rank distribution of GT pages
    rank_dist = defaultdict(int)
    rank_details = []

    for i, case in enumerate(cases):
        doc_id = case["doc_id"]
        question = case["question"]
        gt_pages = case["gt_pages"]

        ranked = score_all_pages(client, question, doc_id)
        if not ranked:
            print(f"[{i+1}/{len(cases)}] {doc_id[:50]}... SKIP (error)")
            continue

        # Find best (lowest) rank among GT pages
        best_rank = None
        best_page = None
        for rank_idx, (page, score) in enumerate(ranked):
            if page in gt_pages:
                if best_rank is None or (rank_idx + 1) < best_rank:
                    best_rank = rank_idx + 1  # 1-indexed
                    best_page = page

        if best_rank is None:
            print(f"[{i+1}/{len(cases)}] {doc_id[:50]}... GT NOT IN ANY RANK!")
            continue

        # Which bucket?
        if best_rank == 1:
            bucket = "rank=1"
        elif best_rank <= 3:
            bucket = "rank=2-3"
        elif best_rank <= 5:
            bucket = "rank=4-5"
        elif best_rank <= 10:
            bucket = "rank=6-10"
        elif best_rank <= 20:
            bucket = "rank=11-20"
        elif best_rank <= 30:
            bucket = "rank=21-30"
        else:
            bucket = "rank>30"

        rank_dist[bucket] += 1
        rank_details.append({
            "doc_id": doc_id,
            "question": question[:120],
            "gt_pages": sorted(gt_pages),
            "best_rank": best_rank,
            "best_page": best_page,
            "total_pages": len(ranked),
        })

        if (i + 1) % 20 == 0:
            print(f"[{i+1}/{len(cases)}] done...")

    # Report
    print("\n" + "=" * 70)
    print("GT PAGE RANK DISTRIBUTION (MaxSim on ALL pages)")
    print("=" * 70)
    bucket_order = ["rank=1", "rank=2-3", "rank=4-5", "rank=6-10", "rank=11-20", "rank=21-30", "rank>30"]
    for bucket in bucket_order:
        count = rank_dist.get(bucket, 0)
        pct = count / len(cases) * 100
        bar = "#" * int(pct / 2)
        print(f"  {bucket:15s}: {count:3d} ({pct:5.1f}%) {bar}")

    cumulative = 0
    print(f"\n  --- Cumulative ---")
    for bucket in bucket_order:
        cumulative += rank_dist.get(bucket, 0)
        print(f"  top-{bucket.split('>')[-1] if '>' not in bucket else 'all'}: {cumulative}/{len(cases)} = {cumulative/len(cases)*100:.1f}%")

    # Show the worst cases (GT rank > 10)
    print(f"\n  --- GT rank > 20 cases ---")
    for d in rank_details:
        if d["best_rank"] > 20:
            print(f"  rank={d['best_rank']}/{d['total_pages']} pages | {d['doc_id'][:50]}")
            print(f"    Q: {d['question'][:100]}")
            print(f"    GT pages: {d['gt_pages']}, best GT page: {d['best_page']}")


if __name__ == "__main__":
    main()
