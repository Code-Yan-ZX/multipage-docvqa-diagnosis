"""
Test 3 query types (original / HyDE / keyword) on the 88 RETRIEVAL_FAILURE cases.
Checks whether GT pages enter ColQwen top-30 for each query variant.
"""

import json
import os
import sys
import time
import torch
import hashlib
from collections import defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.remote_embedding_client import RemoteColQwenClient

EMBEDDINGS_DIR = "data/MMLongBench/embeddings"
SAMPLES_PATH = "data/MMLongBench/samples.json"
WRONG_CASES_PATH = "outputs/error_analysis/wrong_cases_simpledocplus.jsonl"
COMBINED_OUTPUT = "outputs/query_type_test/combined_verbose.json"


def load_data():
    with open(SAMPLES_PATH) as f:
        samples = json.load(f)
    gt_lookup = {}
    for s in samples:
        gt_lookup[(s["doc_id"], s["question"])] = s

    rf_cases = []
    with open(WRONG_CASES_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("error_category") == "RETRIEVAL_FAILURE":
                rf_cases.append(r)

    return gt_lookup, rf_cases


def _parse_evidence_pages(raw) -> set:
    """evidence_pages is stored as a JSON string like '[14]' or '[1, 2, 3]'."""
    if isinstance(raw, list):
        return set(int(p) for p in raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return set(int(p) for p in parsed)
        except (json.JSONDecodeError, ValueError, TypeError):
            return set()
    return set()


def get_queries(case, gt_lookup):
    """Return (original_q, hyde_q, keyword_q) for a case."""
    gt = gt_lookup.get((case["doc_id"], case["question"]))
    if gt is None:
        return case["question"], "", ""
    original = case["question"]
    hyde = gt.get("qwen_retrieval-query", "") or gt.get("retrieval-query", "")
    keyword = gt.get("retrieval-key", "")
    return original, hyde, keyword


def score_query(client, query, doc_id):
    """Score query against doc pages using ColQwen. Returns list of page numbers."""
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

    try:
        ranked = client.score_pages(query, page_embeddings, max_pages=30)
        return [int(item["page"]) for item in ranked]
    except Exception as exc:
        print(f"  ERROR scoring '{query[:60]}...': {exc}")
        return []


def main():
    gt_lookup, rf_cases = load_data()
    print(f"Loaded {len(rf_cases)} RETRIEVAL_FAILURE cases")

    client = RemoteColQwenClient("http://192.168.180.190:8001", timeout=60)
    assert client.health(), "ColQwen server not reachable"

    results = {
        "original": {"hits": 0, "total": 0},
        "hyde": {"hits": 0, "total": 0},
        "keyword": {"hits": 0, "total": 0},
    }
    improvements = []  # cases where hyde/keyword hit but original didn't
    all_details = []

    total = len(rf_cases)
    for i, case in enumerate(rf_cases):
        doc_id = case["doc_id"]
        original_q, hyde_q, keyword_q = get_queries(case, gt_lookup)
        gt_pages = _parse_evidence_pages(
            gt_lookup.get((doc_id, case["question"]), {}).get("evidence_pages", [])
        )
        if not gt_pages:
            continue

        print(f"\n[{i+1}/{total}] {doc_id[:60]}...")
        print(f"  GT pages: {sorted(gt_pages)}")

        detail = {
            "doc_id": doc_id,
            "question": original_q[:200],
            "gt_pages": sorted(gt_pages),
            "results": {},
        }

        # Test each query type
        for qtype, query in [("original", original_q), ("hyde", hyde_q), ("keyword", keyword_q)]:
            if not query or not query.strip():
                detail["results"][qtype] = {"error": "empty query", "pages": []}
                continue

            print(f"  [{qtype}] query: {query[:80]}...")
            pages = score_query(client, query, doc_id)
            hit = bool(gt_pages & set(pages))
            results[qtype]["total"] += 1
            if hit:
                results[qtype]["hits"] += 1
                hit_pages = sorted(gt_pages & set(pages))
                print(f"    HIT! GT pages in top-30: {hit_pages}")
            else:
                print(f"    MISS. Top-10: {pages[:10]}")

            detail["results"][qtype] = {"query": query, "pages_top10": pages[:10], "hit": hit}

        # Track improvements over baseline
        orig_hit = detail["results"].get("original", {}).get("hit", False)
        hyde_hit = detail["results"].get("hyde", {}).get("hit", False)
        kw_hit = detail["results"].get("keyword", {}).get("hit", False)
        if (hyde_hit or kw_hit) and not orig_hit:
            improvements.append(detail)

        all_details.append(detail)
        time.sleep(0.1)  # small delay between calls

    # Summary
    print("\n" + "=" * 70)
    print("RESULTS: GT Page Hit Rate in ColQwen Top-30")
    print("=" * 70)
    for qtype in ["original", "hyde", "keyword"]:
        r = results[qtype]
        rate = r["hits"] / r["total"] * 100 if r["total"] > 0 else 0
        print(f"  {qtype:12s}: {r['hits']:3d}/{r['total']:<3d} = {rate:.1f}%")

    print(f"\nImprovements over baseline (original miss → hyde/keyword hit): {len(improvements)}")
    for imp in improvements:
        print(f"\n  Doc: {imp['doc_id'][:60]}")
        print(f"  Q: {imp['question'][:120]}")
        print(f"  GT pages: {imp['gt_pages']}")
        for qt in ["original", "hyde", "keyword"]:
            r = imp["results"].get(qt, {})
            status = "HIT" if r.get("hit") else "MISS"
            print(f"    [{qt:8s}] {status} | query: {r.get('query', '')[:100]}")

    # Save detailed results
    os.makedirs(os.path.dirname(COMBINED_OUTPUT), exist_ok=True)
    with open(COMBINED_OUTPUT, "w", encoding="utf-8") as f:
        json.dump(
            {"summary": {q: {"hits": r["hits"], "total": r["total"]} for q, r in results.items()},
             "improvements": len(improvements),
             "details": all_details},
            f, indent=2, ensure_ascii=False,
        )
    print(f"\nDetailed results saved to {COMBINED_OUTPUT}")


if __name__ == "__main__":
    main()
