#!/usr/bin/env python3
import argparse
import ast
import hashlib
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from aamr.retrieval.fusion import fuse_page_scores
from aamr.retrieval.graph_retriever import GraphRetriever
from aamr.utils.io_utils import load_json, save_jsonl
from aamr.verifier.feature_builder import (
    LABEL_MAP,
    build_feature_vector,
    weak_label_from_overlap,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare weakly-supervised verifier data")
    parser.add_argument("--input_file", type=str, default="data/MMLongBench/samples.json")
    parser.add_argument(
        "--summaries_dir",
        type=str,
        default="data/MMLongBench/summary/qwen25_32b/summaries",
    )
    parser.add_argument(
        "--page_index_file",
        type=str,
        default="outputs/aamr/indexes/page_visual_index.json",
    )
    parser.add_argument(
        "--block_index_file",
        type=str,
        default="outputs/aamr/indexes/block_region_index.json",
    )
    parser.add_argument(
        "--query_top_pages_file",
        type=str,
        default="data/MMLongBench/query_top_pages/top_pages_k30_full.json",
    )
    parser.add_argument("--output_dir", type=str, default="outputs/aamr/verifier")
    parser.add_argument(
        "--output_file",
        type=str,
        default="outputs/aamr/verifier/train_features.jsonl",
    )
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--topk_pages", type=int, default=12)
    parser.add_argument("--topk_blocks", type=int, default=15)
    parser.add_argument("--subsample", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _query_key(doc_id: str, question: str) -> str:
    return hashlib.sha1(f"{doc_id}\n{question}".encode("utf-8")).hexdigest()


def _summary_path(summaries_dir: str, doc_id: str) -> str:
    p1 = f"{summaries_dir}/{doc_id}.json"
    p2 = f"{summaries_dir}/{doc_id}"
    return p1 if os.path.exists(p1) else p2


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _local_text_page_scores(question: str, page_summaries: dict[str, str]) -> dict[int, float]:
    q_tokens = _tokenize(question)
    if not q_tokens:
        return {}

    q_cnt = Counter(q_tokens)
    doc_freq = defaultdict(int)
    page_tfs = {}

    for page_id, text in page_summaries.items():
        toks = _tokenize(text)
        cnt = Counter(toks)
        page_tfs[int(page_id)] = cnt
        for tk in set(toks):
            doc_freq[tk] += 1

    n_pages = max(1, len(page_tfs))
    avg_len = sum(sum(c.values()) for c in page_tfs.values()) / n_pages

    scores = {}
    for page_id, cnt in page_tfs.items():
        dl = sum(cnt.values())
        bm25 = 0.0
        tfidf = 0.0
        for tk, qf in q_cnt.items():
            tf = cnt.get(tk, 0)
            if tf == 0:
                continue
            df = doc_freq.get(tk, 0)
            idf = math.log((n_pages - df + 0.5) / (df + 0.5) + 1.0)
            k1 = 1.2
            b = 0.75
            denom = tf + k1 * (1 - b + b * dl / max(avg_len, 1e-6))
            bm25 += idf * (tf * (k1 + 1)) / max(denom, 1e-6)
            tfidf += (1.0 + math.log(tf)) * idf * qf
        scores[page_id] = 0.65 * bm25 + 0.35 * tfidf
    return scores


def _parse_gt_pages(x) -> list[int]:
    if isinstance(x, list):
        vals = x
    elif isinstance(x, str):
        try:
            vals = ast.literal_eval(x)
        except Exception:
            vals = []
    else:
        vals = []
    out = []
    for v in vals:
        try:
            iv = int(v)
            if iv > 0:
                out.append(iv)
        except Exception:
            continue
    return out


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    with open(args.input_file, "r", encoding="utf-8") as f:
        samples = json.load(f)
    if args.subsample is not None:
        random.shuffle(samples)
        samples = samples[: args.subsample]

    page_index = load_json(args.page_index_file, default={}) or {}
    docs = page_index.get("docs", {})
    block_retriever = GraphRetriever(args.block_index_file)

    query_top = load_json(args.query_top_pages_file, default={}) or {}
    entries = query_top.get("entries", query_top if isinstance(query_top, dict) else {})

    rows = []
    for i, sample in enumerate(samples):
        doc_id = sample.get("doc_id")
        question = sample.get("question", "")
        if not doc_id or doc_id not in docs:
            continue

        s_path = docs[doc_id].get("summary_path") or _summary_path(args.summaries_dir, doc_id)
        try:
            with open(s_path, "r", encoding="utf-8") as f:
                sdata = json.load(f)
        except Exception:
            continue

        page_summaries = {
            int(k): str(v.get("summary", ""))
            for k, v in (sdata.get("pages", {}) or {}).items()
            if str(k).isdigit()
        }

        text_scores = _local_text_page_scores(question, {str(k): v for k, v in page_summaries.items()})

        qkey = _query_key(doc_id, question)
        cached = entries.get(qkey, {}) if isinstance(entries, dict) else {}
        top_pages = cached.get("top_pages", []) if isinstance(cached, dict) else []
        vision_scores = {}
        for rank, p in enumerate(top_pages):
            try:
                ip = int(p)
            except Exception:
                continue
            vision_scores[ip] = 1.0 / (rank + 1.0)

        fused = fuse_page_scores(vision_scores, text_scores, args.alpha)
        relevant_pages = [
            int(p)
            for p, _ in sorted(fused.items(), key=lambda x: x[1], reverse=True)[: args.topk_pages]
        ]

        route, block_candidates = block_retriever.retrieve(
            doc_id=doc_id,
            question=question,
            topk_blocks=args.topk_blocks,
            preferred_pages=set(relevant_pages),
        )

        page_candidates = [
            {
                "page_id": p,
                "block_id": f"page_{p}",
                "bbox": [0.0, 0.0, 1.0, 1.0],
                "score": float(fused.get(p, 0.0)),
                "source_type": "page",
                "block_type": "body",
            }
            for p in relevant_pages
        ]
        evidence_candidates = sorted(
            block_candidates + page_candidates, key=lambda x: x.get("score", 0.0), reverse=True
        )

        gt_pages = _parse_gt_pages(sample.get("evidence_pages", []))
        weak_label = weak_label_from_overlap(gt_pages, relevant_pages, evidence_candidates)

        features = build_feature_vector(
            question=question,
            route=route,
            fused_page_scores=fused,
            evidence_candidates=evidence_candidates,
            relevant_pages=relevant_pages,
        )

        row = {
            "idx": i,
            "doc_id": doc_id,
            "question": question,
            "route": route,
            "gt_pages": gt_pages,
            "relevant_pages": relevant_pages,
            "label": weak_label,
            "label_id": LABEL_MAP[weak_label],
            "features": features,
            "fused_page_scores": fused,
        }
        rows.append(row)

        if (i + 1) % 100 == 0:
            print(f"[aamr] prepared {i + 1} samples")

    save_jsonl(args.output_file, rows)
    print(f"[aamr] saved verifier features: {args.output_file} rows={len(rows)}")


if __name__ == "__main__":
    main()
