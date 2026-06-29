#!/usr/bin/env python3
"""
Precompute query→top_pages cache using remote ColQwen server.
Requires: embeddings (.pt files) already generated.

Usage:
  python preprocess/generate_query_cache_remote.py --input_file data/PaperTab/samples.json --colqwen_url http://192.168.180.190:8001
"""
import argparse
import hashlib
import json
import os
import time
import base64
from collections import defaultdict

import torch
import numpy as np
import requests
from tqdm import tqdm


def _query_cache_key(doc_id, question):
    return hashlib.sha1(f"{doc_id}\n{question}".encode("utf-8")).hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Precompute embedding top-pages cache via remote ColQwen."
    )
    parser.add_argument("--input_file", type=str, required=True,
                        help="Path to samples.json")
    parser.add_argument("--output_file", type=str, default=None,
                        help="Output path (default: <input_dir>/query_top_pages/top_pages_k30.json)")
    parser.add_argument("--colqwen_url", type=str, default="http://192.168.180.190:8001")
    parser.add_argument("--max_page_retrieval", type=int, default=30)
    parser.add_argument("--subsample", type=int, default=None)
    return parser.parse_args()


def _load_samples(input_file):
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected list in {input_file}")
    return data


def _build_doc_question_map(samples):
    per_doc = defaultdict(list)
    seen = set()
    for sample in samples:
        doc_id = sample.get("doc_id")
        question = sample.get("question")
        if not doc_id or not question:
            continue
        key = (doc_id, question)
        if key in seen:
            continue
        seen.add(key)
        per_doc[doc_id].append(question)
    return per_doc


def score_pages_remote(colqwen_url, query, page_embeddings, max_pages=30):
    """Score query against page embeddings via remote ColQwen server."""
    emb_cpu = page_embeddings.float().cpu()
    buf = emb_cpu.numpy().tobytes()
    payload = {
        "query": query,
        "page_embeddings_b64": base64.b64encode(buf).decode("ascii"),
        "page_embeddings_shape": list(emb_cpu.shape),
        "page_embeddings_dtype": str(emb_cpu.dtype).split(".")[-1],
        "max_pages": max_pages,
    }
    for attempt in range(3):
        try:
            r = requests.post(f"{colqwen_url}/score_pages", json=payload, timeout=120)
            r.raise_for_status()
            return r.json()["ranked_pages"]
        except Exception as e:
            if attempt < 2:
                time.sleep(5)
            else:
                raise


def main():
    args = parse_args()
    samples = _load_samples(args.input_file)
    if args.subsample is not None:
        samples = samples[:args.subsample]

    per_doc_questions = _build_doc_question_map(samples)
    total_queries = sum(len(v) for v in per_doc_questions.values())
    if total_queries == 0:
        raise RuntimeError("No valid (doc_id, question) pairs.")

    input_dir = os.path.dirname(args.input_file)
    embeddings_dir = os.path.join(input_dir, "embeddings")
    if args.output_file is None:
        args.output_file = os.path.join(input_dir, "query_top_pages", "top_pages_k30.json")

    # Health check
    r = requests.get(f"{args.colqwen_url}/health", timeout=5)
    print(f"Server: {r.json()}")
    print(f"Queries: {total_queries}, Docs: {len(per_doc_questions)}")

    entries = {}
    missing_docs = []
    done = 0
    t_start = time.time()

    for doc_id in tqdm(sorted(per_doc_questions.keys()), desc="Processing docs"):
        emb_path = os.path.join(embeddings_dir, doc_id.replace(".pdf", ".pt"))
        if not os.path.exists(emb_path):
            missing_docs.append(doc_id)
            continue

        page_embeddings = torch.load(emb_path, map_location="cpu")
        page_keys = list(range(1, len(page_embeddings) + 1))

        for question in per_doc_questions[doc_id]:
            try:
                ranked = score_pages_remote(
                    args.colqwen_url, question, page_embeddings,
                    max_pages=args.max_page_retrieval,
                )
                top_pages = [r["page"] for r in ranked]
            except Exception:
                top_pages = []

            entries[_query_cache_key(doc_id, question)] = {
                "doc_id": doc_id, "question": question, "top_pages": top_pages,
            }
            done += 1

        del page_embeddings

    output_dir = os.path.dirname(args.output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    payload = {
        "embedding_model": "vidore/colqwen2.5-v0.2",
        "max_page_retrieval": args.max_page_retrieval,
        "entries": entries,
        "missing_docs": missing_docs,
    }
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - t_start
    print(f"[DONE] {done} queries in {elapsed:.0f}s. Output: {args.output_file}")
    if missing_docs:
        print(f"[WARN] Missing embeddings for {len(missing_docs)} docs.")


if __name__ == "__main__":
    main()
