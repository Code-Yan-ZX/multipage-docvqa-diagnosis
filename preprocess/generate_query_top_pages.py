#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
from collections import defaultdict

import torch
from tqdm import tqdm

from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor


def _resolve_local_hf_snapshot(model_id: str) -> str:
    repo_dir = os.path.expanduser(
        os.path.join("~/.cache/huggingface/hub", f"models--{model_id.replace('/', '--')}")
    )
    snapshots_dir = os.path.join(repo_dir, "snapshots")
    if not os.path.isdir(snapshots_dir):
        return model_id

    candidates = [
        os.path.join(snapshots_dir, d)
        for d in os.listdir(snapshots_dir)
        if os.path.isdir(os.path.join(snapshots_dir, d))
    ]
    if not candidates:
        return model_id
    candidates.sort(key=os.path.getmtime, reverse=True)
    return candidates[0]


def _query_cache_key(doc_id: str, question: str) -> str:
    return hashlib.sha1(f"{doc_id}\n{question}".encode("utf-8")).hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Precompute embedding top-pages cache for SimpleDoc retrieval."
    )
    parser.add_argument("--input_file", type=str, default="data/MMLongBench/samples.json")
    parser.add_argument("--data_base_path", type=str, default="data/MMLongBench/documents")
    parser.add_argument(
        "--output_file",
        type=str,
        default="data/MMLongBench/query_top_pages/top_pages_k30.json",
    )
    parser.add_argument("--embedding_model", type=str, default="vidore/colqwen2.5-v0.2")
    parser.add_argument("--max_page_retrieval", type=int, default=30)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device used for query embedding inference.",
    )
    parser.add_argument(
        "--subsample",
        type=int,
        default=None,
        help="Optional: only process first N samples from input for quick smoke test.",
    )
    return parser.parse_args()


def _resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda but CUDA is not available.")
    return device_arg


def _load_samples(input_file: str):
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected list in {input_file}, got {type(data).__name__}")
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


def main():
    args = parse_args()
    samples = _load_samples(args.input_file)
    if args.subsample is not None:
        samples = samples[: args.subsample]

    per_doc_questions = _build_doc_question_map(samples)
    total_queries = sum(len(v) for v in per_doc_questions.values())
    if total_queries == 0:
        raise RuntimeError("No valid (doc_id, question) pairs found.")

    device = _resolve_device(args.device)
    model_ref = _resolve_local_hf_snapshot(args.embedding_model)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(f"[INFO] Device: {device}")
    print(f"[INFO] Loading embedding model from: {model_ref}")
    processor = ColQwen2_5_Processor.from_pretrained(model_ref, local_files_only=True)
    model = ColQwen2_5.from_pretrained(
        model_ref, torch_dtype=dtype, local_files_only=True
    ).to(device).eval()

    embeddings_dir = args.data_base_path.replace("documents", "embeddings")
    entries = {}
    missing_docs = []

    with torch.no_grad():
        for doc_id in tqdm(sorted(per_doc_questions.keys()), desc="Processing docs"):
            emb_path = os.path.join(embeddings_dir, doc_id.replace(".pdf", ".pt"))
            if not os.path.exists(emb_path):
                missing_docs.append(doc_id)
                continue

            page_embeddings = torch.load(emb_path, map_location=device).to(dtype=dtype)
            page_keys = list(range(1, len(page_embeddings) + 1))

            for question in per_doc_questions[doc_id]:
                batch_queries = processor.process_queries([question]).to(device)
                query_embeddings = model(**batch_queries)
                scores = processor.score_multi_vector(query_embeddings, page_embeddings)
                scores = scores.squeeze(0).tolist()
                top_pages = [
                    p
                    for p, _ in sorted(
                        zip(page_keys, scores), key=lambda x: x[1], reverse=True
                    )[: args.max_page_retrieval]
                ]

                entries[_query_cache_key(doc_id, question)] = {
                    "doc_id": doc_id,
                    "question": question,
                    "top_pages": top_pages,
                }

            del page_embeddings
            if device == "cuda":
                torch.cuda.empty_cache()

    output_dir = os.path.dirname(args.output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    payload = {
        "embedding_model": args.embedding_model,
        "model_ref": model_ref,
        "max_page_retrieval": args.max_page_retrieval,
        "entries": entries,
        "missing_docs": missing_docs,
    }
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"[DONE] Saved {len(entries)} query caches to: {args.output_file}")
    if missing_docs:
        print(f"[WARN] Missing embeddings for {len(missing_docs)} docs.")


if __name__ == "__main__":
    main()
