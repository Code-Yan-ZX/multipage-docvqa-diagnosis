#!/usr/bin/env python3
import argparse
import json
import os
import random
import sys
from collections import OrderedDict

import fitz
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from aamr.retrieval.visual_late_interaction import resolve_local_hf_snapshot
from aamr.utils.io_utils import ensure_dir, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build AAMR page visual index")
    parser.add_argument("--input_file", type=str, default="data/MMLongBench/samples.json")
    parser.add_argument("--documents_dir", type=str, default="data/MMLongBench/documents")
    parser.add_argument(
        "--summaries_dir",
        type=str,
        default="data/MMLongBench/summary/qwen25_32b/summaries",
    )
    parser.add_argument("--embeddings_dir", type=str, default="data/MMLongBench/embeddings")
    parser.add_argument("--output_dir", type=str, default="outputs/aamr/indexes")
    parser.add_argument("--output_file", type=str, default="outputs/aamr/indexes/page_visual_index.json")
    parser.add_argument("--model_id", type=str, default="vidore/colqwen2.5-v0.2")
    parser.add_argument("--subsample", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _summary_path(summaries_dir: str, doc_id: str) -> str:
    cand1 = os.path.join(summaries_dir, f"{doc_id}.json")
    if os.path.exists(cand1):
        return cand1
    cand2 = os.path.join(summaries_dir, doc_id)
    if os.path.exists(cand2):
        return cand2
    return cand1


def _safe_load_json(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _count_pdf_pages(pdf_path: str) -> int:
    if not os.path.exists(pdf_path):
        return 0
    try:
        doc = fitz.open(pdf_path)
        n = doc.page_count
        doc.close()
        return int(n)
    except Exception:
        return 0


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    with open(args.input_file, "r", encoding="utf-8") as f:
        samples = json.load(f)

    doc_ids = sorted({s.get("doc_id") for s in samples if s.get("doc_id")})
    if args.subsample is not None:
        random.shuffle(doc_ids)
        doc_ids = sorted(doc_ids[: args.subsample])

    docs = OrderedDict()
    missing_embeddings = []
    missing_summaries = []
    missing_documents = []

    for doc_id in doc_ids:
        pdf_path = os.path.join(args.documents_dir, doc_id)
        emb_path = os.path.join(args.embeddings_dir, doc_id.replace(".pdf", ".pt"))
        sum_path = _summary_path(args.summaries_dir, doc_id)

        emb_pages = 0
        if os.path.exists(emb_path):
            try:
                emb = torch.load(emb_path, map_location="cpu")
                emb_pages = int(emb.shape[0])
                del emb
            except Exception:
                emb_pages = 0
        else:
            missing_embeddings.append(doc_id)

        summary_pages = 0
        if os.path.exists(sum_path):
            sdata = _safe_load_json(sum_path)
            summary_pages = len((sdata or {}).get("pages", {}))
        else:
            missing_summaries.append(doc_id)

        pdf_pages = _count_pdf_pages(pdf_path)
        if pdf_pages == 0:
            missing_documents.append(doc_id)

        num_pages = emb_pages or summary_pages or pdf_pages
        docs[doc_id] = {
            "doc_id": doc_id,
            "pdf_path": pdf_path,
            "embedding_path": emb_path,
            "summary_path": sum_path,
            "num_pages": int(num_pages),
            "embedding_pages": int(emb_pages),
            "summary_pages": int(summary_pages),
            "pdf_pages": int(pdf_pages),
            "has_embedding": bool(os.path.exists(emb_path)),
            "has_summary": bool(os.path.exists(sum_path)),
            "has_pdf": bool(os.path.exists(pdf_path)),
        }

    payload = {
        "meta": {
            "input_file": args.input_file,
            "documents_dir": args.documents_dir,
            "summaries_dir": args.summaries_dir,
            "embeddings_dir": args.embeddings_dir,
            "model_id": args.model_id,
            "model_ref": resolve_local_hf_snapshot(args.model_id),
            "seed": args.seed,
            "subsample": args.subsample,
            "num_docs": len(docs),
        },
        "docs": docs,
        "missing": {
            "embeddings": missing_embeddings,
            "summaries": missing_summaries,
            "documents": missing_documents,
        },
    }

    ensure_dir(args.output_dir)
    save_json(args.output_file, payload)
    print(f"[aamr] saved page visual index: {args.output_file}")
    print(
        f"[aamr] docs={len(docs)} missing_emb={len(missing_embeddings)} missing_sum={len(missing_summaries)}"
    )


if __name__ == "__main__":
    main()
