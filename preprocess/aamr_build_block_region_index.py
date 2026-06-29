#!/usr/bin/env python3
import argparse
import json
import os
import random
import sys

import networkx as nx
from networkx.readwrite import json_graph

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from aamr.retrieval.structure_parser import parse_pdf_blocks
from aamr.utils.io_utils import load_json, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build AAMR block-region graph index")
    parser.add_argument("--input_file", type=str, default="data/MMLongBench/samples.json")
    parser.add_argument("--documents_dir", type=str, default="data/MMLongBench/documents")
    parser.add_argument("--output_dir", type=str, default="outputs/aamr/indexes")
    parser.add_argument(
        "--page_index_file",
        type=str,
        default="outputs/aamr/indexes/page_visual_index.json",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="outputs/aamr/indexes/block_region_index.json",
    )
    parser.add_argument("--subsample", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    page_index = load_json(args.page_index_file, default={}) or {}
    indexed_docs = set((page_index.get("docs", {}) or {}).keys())

    with open(args.input_file, "r", encoding="utf-8") as f:
        samples = json.load(f)

    doc_ids = sorted({s.get("doc_id") for s in samples if s.get("doc_id")})
    if indexed_docs:
        doc_ids = [d for d in doc_ids if d in indexed_docs]
    if args.subsample is not None:
        random.shuffle(doc_ids)
        doc_ids = sorted(doc_ids[: args.subsample])

    docs = {}
    skipped = []
    for doc_id in doc_ids:
        pdf_path = os.path.join(args.documents_dir, doc_id)
        if not os.path.exists(pdf_path):
            skipped.append(doc_id)
            continue

        parsed = parse_pdf_blocks(pdf_path)
        g = nx.Graph()

        pages_payload = {}
        for page_id, blocks in parsed.items():
            page_node = f"p:{page_id}"
            g.add_node(page_node, node_type="page", page_id=int(page_id))

            page_blocks = []
            for b in blocks:
                bnode = f"b:{b.block_id}"
                rnode = f"r:{b.block_id}"
                g.add_node(
                    bnode,
                    node_type="block",
                    page_id=b.page_id,
                    block_id=b.block_id,
                    block_type=b.block_type,
                )
                g.add_node(
                    rnode,
                    node_type="region",
                    page_id=b.page_id,
                    block_id=b.block_id,
                    bbox=b.bbox,
                )
                g.add_edge(page_node, bnode, edge_type="contains")
                g.add_edge(bnode, rnode, edge_type="located_in")

                page_blocks.append(
                    {
                        "page_id": b.page_id,
                        "block_id": b.block_id,
                        "bbox": b.bbox,
                        "text": b.text,
                        "block_type": b.block_type,
                        "font_size": b.font_size,
                    }
                )

            pages_payload[str(page_id)] = {
                "page_id": int(page_id),
                "blocks": page_blocks,
                "num_blocks": len(page_blocks),
            }

        docs[doc_id] = {
            "doc_id": doc_id,
            "num_pages": len(parsed),
            "pages": pages_payload,
            "graph": json_graph.node_link_data(g),
        }
        print(f"[aamr] parsed {doc_id}: pages={len(parsed)}")

    payload = {
        "meta": {
            "input_file": args.input_file,
            "documents_dir": args.documents_dir,
            "subsample": args.subsample,
            "seed": args.seed,
            "num_docs": len(docs),
        },
        "docs": docs,
        "skipped": skipped,
    }

    os.makedirs(args.output_dir, exist_ok=True)
    save_json(args.output_file, payload)
    print(f"[aamr] saved block-region index: {args.output_file}")
    print(f"[aamr] docs={len(docs)} skipped={len(skipped)}")


if __name__ == "__main__":
    main()
