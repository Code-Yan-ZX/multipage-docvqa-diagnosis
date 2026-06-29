"""
Generate ColQwen page embeddings via remote server.
Renders PDF pages locally, sends to ColQwen server for inference, saves .pt files.

Usage:
  python preprocess/generate_embeddings_remote.py --input_dir data/FetaTab --concurrency 4
"""
import os
import sys
import json
import base64
import time
import io
import argparse
import traceback
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import fitz
import requests
import numpy as np
import torch

COLQWEN_URL = "http://10.8.21.255:8001"
TIMEOUT = 300
MAX_RETRIES = 2
RETRY_DELAY = 10
IMAGE_DPI = 150
SERVER_BATCH_SIZE = 8


def render_page_chunk(doc, start_page, num_pages, dpi=IMAGE_DPI):
    """Render a chunk of pages to base64 PNG images. Returns images and memory usage estimate."""
    images = []
    for i in range(start_page, min(start_page + num_pages, doc.page_count)):
        page = doc.load_page(i)
        pix = page.get_pixmap(dpi=dpi)
        img_str = base64.b64encode(pix.tobytes("png")).decode("utf-8")
        images.append(img_str)
        del pix, page
    return images


def call_embed_pages(images_b64, colqwen_url, batch_size=SERVER_BATCH_SIZE):
    """Send page images to ColQwen server, get embeddings back."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = requests.post(
                f"{colqwen_url}/embed_pages",
                json={"images_b64": images_b64, "batch_size": batch_size},
                timeout=TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()
            buf = base64.b64decode(data["embeddings_b64"])
            arr = np.frombuffer(buf, dtype=getattr(np, data["dtype"])).reshape(data["shape"])
            return torch.from_numpy(arr)
        except Exception as e:
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY)
            else:
                raise


def process_pdf(pdf_path, output_dir, colqwen_url, chunk_size=30):
    """Process one PDF: render pages in chunks → embed via server → save .pt."""
    doc_id = os.path.basename(pdf_path)
    output_path = os.path.join(output_dir, doc_id.replace(".pdf", ".pt"))

    if os.path.exists(output_path):
        return f"SKIP {doc_id} (exists)"

    try:
        doc = fitz.open(pdf_path)
        total = doc.page_count
        if total == 0:
            doc.close()
            return f"FAIL {doc_id}: no pages"

        all_embeddings = []
        for start in range(0, total, chunk_size):
            images_b64 = render_page_chunk(doc, start, chunk_size)
            if not images_b64:
                continue
            emb = call_embed_pages(images_b64, colqwen_url)
            all_embeddings.append(emb)
            del images_b64  # free memory immediately

        doc.close()
        result = torch.cat(all_embeddings, dim=0)
        torch.save(result, output_path)
        return f"OK   {doc_id} ({total} pages)"
    except Exception as e:
        return f"FAIL {doc_id}: {e}"


def main():
    parser = argparse.ArgumentParser(description="Generate ColQwen page embeddings via remote server")
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Dataset directory (e.g., data/FetaTab)")
    parser.add_argument("--concurrency", type=int, default=4,
                        help="Number of PDFs to process in parallel")
    parser.add_argument("--colqwen_url", type=str, default=COLQWEN_URL)
    parser.add_argument("--smoke_test", action="store_true",
                        help="Process only first 3 PDFs")
    args = parser.parse_args()

    colqwen_url = args.colqwen_url

    documents_dir = os.path.join(args.input_dir, "documents")
    if not os.path.isdir(documents_dir):
        print(f"ERROR: documents dir not found: {documents_dir}")
        sys.exit(1)

    output_dir = os.path.join(args.input_dir, "embeddings")
    os.makedirs(output_dir, exist_ok=True)

    # Check server health
    try:
        r = requests.get(f"{colqwen_url}/health", timeout=5)
        print(f"Server: {r.json()}")
    except Exception as e:
        print(f"ERROR: ColQwen server at {colqwen_url} not reachable: {e}")
        sys.exit(1)

    pdf_files = sorted([
        os.path.join(documents_dir, f) for f in os.listdir(documents_dir)
        if f.endswith(".pdf")
    ])

    if args.smoke_test:
        pdf_files = pdf_files[:3]
        print(f"SMOKE TEST: {len(pdf_files)} PDFs")

    print(f"Total: {len(pdf_files)} PDFs, concurrency={args.concurrency}")
    t_start = time.time()
    done = [0]

    def _run(pdf_path):
        result = process_pdf(pdf_path, output_dir, colqwen_url)
        done[0] += 1
        elapsed = time.time() - t_start
        print(f"[{done[0]}/{len(pdf_files)}] {result} ({done[0]/elapsed*60:.1f}/min)")
        return result

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {pool.submit(_run, p): p for p in pdf_files}
        for f in as_completed(futures):
            try:
                f.result()
            except Exception as e:
                print(f"Worker crash: {e}")

    print(f"Done. Embeddings saved to {output_dir}")


if __name__ == "__main__":
    main()
