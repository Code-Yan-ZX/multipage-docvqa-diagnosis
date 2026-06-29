"""
Generate page summaries for new datasets using 27B VLM (zcj-vl3).
Dual-server, low concurrency, resume support, deadline stop.
"""
import os
import sys
import json
import time
import base64
import argparse
import threading
import traceback
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import fitz
import httpx
from openai import OpenAI

# ── Servers ────────────────────────────────────────────────────────
SERVERS = [
    {"base_url": os.environ.get("LLM_SERVER", "http://61.172.169.173:10886/v1"),
     "api_key": os.environ.get("LLM_API_KEY", "")},
]
MODEL_NAME = "zcj-vl3"
CONCURRENCY = 2
TIMEOUT = 120
MAX_RETRIES = 2
RETRY_DELAY = 10
IMAGE_DPI = 150
MAX_TOKENS = 2048
PROMPT_FILE = "prompts/general_summary_prompt.txt"

DATASETS = [
    ("data/LongDocURL", "outputs/summaries_27b/LongDocURL"),
]

# Deadline disabled — run until done
def _past_deadline():
    return False


def load_prompt():
    with open(PROMPT_FILE, "r", encoding="utf-8") as f:
        return f.read()


def convert_pdf_page_to_base64(pdf_path, page_num, dpi):
    doc = fitz.open(pdf_path)
    page = doc.load_page(page_num - 1)
    pix = page.get_pixmap(dpi=dpi)
    img_bytes = pix.tobytes("png")
    doc.close()
    return base64.b64encode(img_bytes).decode("utf-8")


def call_vlm(client, b64_image, retries=MAX_RETRIES):
    prompt_text = load_prompt()
    messages = [{"role": "user", "content": [
        {"type": "text", "text": prompt_text},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_image}", "detail": "high"}},
    ]}]
    for attempt in range(retries + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME, messages=messages, max_tokens=MAX_TOKENS,
                temperature=0.1, top_p=0.001,
                extra_body={"repetition_penalty": 1.05}, timeout=TIMEOUT,
            )
            return response.choices[0].message.content, None
        except Exception as e:
            if attempt < retries:
                time.sleep(RETRY_DELAY)
    return None, str(e)


def extract_summary(response):
    try:
        start = response.find("<summary>")
        end = response.find("</summary>")
        if start != -1 and end != -1:
            return response[start:end + len("</summary>")]
        return response
    except Exception:
        return response


# ── Worker per page (called from thread pool) ───────────────────────
def _process_one_page(args):
    """Process one page: (pdf_path, page_num, output_file, doc_id, server)."""
    pdf_path, page_num, output_file, doc_id, server = args

    client = OpenAI(
        base_url=server["base_url"], api_key=server["api_key"], max_retries=0,
        http_client=httpx.Client(proxy=None, trust_env=False, timeout=TIMEOUT),
    )
    try:
        b64 = convert_pdf_page_to_base64(pdf_path, page_num, IMAGE_DPI)
    except Exception as e:
        return page_num, {"error": f"PDF render failed: {e}"}

    content, error = call_vlm(client, b64)
    if content:
        summary = extract_summary(content)
        return page_num, {"summary": summary}
    else:
        return page_num, {"error": error or "VLM failed"}


def process_dataset(dataset_path, output_dir):
    samples_path = os.path.join(dataset_path, "samples.json")
    documents_dir = os.path.join(dataset_path, "documents")
    if not os.path.exists(samples_path) or not os.path.isdir(documents_dir):
        print(f"[SKIP] {dataset_path}")
        return

    with open(samples_path) as f:
        samples = json.load(f)
    doc_ids = list(dict.fromkeys(s["doc_id"] for s in samples))
    os.makedirs(output_dir, exist_ok=True)

    # Build list of (doc_id, pdf_path, output_file, pending_pages)
    tasks = []
    for doc_id in doc_ids:
        output_file = os.path.join(output_dir, f"{doc_id}.json")
        pdf_path = os.path.join(documents_dir, doc_id)
        if not os.path.exists(pdf_path):
            continue
        # Find pending pages
        existing_pages = {}
        if os.path.exists(output_file):
            try:
                with open(output_file) as f:
                    existing_pages = json.load(f).get("pages", {})
            except Exception:
                pass
        doc = fitz.open(pdf_path)
        total = doc.page_count
        doc.close()
        pending_pages = [p for p in range(1, total+1)
                         if str(p) not in existing_pages or "summary" not in existing_pages[str(p)]]
        if pending_pages:
            tasks.append((doc_id, pdf_path, output_file, existing_pages, pending_pages))

    if not tasks:
        print(f"[{dataset_path.split('/')[-1]}] All done ({len(doc_ids)} PDFs)")
        return

    total_pending_pages = sum(len(t[4]) for t in tasks)
    print(f"\n[{dataset_path.split('/')[-1]}] {len(tasks)} PDFs, {total_pending_pages} pages to process")

    server_round = [0]
    done_pdfs = [0]
    done_pages = [0]
    lock = threading.Lock()
    page_lock = threading.Lock()
    stop_flag = [False]

    def _process_pdf(doc_id, pdf_path, output_file, existing_pages, pending_pages):
        if stop_flag[0] or _past_deadline():
            return
        print(f"  [WORKER START] {doc_id[:50]} ({len(pending_pages)} pages)", flush=True)

        with lock:
            sidx = server_round[0]
            server_round[0] = (server_round[0] + 1) % len(SERVERS)
        server = SERVERS[sidx]

        client = OpenAI(
            base_url=server["base_url"], api_key=server["api_key"], max_retries=0,
            http_client=httpx.Client(proxy=None, trust_env=False, timeout=TIMEOUT),
        )

        pages_result = dict(existing_pages)
        for page_num in pending_pages:
            if stop_flag[0] or _past_deadline():
                break
            try:
                b64 = convert_pdf_page_to_base64(pdf_path, page_num, IMAGE_DPI)
            except Exception as e:
                pages_result[str(page_num)] = {"error": f"PDF render failed: {e}"}
            else:
                content, error = call_vlm(client, b64)
                if content:
                    pages_result[str(page_num)] = {"summary": extract_summary(content)}
                else:
                    pages_result[str(page_num)] = {"error": error or "VLM failed"}

            with page_lock:
                with open(output_file, "w", encoding="utf-8") as f:
                    json.dump({"doc_id": doc_id, "pages": pages_result}, f, ensure_ascii=False, indent=2)
                done_pages[0] += 1

        with lock:
            done_pdfs[0] += 1
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {dataset_path.split('/')[-1]}: "
              f"PDF {done_pdfs[0]}/{len(tasks)} | pages {done_pages[0]}/{total_pending_pages} | {doc_id[:50]}", flush=True)

    threads = []
    task_iter = iter(tasks)
    active = 0
    while True:
        # Check deadline
        if _past_deadline():
            stop_flag[0] = True
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Deadline reached, draining...", flush=True)
            break

        # Clean finished threads
        threads = [t for t in threads if t.is_alive()]
        active = len(threads)

        # Launch new threads if slots available
        while active < CONCURRENCY:
            try:
                doc_id, pdf_path, output_file, existing_pages, pending_pages = next(task_iter)
            except StopIteration:
                break
            t = threading.Thread(target=_process_pdf, args=(doc_id, pdf_path, output_file, existing_pages, pending_pages), daemon=False)
            t.start()
            threads.append(t)
            active += 1

        # If no tasks left and all threads done, break
        if active == 0:
            break

        # Sleep briefly before checking again
        time.sleep(1)

    # Wait for remaining threads
    for t in threads:
        t.join()

    print(f"[{dataset_path.split('/')[-1]}] COMPLETE", flush=True)


def main():
    for dataset_path, output_dir in DATASETS:
        process_dataset(dataset_path, output_dir)


if __name__ == "__main__":
    main()
