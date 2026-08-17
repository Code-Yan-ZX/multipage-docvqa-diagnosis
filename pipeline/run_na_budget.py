"""
R2-4: NA page-budget dose-response control (Reviewer 2, Major Issue 4).

Within the SAME method (SimpleDoc+), on the SAME 221 not-answerable (NA)
samples, feed the top-k selected pages to the VLM QA for k in {0,2,4,6,8,10}
and measure NA accuracy + over-answering rate per budget.

Design notes:
- Page selection comes from the deterministic SimpleDoc+ T=0 run
  (outputs/simpledoc_t0/results.json -> relevant_pages). Keeping the
  selection fixed isolates the page-VOLUME effect required by the reviewer.
- k=0 short-circuits to abstention (same behavior as the GT-pages runner's
  empty-evidence branch and the pipeline's no-pages branch).
- QA uses the same prompt / sampling (T=0.1, top_p=0.001, 8B VLM) as the
  GT-pages protocol, so the curve is comparable to the paper's existing rows.

Usage:
  python -u pipeline/run_na_budget.py --smoke
  python -u pipeline/run_na_budget.py
"""
import os
import sys
import json
import time
import argparse
import threading
import traceback
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx
from openai import OpenAI

def _no_proxy_client():
    # The host machine has socks:// proxies exported in the shell env; httpx/OAI
    # would otherwise pick them up and fail on the socks scheme. Talk directly.
    return httpx.Client(proxy=None, trust_env=False, timeout=httpx.Timeout(300.0))

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from modules.step03_target_page_qa import convert_pdf_pages_to_base64_images

# ── Config ──────────────────────────────────────────────────────────
LLM_SERVER = os.environ.get("LLM_SERVER", "http://127.0.0.1:8000/v1")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "EMPTY")
LLM_MODEL_NAME = "Qwen/Qwen3-VL-8B-Instruct"
CONCURRENCY = 8
TIMEOUT = 180
MAX_RETRIES = 3
RETRY_DELAY = 5

SAMPLES_PATH = "data/MMLongBench/samples.json"
DOCUMENTS_DIR = "data/MMLongBench/documents"
T0_SELECTIONS_PATH = "outputs/simpledoc_t0/results.json"
PROMPT_FILE = "prompts/doc_qa_prompt_gtpages.txt"
DEFAULT_BUDGETS = [0, 2, 4, 6, 8, 10]
IMAGE_DPI = 150
MAX_TOKENS = 2048


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_prompt():
    with open(PROMPT_FILE, "r", encoding="utf-8") as f:
        return f.read()


def build_messages(question, page_numbers, base64_images, document_summary=""):
    prompt = load_prompt()
    retrieved_str = ", ".join(str(p) for p in page_numbers)
    filled = prompt.format(
        QUESTION=question,
        DOCUMENT_SUMMARY=document_summary,
        RETRIEVED_PAGE_NUMBERS=retrieved_str,
        PAGE_TEXT="",
    )
    content = [{"type": "text", "text": filled}]
    for img_b64 in base64_images:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{img_b64}", "detail": "high"},
        })
    return [{"role": "user", "content": content}]


def postprocess_answer(ori_response):
    if not ori_response:
        return None, "no_response"
    try:
        start = ori_response.index("<answer>") + len("<answer>")
        end = ori_response.index("</answer>") if "</answer>" in ori_response else -1
        ans = ori_response[start:end].strip()
        if ans:
            return ans, "answer"
    except ValueError:
        pass
    try:
        start = ori_response.index("<not_answerable>") + len("<not_answerable>")
        end = ori_response.index("</not_answerable>") if "</not_answerable>" in ori_response else -1
        ans = ori_response[start:end].strip()
        if ans:
            return ans, "not_answerable"
    except ValueError:
        pass
    low = (ori_response or "").lower()
    for marker in ("<not_answerable>", "</not_answerable>"):
        pass
    if "<not_answerable>" in low:
        return "", "not_answerable"
    if "answer:" in low:
        start = low.index("answer:") + len("answer:")
        return ori_response[start:].strip(), "answer"
    return ori_response.strip(), "original"


def call_vlm(client, messages, retries=MAX_RETRIES):
    last_error = None
    for attempt in range(retries + 1):
        try:
            response = client.chat.completions.create(
                model=LLM_MODEL_NAME,
                messages=messages,
                max_tokens=MAX_TOKENS,
                temperature=0.1,
                top_p=0.001,
                extra_body={"repetition_penalty": 1.05},
                timeout=TIMEOUT,
            )
            return response.choices[0].message.content, None
        except Exception as e:
            last_error = str(e)
            if attempt < retries:
                time.sleep(RETRY_DELAY)
    return None, last_error


def find_pdf(doc_id):
    for base in (DOCUMENTS_DIR,
                 "data/MMLongBench/documents" if False else DOCUMENTS_DIR):
        p = os.path.join(base, doc_id)
        if os.path.exists(p):
            return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_file", default=SAMPLES_PATH)
    ap.add_argument("--selections_file", default=T0_SELECTIONS_PATH)
    ap.add_argument("--output_dir", default="outputs/na_budget")
    ap.add_argument("--budgets", default=",".join(str(b) for b in DEFAULT_BUDGETS))
    ap.add_argument("--n_jobs", type=int, default=CONCURRENCY)
    ap.add_argument("--api_key_file", default=".api_key")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    budgets = [int(b) for b in args.budgets.split(",") if b.strip()]
    os.makedirs(args.output_dir, exist_ok=True)

    client = OpenAI(base_url=LLM_SERVER,
                    api_key=open(args.api_key_file).read().strip(),
                    http_client=_no_proxy_client())

    samples = load_json(args.input_file)
    na_samples = [s for s in samples if str(s.get("answer", "")).lower() == "not answerable"]
    print(f"NA samples: {len(na_samples)} (budgets {budgets})")

    selections = load_json(args.selections_file)
    sel_map = {}  # (doc_id, question) -> relevant_pages
    for r in selections:
        inp = r.get("input", {})
        sel_map.setdefault((inp.get("doc_id"), inp.get("question")), r.get("relevant_pages") or [])

    if args.smoke:
        na_samples = na_samples[:3]

    # collect all (sample, budget) tasks
    tasks = []
    for s in na_samples:
        key = (s["doc_id"], s["question"])
        base_pages = sel_map.get(key, [])
        for b in budgets:
            tasks.append((s, b, base_pages[:b]))

    out_files = {b: os.path.join(args.output_dir, f"na_budget_{b}.jsonl")
                 for b in budgets}
    for b in budgets:
        if not os.path.exists(out_files[b]):
            open(out_files[b], "w").close()
    lock = threading.Lock()

    def write(path, rec):
        with lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def process(s, b, pages):
        doc_id, question = s["doc_id"], s["question"]
        rec = {
            "doc_id": doc_id, "question": question,
            "budget": b, "pages_used": pages,
            "is_notanswerable_gt": True,
            "start_time": datetime.now().isoformat(),
        }
        if b == 0 or not pages:
            rec["final_answer"] = "The document does not contain the information needed to answer this question."
            rec["response_type"] = "not_answerable"
            rec["success"] = True
            write(out_files[b], rec)
            return
        pdf_path = find_pdf(doc_id)
        if not pdf_path:
            rec["error"] = "PDF not found"
            rec["success"] = False
            write(out_files[b], rec)
            return
        try:
            base64_images, _ = convert_pdf_pages_to_base64_images(
                pdf_path, [int(p) for p in pages if int(p) > 0], IMAGE_DPI, extract_text=False
            )
            if not base64_images:
                rec["error"] = "No images generated"
                rec["success"] = False
                write(out_files[b], rec)
                return
            messages = build_messages(question, pages, base64_images)
            t0 = time.time()
            raw, err = call_vlm(client, messages)
            rec["elapsed_sec"] = round(time.time() - t0, 1)
            if raw:
                answer, rtype = postprocess_answer(raw)
                rec["final_answer"] = answer
                rec["response_type"] = rtype
                rec["raw_response"] = raw
                rec["success"] = True
            else:
                rec["error"] = err
                rec["success"] = False
            write(out_files[b], rec)
        except Exception as e:
            rec["error"] = repr(e)
            rec["success"] = False
            write(out_files[b], rec)

    done_keys = set()
    for b in budgets:
        try:
            for line in open(out_files[b], encoding="utf-8"):
                line = line.strip()
                if line:
                    r = json.loads(line)
                    done_keys.add((r["doc_id"], r["question"], b))
        except FileNotFoundError:
            pass

    remaining = [(s, b, p) for (s, b, p) in tasks if (s["doc_id"], s["question"], b) not in done_keys]
    print(f"remaining jobs: {len(remaining)} / {len(tasks)}")

    with ThreadPoolExecutor(max_workers=args.n_jobs) as ex:
        futs = [ex.submit(process, s, b, p) for (s, b, p) in remaining]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                fut.result()
            except Exception:
                traceback.print_exc()
            if i % 100 == 0:
                print(f"[{datetime.now().isoformat()}] done {i}/{len(futs)}")
    print("done. outputs:", out_files)


if __name__ == "__main__":
    main()