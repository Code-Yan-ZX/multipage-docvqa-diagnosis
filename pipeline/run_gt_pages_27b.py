"""
GT Pages experiment for 27B VLM (zcj-vl3).
No retrieval, no page selection LLM, no iterative refinement.
Direct VLM QA with ground-truth evidence pages.

Usage:
  # Smoke test first
  python -u pipeline/run_gt_pages_27b.py --smoke_test

  # Full run
  python -u pipeline/run_gt_pages_27b.py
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
from modules.step03_target_page_qa import convert_pdf_pages_to_base64_images

# ── Config ──────────────────────────────────────────────────────────
LLM_SERVER = os.environ.get("LLM_SERVER", "http://61.172.169.173:10887/v1")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_MODEL_NAME = "zcj-vl3"
CONCURRENCY = 2
TIMEOUT = 120
MAX_RETRIES = 2
RETRY_DELAY = 10

SAMPLES_PATH = "data/MMLongBench/samples.json"
DOCUMENTS_DIR = "data/MMLongBench/documents"
OUTPUT_DIR = "outputs/gt_pages_27b"
PROMPT_FILE = "prompts/doc_qa_prompt.txt"
IMAGE_DPI = 150
MAX_TOKENS = 2048
MAX_PAGES = 20


def load_samples():
    with open(SAMPLES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_prompt():
    with open(PROMPT_FILE, "r", encoding="utf-8") as f:
        return f.read()


def parse_evidence_pages(raw):
    """Parse evidence_pages field (can be JSON string or list)."""
    if isinstance(raw, list):
        return [int(p) for p in raw]
    if isinstance(raw, str):
        try:
            return [int(p) for p in json.loads(raw)]
        except (json.JSONDecodeError, ValueError, TypeError):
            return []
    return []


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
            "image_url": {
                "url": f"data:image/png;base64,{img_b64}",
                "detail": "high",
            },
        })

    return [{"role": "user", "content": content}]


def postprocess_answer(ori_response):
    """Extract answer from VLM response. Same logic as step03_target_page_qa."""
    if not ori_response:
        return None, "no_response"

    # <answer>
    try:
        start = ori_response.index("<answer>") + len("<answer>")
        end = ori_response.index("</answer>") if "</answer>" in ori_response else -1
        ans = ori_response[start:end].strip()
        if ans:
            return ans, "answer"
    except ValueError:
        pass

    # <not_answerable>
    try:
        start = ori_response.index("<not_answerable>") + len("<not_answerable>")
        end = ori_response.index("</not_answerable>") if "</not_answerable>" in ori_response else -1
        ans = ori_response[start:end].strip()
        if ans:
            return ans, "not_answerable"
    except ValueError:
        pass

    # fallback: "Answer:"
    if "answer:" in ori_response.lower():
        start = ori_response.lower().index("answer:") + len("answer:")
        return ori_response[start:].strip(), "answer"

    return ori_response.strip(), "original"


def call_vlm(client, messages, retries=MAX_RETRIES):
    """Call VLM with retry on transient failures."""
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


def process_sample(sample, client, output_path, lock):
    """Process one sample: load images, call VLM, parse answer, save."""
    doc_id = sample["doc_id"]
    question = sample["question"]
    evidence_pages = parse_evidence_pages(sample.get("evidence_pages", []))

    # Enforce max_pages
    if len(evidence_pages) > MAX_PAGES:
        evidence_pages = evidence_pages[:MAX_PAGES]

    result = {
        "doc_id": doc_id,
        "question": question,
        "gt_answer": sample.get("answer", ""),
        "evidence_pages": evidence_pages,
        "start_time": datetime.now().isoformat(),
    }

    try:
        pdf_path = os.path.join(DOCUMENTS_DIR, doc_id)
        if not os.path.exists(pdf_path):
            result["error"] = f"PDF not found: {pdf_path}"
            result["success"] = False
            result["retries"] = 0
            _append_result(result, output_path, lock)
            return result

        base64_images, _ = convert_pdf_pages_to_base64_images(
            pdf_path, evidence_pages, IMAGE_DPI, extract_text=False
        )

        if not base64_images:
            result["error"] = "No images generated"
            result["success"] = False
            result["retries"] = 0
            _append_result(result, output_path, lock)
            return result

        messages = build_messages(question, evidence_pages, base64_images)

        # Retry loop inside call_vlm
        t0 = time.time()
        raw_response, error = call_vlm(client, messages)
        elapsed = time.time() - t0

        result["elapsed_sec"] = round(elapsed, 1)

        if raw_response:
            answer, response_type = postprocess_answer(raw_response)
            result["final_answer"] = answer
            result["response_type"] = response_type
            result["raw_response"] = raw_response  # save for debugging
            result["success"] = True
            # Infer retries: call_vlm uses MAX_RETRIES attempts
        else:
            result["error"] = error or "VLM returned None"
            result["success"] = False
            result["final_answer"] = None

    except Exception as e:
        result["error"] = str(e)
        result["success"] = False
        result["final_answer"] = None

    result["end_time"] = datetime.now().isoformat()
    _append_result(result, output_path, lock)
    return result


def _append_result(result, output_path, lock):
    """Thread-safe append of one result to JSONL file."""
    with lock:
        with open(output_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")


def load_completed(output_path):
    """Return set of doc_ids already processed."""
    if not os.path.exists(output_path):
        return set()
    completed = set()
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                completed.add(r["doc_id"])
            except json.JSONDecodeError:
                continue
    return completed


def smoke_test():
    """Run 5 samples and print results for manual verification."""
    print("=" * 60)
    print("SMOKE TEST — 5 samples")
    print("=" * 60)

    samples = load_samples()
    client = OpenAI(base_url=LLM_SERVER, api_key=LLM_API_KEY, max_retries=0,
                    http_client=httpx.Client(proxy=None, trust_env=False))

    smoke_samples = samples[:5]
    smoke_output = os.path.join(OUTPUT_DIR, "smoke_test.jsonl")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Clear smoke test output
    with open(smoke_output, "w") as f:
        f.write("")

    lock = threading.Lock()

    for i, sample in enumerate(smoke_samples):
        print(f"\n[{i+1}/5] doc_id={sample['doc_id']}  question={sample['question'][:80]}...")
        result = process_sample(sample, client, smoke_output, lock)
        status = "OK" if result.get("success") else f"FAIL: {result.get('error', '?')}"
        print(f"  -> {status}")
        if result.get("final_answer"):
            print(f"     answer: {str(result['final_answer'])[:200]}")

    print(f"\nSmoke test results saved to {smoke_output}")
    print("Review the answers above. If they look correct, run without --smoke_test for full 1073.")


def run_full():
    """Run full 1073 samples with concurrency=2."""
    samples = load_samples()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, "results.jsonl")

    # Resume
    completed = load_completed(output_path)
    pending = [s for s in samples if s["doc_id"] not in completed]
    print(f"Total: {len(samples)}, Completed: {len(completed)}, Pending: {len(pending)}")

    if not pending:
        print("All done.")
        return

    lock = threading.Lock()
    success_count = [0]
    fail_count = [0]
    count_lock = threading.Lock()
    t_start = datetime.now()

    def _run(sample):
        client = OpenAI(base_url=LLM_SERVER, api_key=LLM_API_KEY, max_retries=0,
                    http_client=httpx.Client(proxy=None, trust_env=False))
        result = process_sample(sample, client, output_path, lock)
        with count_lock:
            if result.get("success"):
                success_count[0] += 1
            else:
                fail_count[0] += 1
            done = success_count[0] + fail_count[0]
            elapsed = (datetime.now() - t_start).total_seconds()
            rate = done / elapsed * 60 if elapsed > 0 else 0
            print(f"[{datetime.now().strftime('%H:%M:%S')}] {done}/{len(pending)} "
                  f"ok={success_count[0]} fail={fail_count[0]} "
                  f"({rate:.1f}/min) | {result.get('doc_id', '?')[:50]}")
        return result

    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        futures = {pool.submit(_run, s): s for s in pending}
        for f in as_completed(futures):
            try:
                f.result()
            except Exception as e:
                print(f"Worker crash: {e}")

    print(f"\nDone. Results: {output_path}")
    print(f"Success: {success_count[0]}, Failed: {fail_count[0]}")


def main():
    parser = argparse.ArgumentParser(description="GT Pages 27B VLM experiment")
    parser.add_argument("--smoke_test", action="store_true", help="Run 5-sample smoke test first")
    args = parser.parse_args()

    if args.smoke_test:
        smoke_test()
    else:
        run_full()


if __name__ == "__main__":
    main()
