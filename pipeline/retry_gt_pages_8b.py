"""
Retry failed GT 8B samples. Overwrites failed entries in-place.
"""
import os, sys, json, time
import httpx
from openai import OpenAI
from datetime import datetime
from modules.step03_target_page_qa import convert_pdf_pages_to_base64_images

LLM_SERVER = os.environ.get("LLM_SERVER", "http://192.168.180.190:8000/v1")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_MODEL_NAME = "Qwen/Qwen3-VL-8B-Instruct"
MAX_PAGES = 15
TIMEOUT = 120
MAX_RETRIES = 2
RETRY_DELAY = 10
IMAGE_DPI = 150
MAX_TOKENS = 512
DOCUMENTS_DIR = "data/MMLongBench/documents"
PROMPT_FILE = "prompts/doc_qa_prompt.txt"
OUTPUT_PATH = "outputs/gt_pages_8b_full/results.jsonl"


def load_prompt():
    with open(PROMPT_FILE, "r", encoding="utf-8") as f:
        return f.read()


def parse_evidence_pages(raw):
    if isinstance(raw, list):
        return [int(p) for p in raw]
    if isinstance(raw, str):
        try:
            return [int(p) for p in json.loads(raw)]
        except (json.JSONDecodeError, ValueError, TypeError):
            return []
    return []


def build_messages(question, page_numbers, base64_images):
    prompt = load_prompt()
    retrieved_str = ", ".join(str(p) for p in page_numbers)
    filled = prompt.format(
        QUESTION=question,
        DOCUMENT_SUMMARY="",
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
    if "answer:" in ori_response.lower():
        start = ori_response.lower().index("answer:") + len("answer:")
        return ori_response[start:].strip(), "answer"
    return ori_response.strip(), "original"


def call_vlm(client, messages):
    last_error = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=LLM_MODEL_NAME, messages=messages,
                max_tokens=MAX_TOKENS, temperature=0.1, top_p=0.001,
                extra_body={"repetition_penalty": 1.05}, timeout=TIMEOUT,
            )
            return response.choices[0].message.content, None
        except Exception as e:
            last_error = str(e)
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY)
    return None, last_error


def process_one(sample, client):
    doc_id = sample["doc_id"]
    question = sample["question"]
    evidence_pages = parse_evidence_pages(sample.get("evidence_pages", []))

    if len(evidence_pages) > MAX_PAGES:
        evidence_pages = evidence_pages[:MAX_PAGES]
    evidence_pages = [p for p in evidence_pages if p > 0]

    result = {
        "doc_id": doc_id, "question": question,
        "gt_answer": sample.get("answer", ""), "evidence_pages": evidence_pages,
    }

    if not evidence_pages:
        result["final_answer"] = "The document does not contain the information needed to answer this question."
        result["response_type"] = "not_answerable_empty"
        result["raw_response"] = ""
        result["success"] = True
        result["elapsed_sec"] = 0
        return result

    pdf_path = os.path.join(DOCUMENTS_DIR, doc_id)
    base64_images, _ = convert_pdf_pages_to_base64_images(
        pdf_path, evidence_pages, IMAGE_DPI, extract_text=False
    )

    if not base64_images:
        result["final_answer"] = "The document does not contain the information needed to answer this question."
        result["response_type"] = "not_answerable_empty"
        result["raw_response"] = ""
        result["success"] = True
        result["elapsed_sec"] = 0
        return result

    messages = build_messages(question, evidence_pages, base64_images)
    t0 = time.time()
    raw_response, error = call_vlm(client, messages)
    elapsed = time.time() - t0
    result["elapsed_sec"] = round(elapsed, 1)

    if raw_response:
        answer, response_type = postprocess_answer(raw_response)
        result["final_answer"] = answer
        result["response_type"] = response_type
        result["raw_response"] = raw_response
        result["success"] = True
    else:
        result["error"] = error or "VLM returned None"
        result["success"] = False
        result["final_answer"] = None

    return result


def main():
    # Load all results
    with open(OUTPUT_PATH, "r") as f:
        lines = [json.loads(l) for l in f if l.strip()]

    # Find failed indices
    failed_indices = [i for i, l in enumerate(lines) if not l.get("success")]
    print(f"Total: {len(lines)}, Failed: {len(failed_indices)}")

    if not failed_indices:
        print("All good.")
        return

    # Load samples to get evidence_pages etc.
    with open("data/MMLongBench/samples.json") as f:
        samples = json.load(f)

    client = OpenAI(base_url=LLM_SERVER, api_key=LLM_API_KEY, max_retries=0,
                    http_client=httpx.Client(proxy=None, trust_env=False))

    fixed = 0
    still_fail = 0
    for idx in failed_indices:
        line = lines[idx]
        doc_id = line["doc_id"]
        question = line["question"]

        # Find original sample
        sample = next((s for s in samples if s["doc_id"] == doc_id and s["question"] == question), None)
        if sample is None:
            sample = {"doc_id": doc_id, "question": question, "evidence_pages": line.get("evidence_pages", [])}

        print(f"[{idx+1}/{len(lines)}] {doc_id[:50]}...", end=" ", flush=True)
        result = process_one(sample, client)

        if result.get("success"):
            lines[idx] = result
            fixed += 1
            print(f"OK ({result.get('response_type', '?')})")
        else:
            still_fail += 1
            print(f"STILL FAIL: {result.get('error', '?')[:80]}")

    # Write back
    with open(OUTPUT_PATH, "w") as f:
        for l in lines:
            f.write(json.dumps(l, ensure_ascii=False) + "\n")

    new_fails = sum(1 for l in lines if not l.get("success"))
    print(f"\nDone. Fixed: {fixed}, Still fail: {still_fail}, Total fails now: {new_fails}")


if __name__ == "__main__":
    main()
