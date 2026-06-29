"""
NA-Fix Experiment: Replace VLM QA prompt with answerability-aware version.

Uses SimpleDoc+ retrieval logic (caar_round1_retrieval), then single-round QA
with a new prompt that explicitly requires the VLM to judge answerability first.

Outputs results in standard format for eval comparison.
Records [ANSWERABLE]/[NOT ANSWERABLE] judgment for each sample.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import random
import re
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.openai_helper import initialize_client as _init_openai_client
from modules.step03_target_page_qa import (
    convert_pdf_pages_to_base64_images,
    query_llm_with_images,
    postprocess_answer,
)
from modules.simpledoc_plus.caar import (
    _normalize_pages,
    caar_round1_retrieval,
)
from modules.step02_page_retrieval import (
    query_llm_for_page_retrieval,
    extract_relevant_pages,
    extract_document_summary,
)


# ---------------------------------------------------------------------------
# Arg parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="NA-Fix QA experiment")

    p.add_argument("--input_file", default="data/MMLongBench/samples.json")
    p.add_argument("--output_file", default="outputs/na_fix/results_na_fix_100.json")
    p.add_argument("--summaries_dir", default="data/MMLongBench/summary/qwen25_32b/summaries")
    p.add_argument("--data_base_path", default="data/MMLongBench/documents")
    p.add_argument("--query_top_pages_file",
                   default="data/MMLongBench/query_top_pages/top_pages_k30_full.json")

    p.add_argument("--retrieval_model", default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--retrieval_base_url", default="http://192.168.180.190:8000/v1")
    p.add_argument("--retrieval_api_key_file", default=".api_key")
    p.add_argument("--retrieval_prompt_file", default="prompts/page_retrieval_prompt.txt")
    p.add_argument("--max_tokens_retrieval", type=int, default=4096)
    p.add_argument("--max_page_retrieval", type=int, default=30)
    p.add_argument("--retrieval_timeout", type=float, default=120.0)

    p.add_argument("--qa_model", default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--qa_base_url", default="http://192.168.180.190:8000/v1")
    p.add_argument("--qa_api_key_file", default=".api_key")
    p.add_argument("--qa_prompt_file", default="prompts/doc_qa_na_fix_v1.txt",
                   help="Path to NA-aware QA prompt")
    p.add_argument("--max_tokens_qa", type=int, default=2048)
    p.add_argument("--qa_timeout", type=float, default=300.0)

    p.add_argument("--image_dpi", type=int, default=150)
    p.add_argument("--extract_text", action="store_true", default=False)
    p.add_argument("--text_only", action="store_true", default=False)
    p.add_argument("--max_pages", type=int, default=25)
    p.add_argument("--cache_seed", type=int, default=42)

    p.add_argument("--subsample", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)

    return p.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _read_api_key(filepath: str, *, key_name: str = "RETRIEVAL_API_KEY") -> str:
    if not os.path.exists(filepath):
        return ""
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read().strip()
    for line in content.splitlines():
        line = line.strip()
        if line.startswith(f"{key_name}="):
            return line.split("=", 1)[1].strip()
    for prefix in ("RETRIEVAL_API_KEY", "LLM_API_KEY", "EVAL_LLM_API_KEY"):
        for line in content.splitlines():
            if line.strip().startswith(f"{prefix}="):
                return line.strip().split("=", 1)[1].strip()
    for line in content.splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" not in line:
            return line
    return ""


def _init_client(base_url: str, api_key_file: str, model: str, timeout: float = 120.0):
    from utils.openai_helper import _OpenAICompatWrapper
    api_key = _read_api_key(api_key_file, key_name="LLM_API_KEY")
    config = [{
        "model": model,
        "base_url": base_url,
        "api_key": api_key,
        "api_type": "openai",
        "price": [0.08 / 1000, 0.24 / 1000],
    }]
    if timeout:
        config[0]["timeout"] = timeout
    return _OpenAICompatWrapper(config_list=config)


def _load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_summary(doc_id: str, summaries_dir: str) -> dict:
    path = os.path.join(summaries_dir, f"{doc_id}.json")
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("pages", {})


def _load_query_top_pages_cache(path: str) -> dict:
    if not path or not os.path.exists(path):
        return {}
    payload = _load_json(path)
    entries = payload.get("entries", payload)
    cache: dict = {}
    if isinstance(entries, dict):
        for key, value in entries.items():
            if isinstance(value, dict):
                top_pages = value.get("top_pages", [])
            else:
                top_pages = value
            if isinstance(top_pages, list):
                cache[key] = [int(p) for p in top_pages if int(p) > 0]
    return cache


def _detect_answerability(raw_response: str) -> str:
    """Detect whether the VLM judged the question as answerable or not.

    Returns 'ANSWERABLE', 'NOT_ANSWERABLE', or 'UNCLEAR'.
    """
    if not raw_response:
        return "UNCLEAR"

    text = raw_response.strip()

    # Exact match for "Not answerable"
    if re.match(r'^Not answerable\s*$', text, re.IGNORECASE):
        return "NOT_ANSWERABLE"

    # Check if response starts with "Not answerable"
    if re.match(r'^Not answerable', text, re.IGNORECASE):
        return "NOT_ANSWERABLE"

    # Check for "not answerable" anywhere in a short response
    if len(text) < 200 and re.search(r'\bnot\s+answerable\b', text, re.IGNORECASE):
        return "NOT_ANSWERABLE"

    # Check for old-style <not_answerable> tags from original prompt patterns
    if '<not_answerable>' in text.lower():
        return "NOT_ANSWERABLE"

    # If there's a substantive answer, it's answerable
    if len(text) > 10:
        return "ANSWERABLE"

    return "UNCLEAR"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args_raw = parse_args()
    args = SimpleNamespace(**vars(args_raw))

    random.seed(args.seed)

    print(f"NA-Fix Experiment: using prompt = {args.qa_prompt_file}")

    samples = _load_json(args.input_file)
    if args.subsample:
        samples = samples[: args.subsample]
    print(f"Processing {len(samples)} samples")

    query_top_pages_cache = _load_query_top_pages_cache(args.query_top_pages_file)
    print(f"Loaded {len(query_top_pages_cache)} query->top-pages cache entries")

    retrieval_client = _init_client(
        args.retrieval_base_url, args.retrieval_api_key_file,
        args.retrieval_model, args.retrieval_timeout,
    )
    qa_client = _init_client(
        args.qa_base_url, args.qa_api_key_file,
        args.qa_model, args.qa_timeout,
    )

    # Resume support
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    done = set()
    all_results = []
    if os.path.exists(args.output_file):
        try:
            existing = json.loads(open(args.output_file, "r", encoding="utf-8").read())
            if isinstance(existing, list):
                all_results = existing
                done = {
                    r.get("input", {}).get("doc_id", "")
                    + r.get("input", {}).get("question", "")
                    for r in existing if isinstance(r, dict)
                }
        except Exception:
            pass

    # Stats
    stats = {"ANSWERABLE": 0, "NOT_ANSWERABLE": 0, "UNCLEAR": 0}
    na_correct = 0    # said not answerable, GT is NA
    na_wrong = 0      # said not answerable, GT is not NA
    answered_na = 0   # gave answer, GT is NA (false positive)

    # Build GT lookup
    gt_lookup = {}
    for s in _load_json(args.input_file):
        gt_lookup[(s["doc_id"], s["question"])] = s.get("answer", "")

    for i, sample in enumerate(samples):
        doc_id = sample["doc_id"]
        question = sample["question"]

        sample_uid = doc_id + question
        if sample_uid in done:
            continue

        print(f"\n[NA-Fix {i+1}/{len(samples)}] {doc_id[:60]}...")
        print(f"  Q: {question[:120]}")

        page_summaries = _load_summary(doc_id, args.summaries_dir)

        # --- Retrieval (same as SimpleDoc+ round 1) ---
        r1_pages, r1_doc_summary, r1_cached_topk, r1_raw_resp = caar_round1_retrieval(
            doc_id, question, page_summaries, query_top_pages_cache,
            retrieval_client, args.retrieval_model, args.retrieval_prompt_file,
            args.max_tokens_retrieval, args.max_page_retrieval,
            retrieval_timeout=args.retrieval_timeout,
        )

        if not r1_pages:
            print("  [SKIP] No pages retrieved")
            result = {
                "input": {"doc_id": doc_id, "question": question},
                "final_answer": "",
                "response_type": "no_pages",
                "answerability": "UNCLEAR",
                "pages": [],
            }
            all_results.append(result)
            _save_results(args.output_file, all_results)
            continue

        print(f"  Pages: {r1_pages[:10]}{'...' if len(r1_pages) > 10 else ''} ({len(r1_pages)} total)")

        # --- QA with NA-aware prompt ---
        pdf_path = os.path.join(args.data_base_path, doc_id)

        try:
            base64_images, _ = convert_pdf_pages_to_base64_images(
                pdf_path, r1_pages[:args.max_pages], args.image_dpi, extract_text=False
            )
        except Exception as exc:
            result = {
                "input": {"doc_id": doc_id, "question": question},
                "final_answer": "",
                "response_type": "error",
                "answerability": "UNCLEAR",
                "pages": r1_pages[:args.max_pages],
                "error": str(exc),
            }
            all_results.append(result)
            _save_results(args.output_file, all_results)
            continue

        if not base64_images:
            result = {
                "input": {"doc_id": doc_id, "question": question},
                "final_answer": "",
                "response_type": "no_images",
                "answerability": "UNCLEAR",
                "pages": r1_pages[:args.max_pages],
            }
            all_results.append(result)
            _save_results(args.output_file, all_results)
            continue

        raw = query_llm_with_images(
            question,
            base64_images,
            args.qa_model,
            qa_client,
            args.max_tokens_qa,
            args.qa_prompt_file,
            r1_pages[:args.max_pages],
            [],
            r1_doc_summary,
            args=args,
        )

        # Detect answerability
        answerability = _detect_answerability(raw or "")
        stats[answerability] += 1

        # Track NA accuracy
        gt_answer = gt_lookup.get((doc_id, question), "")
        is_na_gt = (gt_answer == "Not answerable")

        if answerability == "NOT_ANSWERABLE":
            if is_na_gt:
                na_correct += 1
            else:
                na_wrong += 1
        elif answerability == "ANSWERABLE" and is_na_gt:
            answered_na += 1

        # Format answer
        if raw:
            answer, rtype = postprocess_answer(raw)
            if isinstance(answer, (tuple, list)):
                answer = "; ".join(str(x) for x in answer if x)
            if not isinstance(answer, str):
                answer = str(answer) if answer else ""
        else:
            answer, rtype = "", "no_response"

        print(f"  [{answerability}] [{rtype}] {answer[:100] if answer else '<empty>'}")

        result = {
            "input": {"doc_id": doc_id, "question": question},
            "final_answer": answer or raw or "",
            "response_type": rtype,
            "answerability": answerability,
            "pages": r1_pages[:args.max_pages],
            "document_summary": r1_doc_summary[:200] if r1_doc_summary else "",
        }
        all_results.append(result)
        _save_results(args.output_file, all_results)

    # Summary
    print(f"\n{'='*60}")
    print(f"NA-Fix complete: {len(all_results)} samples")
    print(f"  ANSWERABLE:     {stats['ANSWERABLE']}")
    print(f"  NOT_ANSWERABLE: {stats['NOT_ANSWERABLE']}")
    print(f"  UNCLEAR:        {stats['UNCLEAR']}")
    print(f"  NA GT correct:  {na_correct} (said NA, GT is NA)")
    print(f"  NA GT wrong:    {na_wrong} (said NA, GT is NOT NA)")
    print(f"  Answered on NA: {answered_na} (gave answer, GT is NA)")
    print(f"  Results saved to {args.output_file}")
    print(f"{'='*60}")


def _save_results(path, results):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
