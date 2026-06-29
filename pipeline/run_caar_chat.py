"""
CAAR: Confidence-Aware Active Retrieval — standalone two-round pipeline.

Compares:
  R1  = standard SimpleDoc retrieval + QA
  CAAR = R1 + verifier check → sub-queries → round-2 retrieval (RRF) → QA2

Output per sample includes both R1 and CAAR answers for ablation analysis.
"""

import argparse
import hashlib
import json
import os
import sys
import random
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.openai_helper import initialize_client as _init_openai_client
from modules.step03_target_page_qa import (
    convert_pdf_pages_to_base64_images,
    query_llm_with_images,
    postprocess_answer,
)
from modules.simpledoc_plus.verifier import PostHocVerifier
from modules.simpledoc_plus.caar import (
    CAAREngine,
    extract_missing_clue_tags,
    caar_round1_retrieval,
    _normalize_pages,
)


# ---------------------------------------------------------------------------
# Arg parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="CAAR two-round retrieval experiment")

    # Data
    p.add_argument("--input_file", default="data/MMLongBench/samples.json")
    p.add_argument("--output_file", default="outputs/caar/results.json")
    p.add_argument("--summaries_dir", default="data/MMLongBench/summary/qwen25_32b/summaries")
    p.add_argument("--data_base_path", default="data/MMLongBench/documents")
    p.add_argument("--query_top_pages_file",
                   default="data/MMLongBench/query_top_pages/top_pages_k30_full.json")

    # Retrieval model (zcjgpt3 text LLM for page selection)
    p.add_argument("--retrieval_model", default="zcjgpt3")
    p.add_argument("--retrieval_base_url", default="http://61.172.169.173:10883/v1")
    p.add_argument("--retrieval_api_key_file", default=".env.local")
    p.add_argument("--retrieval_prompt_file", default="prompts/page_retrieval_prompt.txt")
    p.add_argument("--max_tokens_retrieval", type=int, default=32768)
    p.add_argument("--max_page_retrieval", type=int, default=30)
    p.add_argument("--retrieval_timeout", type=float, default=120.0)

    # QA model (VLM)
    p.add_argument("--qa_model", default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--qa_base_url", default="http://192.168.180.190:8000/v1")
    p.add_argument("--qa_api_key_file", default=".api_key")
    p.add_argument("--qa_prompt_file", default="prompts/doc_qa_prompt.txt")
    p.add_argument("--max_tokens_qa", type=int, default=2048)
    p.add_argument("--qa_timeout", type=float, default=300.0)

    # Common
    p.add_argument("--image_dpi", type=int, default=150)
    p.add_argument("--extract_text", action="store_true", default=True)
    p.add_argument("--text_only", action="store_true", default=False)
    p.add_argument("--max_pages", type=int, default=25)
    p.add_argument("--cache_seed", type=int, default=42)

    # CAAR
    p.add_argument("--enable_caar", dest="enable_caar", action="store_true", default=True)
    p.add_argument("--disable_caar", dest="enable_caar", action="store_false")
    p.add_argument("--caar_rrf_k", type=int, default=60)
    p.add_argument("--caar_max_subqueries", type=int, default=3)
    p.add_argument("--caar_max_rounds", type=int, default=2)

    # Verifier
    p.add_argument("--enable_verifier", action="store_true", default=True)
    p.add_argument("--verifier_mode", default="score_based",
                   choices=["none", "rule_based", "score_based"])
    p.add_argument("--verifier_insufficient_threshold", type=float, default=0.70)
    p.add_argument("--verifier_conflict_threshold", type=float, default=0.85)
    p.add_argument("--verifier_answerable_threshold", type=float, default=0.40)

    # Run control
    p.add_argument("--subsample", type=int, default=None)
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
    # Priority 1: look for the specific key_name in .env.local format
    for line in content.splitlines():
        line = line.strip()
        if line.startswith(f"{key_name}="):
            val = line.split("=", 1)[1].strip()
            if val:
                return val
    # Priority 2: search any known key (RETRIEVAL_API_KEY, LLM_API_KEY, EVAL_LLM_API_KEY)
    for prefix in ("RETRIEVAL_API_KEY", "LLM_API_KEY", "EVAL_LLM_API_KEY"):
        if prefix == key_name:
            continue  # already searched above
        for line in content.splitlines():
            line = line.strip()
            if line.startswith(f"{prefix}="):
                val = line.split("=", 1)[1].strip()
                if val:
                    return val
    # Priority 3: simple file format (single-line key)
    for line in content.splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" not in line:
            return line
    return ""


def _init_retrieval_client(args):
    """Initialize a client for the retrieval LLM (zcjgpt3)."""
    from autogen import OpenAIWrapper
    api_key = _read_api_key(args.retrieval_api_key_file, key_name="RETRIEVAL_API_KEY")
    config_list = [{
        "model": args.retrieval_model,
        "base_url": args.retrieval_base_url,
        "api_key": api_key,
        "api_type": "openai",
        "price": [0.08 / 1000, 0.24 / 1000],
    }]
    if getattr(args, "retrieval_timeout", None):
        config_list[0]["timeout"] = args.retrieval_timeout
    return OpenAIWrapper(config_list=config_list)


def _init_qa_client(args):
    """Initialize a client for the QA VLM (Qwen3-VL)."""
    from autogen import OpenAIWrapper
    api_key = _read_api_key(args.qa_api_key_file, key_name="LLM_API_KEY")
    config_list = [{
        "model": args.qa_model,
        "base_url": args.qa_base_url,
        "api_key": api_key,
        "api_type": "openai",
        "price": [0.08 / 1000, 0.24 / 1000],
    }]
    if getattr(args, "qa_timeout", None):
        config_list[0]["timeout"] = args.qa_timeout
    return OpenAIWrapper(config_list=config_list)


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


# ---------------------------------------------------------------------------
# QA call
# ---------------------------------------------------------------------------

def run_qa(
    doc_id: str,
    question: str,
    pages: list[int],
    args,
    qa_client,
    document_summary: str = "",
) -> dict:
    """Run VLM QA on selected pages. Returns {answer, response_type, raw_response}."""
    pdf_path = os.path.join(args.data_base_path, doc_id)

    try:
        base64_images, _ = convert_pdf_pages_to_base64_images(
            pdf_path, pages, args.image_dpi, extract_text=False
        )
    except Exception as exc:
        return {"answer": "", "response_type": "error", "raw_response": "", "error": str(exc)}

    if not base64_images:
        return {"answer": "", "response_type": "no_pages", "raw_response": "", "error": "no images"}

    raw = query_llm_with_images(
        question,
        base64_images,
        args.qa_model,
        qa_client,
        args.max_tokens_qa,
        args.qa_prompt_file,
        pages,
        [],  # page_texts
        document_summary,
        args=args,
    )

    if raw:
        answer, rtype = postprocess_answer(raw)
        # postprocess_answer may return a tuple for query_update type
        if isinstance(answer, (tuple, list)):
            # (answer_text, notes) → join as string
            answer = "; ".join(str(x) for x in answer if x)
        if not isinstance(answer, str):
            answer = str(answer) if answer else ""
    else:
        answer, rtype, raw = "", "no_response", ""

    return {"answer": answer or "", "response_type": rtype, "raw_response": raw or ""}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args_raw = parse_args()
    args = SimpleNamespace(**vars(args_raw))

    random.seed(args.seed)

    # Load data
    samples = _load_json(args.input_file)
    if args.subsample:
        samples = samples[: args.subsample]

    # Load caches
    query_top_pages_cache = _load_query_top_pages_cache(args.query_top_pages_file)
    print(f"Loaded {len(query_top_pages_cache)} query→top-pages cache entries")

    # Init clients
    retrieval_client = _init_retrieval_client(args)
    qa_client = _init_qa_client(args)

    # Init engine and verifier
    caar = CAAREngine(args)
    verifier = PostHocVerifier(args)

    # Resume support
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    done = set()
    all_results = []
    if os.path.exists(args.output_file):
        try:
            existing = json.loads(open(args.output_file, "r", encoding="utf-8").read())
            if isinstance(existing, list):
                all_results = existing
                done = {r.get("input", {}).get("doc_id", "") + r.get("input", {}).get("question", "")
                        for r in existing if isinstance(r, dict)}
        except Exception:
            pass

    for i, sample in enumerate(samples):
        doc_id = sample["doc_id"]
        question = sample["question"]

        sample_uid = doc_id + question
        if sample_uid in done:
            continue

        print(f"\n[CAAR {i+1}/{len(samples)}] {doc_id[:60]}...")
        print(f"  Q: {question[:120]}")

        page_summaries = _load_summary(doc_id, args.summaries_dir)

        # ---- Round 1 Retrieval ----
        r1_pages, r1_doc_summary, r1_cached_topk, r1_raw_resp = caar_round1_retrieval(
            doc_id, question, page_summaries, query_top_pages_cache,
            retrieval_client, args.retrieval_model, args.retrieval_prompt_file,
            args.max_tokens_retrieval, args.max_page_retrieval,
            retrieval_timeout=args.retrieval_timeout,
        )
        print(f"  R1 pages: {r1_pages[:10]}{'...' if len(r1_pages) > 10 else ''} ({len(r1_pages)} total)")

        if not r1_pages:
            print("  [SKIP] No R1 pages retrieved")
            result = {
                "input": {"doc_id": doc_id, "question": question},
                "r1_pages": [], "r1_answer": "", "r1_response_type": "no_pages",
                "caar_triggered": False, "caar_pages": [], "caar_answer": "",
                "final_answer": "", "verifier_signals": {}, "verifier_scores": {},
            }
            all_results.append(result)
            _save_results(args.output_file, all_results)
            continue

        # ---- Round 1 QA ----
        r1_qa = run_qa(doc_id, question, r1_pages[:args.max_pages], args, qa_client, r1_doc_summary)
        print(f"  R1 QA: [{r1_qa['response_type']}] {r1_qa['answer'][:100]}...")

        # ---- Verifier ----
        decision = verifier.decide(
            question=question,
            qa_candidate_answer=r1_qa["answer"],
            qa_response_type=r1_qa["response_type"],
            qa_raw_response=r1_qa["raw_response"],
            qa_input_pages=r1_pages,
            page_scores={str(p): 1.0 / (i + 1) for i, p in enumerate(r1_pages)},
            page_summaries=page_summaries,
            document_summary=r1_doc_summary,
        )

        # ---- CAAR Round 2 (if needed) ----
        caar_triggered = False
        caar_pages: list[int] = []
        caar_qa: dict = {"answer": "", "response_type": "", "raw_response": ""}
        missing_clues: list[str] = []
        sub_queries: list[str] = []

        if caar.should_do_round2(decision["verifier_signals"], decision["verifier_scores"]):
            caar_triggered = True
            missing_clues = extract_missing_clue_tags(
                question, r1_qa["answer"], decision["verifier_signals"]
            )
            print(f"  [CAAR] Triggered — {len(missing_clues)} missing clues:")
            for c in missing_clues[:3]:
                print(f"    - {c}")

            caar_pages, sub_queries, _ = caar.do_round2_retrieval(
                question, r1_pages, missing_clues, page_summaries,
                retrieval_client, args.retrieval_model, args.retrieval_prompt_file,
                args.max_tokens_retrieval, args.max_pages,
                retrieval_timeout=args.retrieval_timeout,
            )
            print(f"  R2 pages (RRF merged): {caar_pages[:10]}{'...' if len(caar_pages) > 10 else ''} ({len(caar_pages)} total)")
            print(f"  Sub-queries: {sub_queries}")

            if caar_pages and caar_pages != r1_pages:
                caar_qa = run_qa(doc_id, question, caar_pages[:args.max_pages], args, qa_client, r1_doc_summary)
                print(f"  CAAR QA: [{caar_qa['response_type']}] {caar_qa['answer'][:100]}...")
                # Fallback to R1 if CAAR QA produced no usable answer
                if (not caar_qa["answer"] or caar_qa["response_type"] in ("no_response", "query_update", "error", "fallback")):
                    print(f"  [CAAR] QA2 returned {caar_qa['response_type']}, falling back to R1")
                    caar_qa = r1_qa
            else:
                print("  [CAAR] R2 produced same/no pages, skipping QA2")
                caar_qa = r1_qa
        else:
            print(f"  [CAAR] Not triggered (insufficient_score={decision['verifier_scores'].get('insufficient_score', 0):.3f} < threshold={caar.verifier_insufficient_threshold})")

        # ---- Result ----
        final_answer = caar_qa["answer"] if caar_triggered and caar_qa["answer"] else r1_qa["answer"]

        result = {
            "input": {"doc_id": doc_id, "question": question},
            "r1_pages": r1_pages,
            "r1_answer": r1_qa["answer"],
            "r1_response_type": r1_qa["response_type"],
            "r1_raw_response": r1_qa["raw_response"],
            "caar_triggered": caar_triggered,
            "missing_clues": missing_clues,
            "sub_queries": sub_queries,
            "caar_pages": caar_pages,
            "caar_answer": caar_qa["answer"],
            "caar_response_type": caar_qa.get("response_type", ""),
            "final_answer": final_answer,
            "verifier_signals": decision.get("verifier_signals", {}),
            "verifier_scores": decision.get("verifier_scores", {}),
        }
        all_results.append(result)
        _save_results(args.output_file, all_results)

        print(f"  Final: {'CAAR' if caar_triggered else 'R1'} answer: {final_answer[:100]}...")

    print(f"\nDone. {len(all_results)} results saved to {args.output_file}")


def _save_results(path, results):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
