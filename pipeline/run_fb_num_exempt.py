"""
FB + Number Exemption: Feedback Loop with number-in-page exemption gate.

Same as Feedback Loop but verifier has number_exemption enabled:
If the VLM answer contains a number that appears in any retrieved page's text,
the verifier overrides "Retry" -> "Success", skipping unnecessary retrieval rounds.
"""

from __future__ import annotations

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
from modules.simpledoc_plus.feedback_verifier import FeedbackVerifier
from modules.simpledoc_plus.query_rewriter import QueryRewriter
from modules.simpledoc_plus.evidence_aggregator import EvidenceAggregator
from modules.simpledoc_plus.soft_verifier import SoftVerifier
from modules.simpledoc_plus.conflict_detector import ConflictDetector
from modules.simpledoc_plus.caar import (
    _normalize_pages,
    rrf_merge,
    caar_round1_retrieval,
)
from modules.step02_page_retrieval import (
    query_llm_for_page_retrieval,
    extract_relevant_pages,
    extract_document_summary,
)
from utils.remote_embedding_client import RemoteColQwenClient


# ---------------------------------------------------------------------------
# Arg parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Feedback Loop retrieval-QA experiment")

    # Data
    p.add_argument("--input_file", default="data/MMLongBench/samples.json")
    p.add_argument("--output_file", default="outputs/fb_num_exempt/results.json")
    p.add_argument("--summaries_dir", default="data/MMLongBench/summary/qwen25_32b/summaries")
    p.add_argument("--data_base_path", default="data/MMLongBench/documents")
    p.add_argument("--query_top_pages_file",
                   default="data/MMLongBench/query_top_pages/top_pages_k30_full.json")

    # Retrieval model (Qwen3-VL-8B for everything: retrieval + QA + verification)
    p.add_argument("--retrieval_model", default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--retrieval_base_url", default="http://192.168.180.190:8000/v1")
    p.add_argument("--retrieval_api_key_file", default=".api_key")
    p.add_argument("--retrieval_prompt_file", default="prompts/page_retrieval_prompt.txt")
    p.add_argument("--max_tokens_retrieval", type=int, default=4096)
    p.add_argument("--max_page_retrieval", type=int, default=30)
    p.add_argument("--retrieval_timeout", type=float, default=120.0)

    # QA model (VLM)
    p.add_argument("--qa_model", default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--qa_base_url", default="http://192.168.180.190:8000/v1")
    p.add_argument("--qa_api_key_file", default=".api_key")
    p.add_argument("--qa_prompt_file", default="prompts/doc_qa_prompt_nothinking.txt")
    p.add_argument("--max_tokens_qa", type=int, default=2048)
    p.add_argument("--qa_timeout", type=float, default=300.0)

    # Common
    p.add_argument("--image_dpi", type=int, default=150)
    p.add_argument("--extract_text", action="store_true", default=True)
    p.add_argument("--text_only", action="store_true", default=False)
    p.add_argument("--max_pages", type=int, default=25)
    p.add_argument("--cache_seed", type=int, default=42)

    # Feedback Loop
    p.add_argument("--enable_feedback_loop", dest="enable_feedback_loop",
                   action="store_true", default=True)
    p.add_argument("--disable_feedback_loop", dest="enable_feedback_loop",
                   action="store_false")
    p.add_argument("--fb_max_iter", type=int, default=2,
                   help="Max feedback loop iterations (1 + fb_max_iter rounds of retry)")
    p.add_argument("--fb_max_subqueries", type=int, default=3)
    p.add_argument("--fb_rrf_k", type=int, default=60)
    p.add_argument("--fb_verifier_prompt_file", default="prompts/feedback_verifier_prompt.txt")
    p.add_argument("--fb_rewriter_prompt_file", default="prompts/query_rewriter_prompt.txt")

    # Verifier
    p.add_argument("--enable_verifier", action="store_true", default=True)
    p.add_argument("--verifier_mode", default="score_based",
                   choices=["none", "rule_based", "score_based"])
    p.add_argument("--verifier_insufficient_threshold", type=float, default=0.70)
    p.add_argument("--verifier_conflict_threshold", type=float, default=0.85)
    p.add_argument("--verifier_answerable_threshold", type=float, default=0.40)

    # Number exemption gate
    p.add_argument("--fb_number_exemption", action="store_true", default=True,
                   help="Enable number-in-page exemption: skip retry when answer number found in page text")
    p.add_argument("--no_fb_number_exemption", dest="fb_number_exemption", action="store_false",
                   help="Disable number exemption")

    # ColQwen embedding (for R2+ retrieval filtering)
    p.add_argument("--colqwen_url", default="http://192.168.180.190:8001",
                   help="URL of ColQwen embedding server (empty to disable)")
    p.add_argument("--colqwen_topk", type=int, default=15,
                   help="Number of top pages to keep from ColQwen pre-filtering")
    p.add_argument("--embeddings_dir", default="data/MMLongBench/embeddings",
                   help="Directory containing pre-computed .pt page embeddings")

    # Run control
    p.add_argument("--subsample", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)

    return p.parse_args()


# ---------------------------------------------------------------------------
# Helpers (reused from run_caar_chat.py)
# ---------------------------------------------------------------------------

def _read_api_key(filepath: str, *, key_name: str = "RETRIEVAL_API_KEY") -> str:
    if not os.path.exists(filepath):
        return ""
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read().strip()
    for line in content.splitlines():
        line = line.strip()
        if line.startswith(f"{key_name}="):
            val = line.split("=", 1)[1].strip()
            if val:
                return val
    for prefix in ("RETRIEVAL_API_KEY", "LLM_API_KEY", "EVAL_LLM_API_KEY"):
        if prefix == key_name:
            continue
        for line in content.splitlines():
            line = line.strip()
            if line.startswith(f"{prefix}="):
                val = line.split("=", 1)[1].strip()
                if val:
                    return val
    for line in content.splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" not in line:
            return line
    return ""


def _init_retrieval_client(args):
    from utils.openai_helper import _OpenAICompatWrapper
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
    return _OpenAICompatWrapper(config_list=config_list)


def _init_qa_client(args):
    from utils.openai_helper import _OpenAICompatWrapper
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
    return _OpenAICompatWrapper(config_list=config_list)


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
    """Run VLM QA on selected pages."""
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
        [],
        document_summary,
        args=args,
    )

    if raw:
        answer, rtype = postprocess_answer(raw)
        if isinstance(answer, (tuple, list)):
            answer = "; ".join(str(x) for x in answer if x)
        if not isinstance(answer, str):
            answer = str(answer) if answer else ""
    else:
        answer, rtype, raw = "", "no_response", ""

    return {"answer": answer or "", "response_type": rtype, "raw_response": raw or ""}


# ---------------------------------------------------------------------------
# Single-round retrieval (for focused queries)
# ---------------------------------------------------------------------------

def run_retrieval_for_query(
    query: str,
    page_summaries: dict,
    retrieval_client,
    retrieval_model: str,
    prompt_file: str,
    max_tokens: int,
    max_pages: int,
    timeout: float = 120.0,
) -> tuple[list[int], str]:
    """Run retrieval for a single query string. Returns (pages, raw_response)."""
    # Normalise summaries
    norm_summaries: dict[str, dict[str, str]] = {}
    for pg, val in (page_summaries or {}).items():
        try:
            pkey = str(int(pg))
        except Exception:
            pkey = str(pg)
        if isinstance(val, dict):
            norm_summaries[pkey] = val
        else:
            norm_summaries[pkey] = {"summary": str(val or "")}

    llm_response = query_llm_for_page_retrieval(
        query,
        norm_summaries,
        retrieval_model,
        retrieval_client,
        max_tokens,
        prompt_file,
    )

    pages: list[int] = []
    if llm_response is not None and hasattr(llm_response, "content"):
        pages = _normalize_pages(extract_relevant_pages(llm_response.content))

    return pages, str(getattr(llm_response, "content", "") or "")


# ---------------------------------------------------------------------------
# Simple merge (for P0 — P1 will replace with EvidenceAggregator)
# ---------------------------------------------------------------------------

def _merge_round_pages(
    all_round_page_lists: list[list[int]],
    max_pages: int,
    rrf_k: int = 60,
) -> list[int]:
    """Merge pages from multiple rounds using RRF.

    If only one round, return as-is.
    If multiple rounds, use RRF to fuse with overlap-penalty.
    """
    if len(all_round_page_lists) <= 1:
        result = list(all_round_page_lists[0]) if all_round_page_lists else []
        return result[:max_pages]

    # Check overlap between consecutive rounds — if high, down-weight earlier
    weighted_lists = []
    for i, pages in enumerate(all_round_page_lists):
        if i > 0 and len(all_round_page_lists[i - 1]) > 0 and len(pages) > 0:
            prev_set = set(all_round_page_lists[i - 1])
            curr_set = set(pages)
            jaccard = len(prev_set & curr_set) / len(prev_set | curr_set) if prev_set | curr_set else 0
            if jaccard > 0.7:
                # High overlap: down-weight earlier round by duplicating new round
                # (RRF naturally gives higher weight to duplicates)
                pass  # rrf_merge handles naturally — new round pages appear twice = weighted higher

        weighted_lists.append(pages)

    merged = rrf_merge(weighted_lists, k=rrf_k)
    return merged[:max_pages]


def _colqwen_filter_summaries(
    query: str,
    doc_id: str,
    page_summaries: dict,
    colqwen_url: str,
    embeddings_dir: str,
    topk: int,
) -> dict:
    """Pre-filter page summaries using ColQwen MaxSim scoring.

    Returns a subset of page_summaries limited to the top-k ColQwen-scored pages.
    On any failure, returns the original page_summaries (graceful degradation).
    """
    if not colqwen_url:
        return page_summaries

    try:
        client = RemoteColQwenClient(colqwen_url, timeout=30)
        result = client.score_query_on_doc(query, doc_id, embeddings_dir, max_pages=topk)
        top_pages = {str(item["page"]) for item in result.get("ranked_pages", [])}
        return {k: v for k, v in page_summaries.items() if str(k) in top_pages}
    except Exception as exc:
        print(f"    [ColQwen fallback] {exc}")
        return page_summaries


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
    print(f"Loaded {len(query_top_pages_cache)} query->top-pages cache entries")

    # Init clients
    retrieval_client = _init_retrieval_client(args)
    qa_client = _init_qa_client(args)

    # Init modules
    verifier = FeedbackVerifier(args)
    verifier.set_client(retrieval_client)
    rewriter = QueryRewriter(args)
    rewriter.set_client(retrieval_client)
    aggregator = EvidenceAggregator(args)
    soft_verifier = SoftVerifier(args)
    conflict_detector = ConflictDetector(args)

    max_iter = 1 + int(getattr(args, "fb_max_iter", 2))  # R1 + N retry rounds
    enable_loop = bool(getattr(args, "enable_feedback_loop", True))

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

    for i, sample in enumerate(samples):
        doc_id = sample["doc_id"]
        question = sample["question"]

        sample_uid = doc_id + question
        if sample_uid in done:
            continue

        print(f"\n[FeedbackLoop {i+1}/{len(samples)}] {doc_id[:60]}...")
        print(f"  Q: {question[:120]}")

        page_summaries = _load_summary(doc_id, args.summaries_dir)

        # ---- Round 1: Standard retrieval + QA ----
        r1_pages, r1_doc_summary, r1_cached_topk, r1_raw_resp = caar_round1_retrieval(
            doc_id, question, page_summaries, query_top_pages_cache,
            retrieval_client, args.retrieval_model, args.retrieval_prompt_file,
            args.max_tokens_retrieval, args.max_page_retrieval,
            retrieval_timeout=args.retrieval_timeout,
        )

        if not r1_pages:
            print("  [SKIP] No R1 pages retrieved")
            result = {
                "input": {"doc_id": doc_id, "question": question},
                "rounds": [],
                "final_answer": "",
                "total_rounds": 0,
                "loop_triggered": False,
            }
            all_results.append(result)
            _save_results(args.output_file, all_results)
            continue

        print(f"  R1 pages: {r1_pages[:10]}{'...' if len(r1_pages) > 10 else ''} ({len(r1_pages)} total)")

        # R1 QA
        r1_qa = run_qa(doc_id, question, r1_pages[:args.max_pages], args, qa_client, r1_doc_summary)
        try: print(f"  R1 QA: [{r1_qa['response_type']}] {r1_qa['answer'][:100]}")
        except UnicodeEncodeError: print(f"  R1 QA: [{r1_qa['response_type']}] <unicode, skipped>")

        # R1 Verifier
        r1_verdict = verifier.verify(
            question=question,
            candidate_answer=r1_qa["answer"],
            qa_response_type=r1_qa["response_type"],
            qa_input_pages=r1_pages,
            page_summaries=page_summaries,
            document_summary=r1_doc_summary,
            failed_pages_per_round=None,
        )
        print(f"  R1 Verifier: {r1_verdict['status']} (confidence={r1_verdict['confidence']:.2f})")
        if r1_verdict.get("reasoning"):
            try:
                print(f"    Reasoning: {r1_verdict['reasoning'][:150]}")
            except UnicodeEncodeError:
                print(f"    Reasoning: <unicode, skipped>")

        rounds_log = [{
            "round": 1,
            "query": question,
            "pages": r1_pages[:args.max_pages],
            "answer": r1_qa["answer"],
            "response_type": r1_qa["response_type"],
            "verifier_result": r1_verdict,
        }]

        # ---- Feedback Loop ----
        loop_triggered = False
        all_round_page_lists = [r1_pages]
        # Track R1 as baseline — if R2 is worse, we keep R1
        r1_confidence = r1_verdict.get("confidence", 0.5)
        best_answer = r1_qa["answer"]
        best_round = 1
        best_confidence = r1_confidence

        # Init aggregator for this sample
        aggregator.reset()
        aggregator.add_round(r1_pages, round_idx=1)

        current_round = 1
        while (
            enable_loop
            and verifier.should_continue(r1_verdict, current_round)
            and current_round < max_iter
        ):
            loop_triggered = True
            current_round += 1

            print(f"\n  --- Feedback Loop Round {current_round} ---")

            # Step 1: Rewrite query based on missing info
            missing_info = r1_verdict.get("missing_info", "")
            failed_pages = rounds_log[-1]["pages"]
            all_pages = [p for rlist in all_round_page_lists for p in rlist]

            focused_queries = rewriter.rewrite(
                original_question=question,
                missing_info=missing_info,
                failed_pages=failed_pages,
                page_summaries=page_summaries,
                all_accumulated_pages=all_pages,
            )
            print(f"  Focused queries ({len(focused_queries)}):")
            for fq in focused_queries:
                print(f"    - {fq}")

            if not focused_queries:
                print("  [STOP] No focused queries generated — stopping loop")
                break

            # Step 2: Retrieve pages for each focused query (with ColQwen pre-filtering)
            round_pages_all: list[list[int]] = []
            for fq in focused_queries:
                # Pre-filter summaries via ColQwen MaxSim
                filtered_summaries = _colqwen_filter_summaries(
                    fq, doc_id, page_summaries,
                    getattr(args, "colqwen_url", ""), args.embeddings_dir, args.colqwen_topk,
                )
                fq_pages, _ = run_retrieval_for_query(
                    fq, filtered_summaries,
                    retrieval_client, args.retrieval_model,
                    args.retrieval_prompt_file,
                    args.max_tokens_retrieval, args.max_page_retrieval,
                    timeout=args.retrieval_timeout,
                )
                if fq_pages:
                    round_pages_all.append(fq_pages)
                    print(f"    '{fq[:60]}...' -> {len(fq_pages)} pages")

            # Flatten and deduplicate for this round
            seen_this_round = set()
            new_round_pages: list[int] = []
            for plist in round_pages_all:
                for p in plist:
                    if p not in seen_this_round:
                        seen_this_round.add(p)
                        new_round_pages.append(p)

            if not new_round_pages:
                print("  [STOP] No new pages found in this round")
                break

            # Step 3: Add to aggregator and get RRF-fused pages
            all_round_page_lists.append(new_round_pages)
            aggregator.add_round(new_round_pages, round_idx=current_round)
            merged_pages = aggregator.accumulate()
            overlap_stats = aggregator.get_overlap_summary()
            if overlap_stats:
                last = overlap_stats[-1]
                print(f"  Overlap: Jaccard={last['jaccard']:.3f}, penalized={last['penalized']}")
            print(f"  Merged pages (RRF): {merged_pages[:10]}{'...' if len(merged_pages) > 10 else ''} ({len(merged_pages)} total)")

            # Check overlap — if merged pages are identical to previous, stop
            if merged_pages == rounds_log[-1]["pages"]:
                print("  [STOP] Merged pages identical to previous round")
                break

            # Step 3.5: P2 — Soft verification + conflict detection
            soft_scores = soft_verifier.score_pages(
                question, merged_pages, page_summaries, r1_doc_summary,
            )
            if soft_scores:
                score_dist = soft_verifier.get_confidence_distribution(soft_scores)
                print(f"  Soft scores: mean={score_dist['mean']:.3f}, below_threshold={score_dist['below_threshold']}/{score_dist['count']}")

            conflict_report = conflict_detector.detect(
                question, merged_pages, page_summaries, soft_scores or None,
            )
            conflict_context = conflict_detector.build_conflict_context(conflict_report)
            if conflict_report.get("has_conflicts"):
                print(f"  Conflicts detected: {len(conflict_report['conflict_pairs'])} pair(s)")

            # Build enriched document summary with P2 annotations
            enriched_doc_summary = r1_doc_summary
            if soft_scores:
                low_pages = [p for p, s in soft_scores.items() if s < soft_verifier.warning_threshold]
                if low_pages:
                    enriched_doc_summary += (
                        f"\n\n[审慎参考] The following pages have low relevance confidence "
                        f"and should be treated with caution: {low_pages}. "
                        f"Their content may not directly address the question."
                    )
            if conflict_context:
                enriched_doc_summary += conflict_context

            # Step 4: QA on merged pages (with enriched context)
            round_qa = run_qa(
                doc_id, question, merged_pages, args, qa_client, enriched_doc_summary,
            )
            try: print(f"  R{current_round} QA: [{round_qa['response_type']}] {round_qa['answer'][:100]}")
            except UnicodeEncodeError: print(f"  R{current_round} QA: [{round_qa['response_type']}] <unicode, skipped>")

            # Step 5: Verify
            failed_history = [
                rnd["pages"] for rnd in rounds_log
            ]
            r_verdict = verifier.verify(
                question=question,
                candidate_answer=round_qa["answer"],
                qa_response_type=round_qa["response_type"],
                qa_input_pages=merged_pages,
                page_summaries=page_summaries,
                document_summary=r1_doc_summary,
                failed_pages_per_round=failed_history,
            )
            print(f"  R{current_round} Verifier: {r_verdict['status']} (confidence={r_verdict['confidence']:.2f})")
            if r_verdict.get("reasoning"):
                print(f"    Reasoning: {r_verdict['reasoning'][:150]}")

            rounds_log.append({
                "round": current_round,
                "query": focused_queries[0] if focused_queries else question,
                "sub_queries": focused_queries,
                "pages": merged_pages,
                "soft_scores": soft_scores,
                "soft_score_dist": soft_verifier.get_confidence_distribution(soft_scores) if soft_scores else {},
                "conflicts": conflict_report,
                "answer": round_qa["answer"],
                "response_type": round_qa["response_type"],
                "verifier_result": r_verdict,
            })

            # Update best answer — keep the answer with HIGHEST verifier confidence
            r_confidence = r_verdict.get("confidence", 0.5)
            if round_qa["answer"] and round_qa["response_type"] == "answer":
                if r_confidence > best_confidence:
                    best_answer = round_qa["answer"]
                    best_round = current_round
                    best_confidence = r_confidence

            # Update verdict for next iteration
            r1_verdict = r_verdict

        # ---- Final result ----
        final_answer = best_answer
        # If all rounds produced no valid answer, mark as not answerable
        if not final_answer and best_round == 1 and not best_answer:
            # Check if ANY round had an answer
            any_answer = False
            for rd in rounds_log:
                if rd.get("answer") and rd["answer"].strip():
                    any_answer = True
                    final_answer = rd["answer"]
                    best_round = rd["round"]
                    break
            if not any_answer:
                # Last round verifier status indicates unanswerability
                last_status = rounds_log[-1]["verifier_result"]["status"] if rounds_log else ""
                if last_status in ("Retry", "Fail"):
                    final_answer = "[NOT_ANSWERABLE]"
        elif rounds_log and rounds_log[-1]["verifier_result"]["status"] == "Fail" and best_round == 1:
            final_answer = "The document does not contain sufficient evidence to answer the question."

        result = {
            "input": {"doc_id": doc_id, "question": question},
            "rounds": rounds_log,
            "final_answer": final_answer,
            "total_rounds": len(rounds_log),
            "loop_triggered": loop_triggered,
            "best_round": best_round,
        }
        all_results.append(result)
        _save_results(args.output_file, all_results)

        try: print(f"  Final (R{best_round}): {final_answer[:120]}")
        except UnicodeEncodeError: print(f"  Final (R{best_round}): <unicode, skipped>")

    # ---- Summary ----
    triggered = sum(1 for r in all_results if r.get("loop_triggered"))
    multi_round = sum(1 for r in all_results if r.get("total_rounds", 1) > 1)
    # Count exemption firings across all rounds
    exemption_fired = 0
    exemption_samples = set()
    for r in all_results:
        for rd in r.get("rounds", []):
            vr = rd.get("verifier_result", {})
            if vr.get("number_exemption"):
                exemption_fired += 1
                exemption_samples.add(r["input"]["doc_id"] + r["input"]["question"])
    print(f"\n{'='*60}")
    print(f"FB + Number Exemption complete: {len(all_results)} samples")
    print(f"  Loop triggered:  {triggered}/{len(all_results)}")
    print(f"  Multi-round:     {multi_round}/{len(all_results)}")
    print(f"  Exemption fired: {exemption_fired} times across {len(exemption_samples)} samples")
    print(f"  Results saved to {args.output_file}")
    print(f"{'='*60}")


def _save_results(path, results):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
