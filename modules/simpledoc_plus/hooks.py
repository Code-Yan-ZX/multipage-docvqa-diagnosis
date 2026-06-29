from typing import Any

from modules.simpledoc_plus.local_expansion import expand_pages
from modules.simpledoc_plus.rerank import rerank_pages


def _normalize_summary_map(page_summaries: dict[Any, Any]) -> dict[int, str]:
    out = {}
    for k, v in (page_summaries or {}).items():
        try:
            page = int(k)
        except Exception:
            continue
        if isinstance(v, dict):
            text = str(v.get("summary", ""))
        else:
            text = str(v or "")
        out[page] = text
    return out


def _page_count_from_summaries(summary_map: dict[int, str]) -> int:
    if not summary_map:
        return 0
    return max(summary_map.keys())


def apply_post_retrieval_hooks(
    question: str,
    raw_pages: list[Any],
    page_summaries: dict[Any, Any],
    args,
) -> dict[str, Any]:
    enable_rerank = bool(getattr(args, "enable_page_rerank", False))
    enable_expansion = bool(getattr(args, "enable_local_expansion", False))
    raw_topk_pages = list(raw_pages or [])

    # Strict no-op path to avoid baseline contamination.
    if not enable_rerank and not enable_expansion:
        return {
            "raw_topk_pages": raw_topk_pages,
            "reranked_topk_pages": list(raw_topk_pages),
            "qa_input_pages": list(raw_topk_pages),
            "page_scores": {},
            "rerank_debug": {"enabled": False, "reason": "disabled"},
            "local_expansion_trace": {"enabled": False, "reason": "disabled"},
        }

    summary_map = _normalize_summary_map(page_summaries)
    page_count = _page_count_from_summaries(summary_map)

    reranked_pages = list(raw_topk_pages)
    page_scores = {}
    rerank_debug = {"enabled": False, "reason": "disabled"}

    if enable_rerank:
        rerank_result = rerank_pages(
            question=question,
            candidate_pages=raw_topk_pages,
            page_summaries=summary_map,
            rerank_topk=int(getattr(args, "rerank_topk", 8)),
            feature_weights=getattr(args, "rerank_feature_weights", None),
        )
        reranked_pages = list(rerank_result.get("pages", []))
        page_scores = dict(rerank_result.get("page_scores", {}))
        rerank_debug = rerank_result

    qa_input_pages = list(reranked_pages)
    local_trace = {"enabled": False, "reason": "disabled"}

    if enable_expansion:
        expand_result = expand_pages(
            question=question,
            pages=reranked_pages,
            page_scores=page_scores,
            max_page=page_count if page_count > 0 else None,
            max_extra_pages=int(getattr(args, "local_expansion_max_extra_pages", 1)),
            for_multihop_only=bool(
                getattr(args, "local_expansion_for_multihop_only", True)
            ),
            min_seed_confidence=float(
                getattr(args, "local_expansion_min_seed_confidence", 0.65)
            ),
        )
        qa_input_pages = list(expand_result.get("pages", reranked_pages))
        local_trace = expand_result.get("trace", {})

    qa_page_budget = int(getattr(args, "qa_page_budget", 0) or 0)
    qa_budget_trace = {
        "enabled": qa_page_budget > 0,
        "budget": qa_page_budget,
        "truncated": False,
        "before_count": len(qa_input_pages),
    }
    if qa_page_budget > 0 and len(qa_input_pages) > qa_page_budget:
        qa_input_pages = qa_input_pages[:qa_page_budget]
        qa_budget_trace["truncated"] = True
    qa_budget_trace["after_count"] = len(qa_input_pages)

    return {
        "raw_topk_pages": raw_topk_pages,
        "reranked_topk_pages": reranked_pages,
        "qa_input_pages": qa_input_pages,
        "page_scores": page_scores,
        "rerank_debug": rerank_debug,
        "local_expansion_trace": local_trace,
        "qa_budget_trace": qa_budget_trace,
    }
