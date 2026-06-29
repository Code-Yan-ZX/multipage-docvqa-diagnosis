"""
CAAR: Confidence-Aware Active Retrieval with Iterative Self-Correction.

When the verifier detects insufficient evidence in round-1 retrieval:
  1. Extract Missing Clue Tags (what info is missing)
  2. Generate sub-queries targeting those clues
  3. Re-retrieve pages with sub-queries (round 2)
  4. RRF-merge round-1 + round-2 page rankings
  5. Re-run QA on merged pages
"""

import hashlib
import json
import os
import re
from typing import Any

from modules.simpledoc_plus.verifier import STOPWORDS, _tokenize


# ---------------------------------------------------------------------------
# Missing Clue Extraction
# ---------------------------------------------------------------------------

CLUE_TEMPLATES = {
    "low_keyword_coverage": "general content keywords not found in retrieved pages",
    "low_entity_hit": "named entities from question not found in evidence",
    "low_numeric_hit": "numeric data / statistics missing from retrieved pages",
    "model_abstain": "VLM indicated it cannot find the answer in provided pages",
    "low_answer_evidence": "answer terms not grounded in retrieved page content",
    "low_retrieval_gap": "weak retrieval signal — top pages not clearly relevant",
    "numeric_spread_risk": "numbers scattered across many pages, hard to localise",
}


def extract_missing_clue_tags(
    question: str,
    answer: str,
    verifier_signals: dict[str, Any],
) -> list[str]:
    """Extract human-readable missing clue tags from verifier signals."""
    clues: list[str] = []

    kw_cov = float(verifier_signals.get("keyword_coverage", 1.0))
    if kw_cov < 0.50:
        clues.append(f"[MISSING_KEYWORDS] {CLUE_TEMPLATES['low_keyword_coverage']}")

    ent_hit = float(verifier_signals.get("entity_hit", 1.0))
    if ent_hit < 0.40:
        clues.append(f"[MISSING_ENTITIES] {CLUE_TEMPLATES['low_entity_hit']}")

    num_hit = float(verifier_signals.get("numeric_hit", 1.0))
    if verifier_signals.get("numeric_needed") and num_hit < 0.50:
        clues.append(f"[MISSING_NUMBERS] {CLUE_TEMPLATES['low_numeric_hit']}")

    if bool(verifier_signals.get("qa_abstain_hint")):
        clues.append(f"[MODEL_ABSTAIN] {CLUE_TEMPLATES['model_abstain']}")

    ans_ev = float(verifier_signals.get("answer_in_evidence", 1.0))
    if ans_ev < 0.30:
        clues.append(f"[LOW_EVIDENCE] {CLUE_TEMPLATES['low_answer_evidence']}")

    if not verifier_signals.get("retrieval_top_gap_available"):
        clues.append(f"[WEAK_RETRIEVAL] {CLUE_TEMPLATES['low_retrieval_gap']}")

    if bool(verifier_signals.get("numeric_spread_risk")):
        clues.append(f"[SPREAD_RISK] {CLUE_TEMPLATES['numeric_spread_risk']}")

    # Fallback when signals are ambiguous but answer seems insufficient
    if not clues:
        clues.append(
            "[POTENTIAL_GAP] Retrieved pages may lack specific evidence "
            "needed to fully answer the question"
        )

    return clues


# ---------------------------------------------------------------------------
# Sub-Query Generation
# ---------------------------------------------------------------------------

SUBQUERY_PROMPT = """You are a search-query generator for document retrieval.
Given an original question and a list of missing clues, generate 2-4 focused
sub-queries that would help find the missing information in a long document.

Original question:
{QUESTION}

Missing clues:
{CLUES}

Return ONLY valid JSON with a single key "sub_queries" mapping to a list of
strings. Each sub-query should be specific and actionable for page-level
retrieval. Do not include any other text.

Example:
{{"sub_queries": ["revenue data for Q3 fiscal year", "quarterly earnings table 2022"]}}"""


def _extract_question_keywords(question: str, max_kw: int = 6) -> list[str]:
    """Extract meaningful content keywords from a question for use as fallback queries."""
    tokens = _tokenize(question)
    # Keep longer, meaningful tokens (not stopwords)
    keywords = [t for t in tokens if len(t) > 2 and t not in STOPWORDS]
    # Deduplicate while preserving order
    seen = set()
    unique = []
    for kw in keywords:
        if kw not in seen:
            seen.add(kw)
            unique.append(kw)
    return unique[:max_kw]


def _build_fallback_subqueries(question: str, missing_clues: list[str]) -> list[str]:
    """Build reasonable fallback sub-queries from question keywords and clue signals."""
    queries = []
    keywords = _extract_question_keywords(question)

    # Query 1: full question as-is (often works as a retrieval query)
    queries.append(question.strip())

    # Query 2: focus on missing entities/aspects
    if keywords:
        # Group keywords into 2-3 word phrases
        for i in range(0, len(keywords), 3):
            chunk = ' '.join(keywords[i:i+3])
            if len(chunk) > 10:
                queries.append(chunk)

    # Query 3: extract any quoted or specific phrases from the question
    quoted = re.findall(r'"([^"]+)"', question)
    for q in quoted:
        if q not in queries:
            queries.append(q)

    # Deduplicate and limit
    seen = set()
    result = []
    for q in queries:
        q = q.strip()
        if q and q not in seen and len(q) > 5:
            seen.add(q)
            result.append(q)

    return result[:4] if result else [question.strip()]


def generate_subqueries(
    question: str,
    missing_clues: list[str],
    client,
    model_name: str = "zcjgpt3",
    timeout: float = 60.0,
) -> list[str]:
    """Use the retrieval LLM to generate sub-queries from missing clue tags."""
    if not missing_clues or client is None:
        return _build_fallback_subqueries(question, missing_clues)

    clue_text = "\n".join(f"- {c}" for c in missing_clues)
    prompt = SUBQUERY_PROMPT.replace("{QUESTION}", question).replace("{CLUES}", clue_text)

    try:
        create_kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens": 256,
        }
        if timeout is not None:
            create_kwargs["timeout"] = timeout

        response = client.create(**create_kwargs)
        content = response.choices[0].message.content
    except Exception as exc:
        print(f"  [CAAR] Sub-query generation failed: {exc}")
        return _build_fallback_subqueries(question, missing_clues)

    if not content:
        return _build_fallback_subqueries(question, missing_clues)

    try:
        content = content.strip()
        if content.startswith("```"):
            content = re.sub(r"^```\w*\n?", "", content)
            content = re.sub(r"\n?```$", "", content)
        parsed = json.loads(content)
        subs = parsed.get("sub_queries", [])
        subs = [str(s) for s in subs[:4] if str(s).strip()]
        if subs:
            return subs
    except Exception:
        pass

    return _build_fallback_subqueries(question, missing_clues)


# ---------------------------------------------------------------------------
# RRF (Reciprocal Rank Fusion)
# ---------------------------------------------------------------------------

def rrf_merge(
    page_lists: list[list[int]],
    k: int = 60,
) -> list[int]:
    """Merge multiple ranked page lists using Reciprocal Rank Fusion.

    RRF(page) = sum_{r in lists} 1 / (k + rank_r(page))
    If a page is absent from a list, its contribution is 0.
    """
    scores: dict[int, float] = {}
    for pages in page_lists:
        for rank, page in enumerate(pages):
            scores[page] = scores.get(page, 0.0) + 1.0 / (k + rank)

    merged = sorted(scores.items(), key=lambda x: -x[1])
    return [page for page, _ in merged]


# ---------------------------------------------------------------------------
# CAAR Engine
# ---------------------------------------------------------------------------

def _normalize_pages(pages: list[Any]) -> list[int]:
    out: list[int] = []
    seen: set[int] = set()
    for p in pages or []:
        try:
            page = int(p)
        except Exception:
            continue
        if page <= 0 or page in seen:
            continue
        seen.add(page)
        out.append(page)
    return out


def _page_key(doc_id: str, question: str) -> str:
    return hashlib.sha1(f"{doc_id}\n{question}".encode()).hexdigest()


def caar_round1_retrieval(
    doc_id: str,
    question: str,
    page_summaries: dict[Any, Any],
    query_top_pages_cache: dict[str, list[int]],
    retrieval_client,
    retrieval_model: str,
    prompt_file: str,
    max_tokens_retrieval: int,
    max_page_retrieval: int,
    retrieval_timeout: float = 120.0,
) -> tuple[list[int], str, list[int], str]:
    """Run round-1 retrieval: cached top-k + LLM page selection."""
    from modules.step02_page_retrieval import (
        query_llm_for_page_retrieval,
        extract_relevant_pages,
        extract_document_summary,
    )

    cache_key = _page_key(doc_id, question)
    cached_top_pages = query_top_pages_cache.get(cache_key, [])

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

    # Filter to cached top-k if available
    if cached_top_pages:
        filtered: dict[str, dict[str, str]] = {}
        for p in cached_top_pages[:max_page_retrieval]:
            pkey = str(p)
            if pkey in norm_summaries:
                filtered[pkey] = norm_summaries[pkey]
        if filtered:
            norm_summaries = filtered

    # Round 1 LLM retrieval
    round1_raw_topk = list(norm_summaries.keys())

    llm_response = query_llm_for_page_retrieval(
        question,
        norm_summaries,
        retrieval_model,
        retrieval_client,
        max_tokens_retrieval,
        prompt_file,
    )

    round1_pages: list[int] = []
    doc_summary = ""

    if llm_response is not None and hasattr(llm_response, "content"):
        round1_pages = extract_relevant_pages(llm_response.content)
        doc_summary = extract_document_summary(llm_response.content)

    # Fallback: use cached top-k if LLM retrieval produced nothing
    if not round1_pages and cached_top_pages:
        round1_pages = cached_top_pages[:max_page_retrieval]

    return (
        _normalize_pages(round1_pages),
        doc_summary,
        _normalize_pages(cached_top_pages),
        str(getattr(llm_response, "content", "") or ""),
    )


class CAAREngine:
    """Orchestrates two-round CAAR retrieval + QA."""

    def __init__(self, args):
        self.args = args
        self.max_rounds = int(getattr(args, "caar_max_rounds", 2))
        self.enable_caar = bool(getattr(args, "enable_caar", True))
        self.rrf_k = int(getattr(args, "caar_rrf_k", 60))
        self.max_subqueries = int(getattr(args, "caar_max_subqueries", 3))
        self.verifier_insufficient_threshold = float(
            getattr(args, "verifier_insufficient_threshold", 0.80)
        )

    def should_do_round2(self, verifier_signals: dict, verifier_scores: dict) -> bool:
        """Decide whether to trigger round-2 retrieval."""
        if not self.enable_caar:
            return False
        insufficient_score = float(verifier_scores.get("insufficient_score", 0.0))
        return insufficient_score >= self.verifier_insufficient_threshold

    def do_round2_retrieval(
        self,
        question: str,
        round1_pages: list[int],
        missing_clues: list[str],
        page_summaries: dict[Any, Any],
        retrieval_client,
        retrieval_model: str,
        prompt_file: str,
        max_tokens_retrieval: int,
        max_pages: int,
        retrieval_timeout: float = 120.0,
    ) -> tuple[list[int], list[str], list[list[int]]]:
        """Run round-2 retrieval with sub-queries and RRF merge."""
        from modules.step02_page_retrieval import (
            query_llm_for_page_retrieval,
            extract_relevant_pages,
        )

        # Generate sub-queries
        sub_queries = generate_subqueries(
            question,
            missing_clues,
            retrieval_client,
            model_name=retrieval_model,
            timeout=retrieval_timeout,
        )
        sub_queries = sub_queries[: self.max_subqueries]

        if not sub_queries:
            return round1_pages, [], []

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

        all_round_lists: list[list[int]] = [round1_pages]

        for sq in sub_queries:
            try:
                resp = query_llm_for_page_retrieval(
                    sq,
                    norm_summaries,
                    retrieval_model,
                    retrieval_client,
                    max_tokens_retrieval,
                    prompt_file,
                )
                if resp is not None and hasattr(resp, "content"):
                    sq_pages = _normalize_pages(extract_relevant_pages(resp.content))
                    all_round_lists.append(sq_pages)
            except Exception as exc:
                print(f"  [CAAR] Round-2 retrieval for sub-query failed: {exc}")
                continue

        # RRF merge
        merged = rrf_merge(all_round_lists, k=self.rrf_k)
        merged = merged[:max_pages]

        return merged, sub_queries, all_round_lists
