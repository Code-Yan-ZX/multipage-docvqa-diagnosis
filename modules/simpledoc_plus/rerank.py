import re
from typing import Any


DEFAULT_RERANK_WEIGHTS = {
    "retrieval_rank": 0.70,
    "token_overlap": 0.15,
    "entity_match": 0.08,
    "numeric_match": 0.05,
    "title_caption_match": 0.02,
}

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}

TITLE_CAPTION_HINTS = {
    "title",
    "caption",
    "table",
    "figure",
    "fig",
    "chart",
    "graph",
    "header",
    "section",
}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _normalize_pages(pages: list[Any]) -> list[int]:
    out = []
    seen = set()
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


def _extract_keywords(question: str) -> set[str]:
    return {t for t in _tokenize(question) if len(t) > 2 and t not in STOPWORDS}


def _extract_entities(question: str) -> set[str]:
    # Keep this lightweight: capitalized chunks and ALLCAPS terms.
    entities = set()
    for m in re.findall(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b", question or ""):
        entities.add(m.lower().strip())
    for m in re.findall(r"\b[A-Z]{2,}\b", question or ""):
        entities.add(m.lower().strip())
    return {e for e in entities if e}


def _extract_number_like_tokens(text: str) -> set[str]:
    return set(re.findall(r"\b\d+(?:\.\d+)?%?\b", (text or "").lower()))


def _extract_unit_tokens(text: str) -> set[str]:
    return {
        u.lower()
        for u in re.findall(
            r"\b(?:kg|g|mg|km|m|cm|mm|mile|miles|hour|hours|day|days|month|months|year|years|usd|dollar|dollars|%)\b",
            (text or "").lower(),
        )
    }


def _normalize_weights(weights: dict[str, Any] | None) -> dict[str, float]:
    out = dict(DEFAULT_RERANK_WEIGHTS)
    if isinstance(weights, dict):
        for k in DEFAULT_RERANK_WEIGHTS:
            if k in weights:
                try:
                    out[k] = float(weights[k])
                except Exception:
                    continue
    denom = sum(max(v, 0.0) for v in out.values())
    if denom <= 0.0:
        return dict(DEFAULT_RERANK_WEIGHTS)
    return {k: max(v, 0.0) / denom for k, v in out.items()}


def _summary_text(page_summaries: dict[Any, Any], page: int) -> str:
    raw = page_summaries.get(page)
    if raw is None:
        raw = page_summaries.get(str(page))
    if isinstance(raw, dict):
        return str(raw.get("summary", ""))
    if raw is None:
        return ""
    return str(raw)


def rerank_pages(
    question: str,
    candidate_pages: list[Any],
    page_summaries: dict[Any, Any],
    rerank_topk: int = 8,
    feature_weights: dict[str, Any] | None = None,
) -> dict[str, Any]:
    normalized = _normalize_pages(candidate_pages)
    if not normalized:
        return {
            "enabled": True,
            "pages": [],
            "page_scores": {},
            "feature_breakdown": {},
            "weights": _normalize_weights(feature_weights),
        }

    if rerank_topk is None or rerank_topk <= 0:
        topk = len(normalized)
    else:
        topk = min(len(normalized), int(rerank_topk))

    to_rerank = normalized[:topk]
    tail = normalized[topk:]
    n = max(1, len(to_rerank))

    q_keywords = _extract_keywords(question)
    q_entities = _extract_entities(question)
    q_numbers = _extract_number_like_tokens(question)
    q_units = _extract_unit_tokens(question)
    q_has_title_caption_hint = any(k in _tokenize(question) for k in TITLE_CAPTION_HINTS)

    weights = _normalize_weights(feature_weights)
    scored = []
    feature_breakdown = {}

    for rank, page in enumerate(to_rerank):
        text = _summary_text(page_summaries, page)
        text_tokens = set(_tokenize(text))
        text_numbers = _extract_number_like_tokens(text)
        text_units = _extract_unit_tokens(text)
        text_lower = text.lower()

        retrieval_rank = 1.0 - (rank / max(1, n - 1)) if n > 1 else 1.0

        if q_keywords:
            token_overlap = len(q_keywords & text_tokens) / len(q_keywords)
        else:
            token_overlap = 0.5

        if q_entities:
            entity_match = sum(1 for e in q_entities if e in text_lower) / len(q_entities)
        else:
            entity_match = 0.5

        numeric_signals = []
        if q_numbers:
            numeric_signals.append(len(q_numbers & text_numbers) / len(q_numbers))
        if q_units:
            numeric_signals.append(len(q_units & text_units) / len(q_units))
        numeric_match = sum(numeric_signals) / len(numeric_signals) if numeric_signals else 0.5

        if q_has_title_caption_hint:
            title_caption_match = 1.0 if any(h in text_lower for h in TITLE_CAPTION_HINTS) else 0.0
        else:
            title_caption_match = 0.5

        combined = (
            weights["retrieval_rank"] * retrieval_rank
            + weights["token_overlap"] * token_overlap
            + weights["entity_match"] * entity_match
            + weights["numeric_match"] * numeric_match
            + weights["title_caption_match"] * title_caption_match
        )

        features = {
            "retrieval_rank": round(float(retrieval_rank), 6),
            "token_overlap": round(float(token_overlap), 6),
            "entity_match": round(float(entity_match), 6),
            "numeric_match": round(float(numeric_match), 6),
            "title_caption_match": round(float(title_caption_match), 6),
            "combined_score": round(float(combined), 6),
        }
        scored.append((page, float(combined), rank))
        feature_breakdown[str(page)] = features

    scored.sort(key=lambda x: (-x[1], x[2]))
    reranked = [p for p, _, _ in scored] + tail

    page_scores = {str(p): round(float(s), 6) for p, s, _ in scored}
    for idx, p in enumerate(tail, start=len(scored)):
        tail_score = 1.0 - (idx / max(1, len(normalized) - 1)) if len(normalized) > 1 else 1.0
        page_scores[str(p)] = round(float(tail_score), 6)

    return {
        "enabled": True,
        "pages": reranked,
        "page_scores": page_scores,
        "feature_breakdown": feature_breakdown,
        "weights": {k: round(v, 6) for k, v in weights.items()},
    }

