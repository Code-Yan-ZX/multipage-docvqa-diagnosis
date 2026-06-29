"""
Soft Verifier: per-page likelihood scoring (0.0-1.0) for evidence relevance.

Unlike the hard verifier (binary accept/reject), this scores each page's relevance
to the question. Low-score pages still go to QA but get annotated "审慎参考".

Heuristic-based (not LLM) to keep latency low — reuses feature extraction patterns
from rerank.py.
"""

from __future__ import annotations

import re
from typing import Any

from modules.simpledoc_plus.rerank import (
    _extract_keywords as _rerank_extract_keywords,
    _extract_entities as _rerank_extract_entities,
    _extract_number_like_tokens,
    _tokenize,
)
from modules.simpledoc_plus.verifier import STOPWORDS

ANNOTATION_TAG = "审慎参考"
WARNING_PREFIX = "[审慎参考 - low relevance]"


def _extract_keywords(text: str) -> set[str]:
    """Extract meaningful keywords from text (non-stopword, length > 2)."""
    return _rerank_extract_keywords(text)


def _extract_entities(text: str) -> set[str]:
    """Extract named entities (capitalized phrases, acronyms)."""
    return _rerank_extract_entities(text)


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _normalize_summary(val: Any) -> str:
    """Normalize a page summary value to a string."""
    if isinstance(val, dict):
        return str(val.get("summary", val.get("title", "")))
    return str(val or "")


class SoftVerifier:
    """Scores each page's likelihood of containing answer-relevant information.

    Features (per page, all in [0, 1]):
    - keyword_overlap: fraction of question keywords found in page summary
    - entity_match: fraction of question entities found in page summary
    - numeric_match: fraction of question numbers found in page summary
    - retrieval_rank: 1 / (1 + rank) — inverted rank position
    - title_match: whether page title/caption keywords appear in question

    Default weights tuned for precision-oriented scoring.
    """

    DEFAULT_WEIGHTS = {
        "keyword_overlap": 0.35,
        "entity_match": 0.20,
        "numeric_match": 0.10,
        "retrieval_rank": 0.25,
        "title_match": 0.10,
    }

    def __init__(self, args) -> None:
        self.enabled = bool(getattr(args, "enable_soft_verifier", True))
        self.warning_threshold = float(
            getattr(args, "soft_verify_warn_threshold", 0.30)
        )
        self.weights = dict(self.DEFAULT_WEIGHTS)
        custom_weights = getattr(args, "soft_verify_weights", None)
        if custom_weights and isinstance(custom_weights, dict):
            self.weights.update(custom_weights)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score_pages(
        self,
        question: str,
        pages: list[int],
        page_summaries: dict[Any, Any] | None = None,
        document_summary: str = "",
    ) -> dict[int, float]:
        """Score each page's relevance likelihood (0.0-1.0).

        Args:
            question: The user's question.
            pages: Ordered list of page numbers (first = most relevant by retrieval).
            page_summaries: Dict mapping page number → summary string or dict.
            document_summary: Optional document-level summary.

        Returns:
            Dict mapping page number → likelihood score (0.0-1.0).
        """
        if not self.enabled or not pages:
            return {}

        # Extract question features
        q_keywords = _extract_keywords(question)
        q_entities = _extract_entities(question)
        q_numbers = set(_extract_number_like_tokens(question))
        q_tokens_lower = set(_tokenize(question.lower()))

        summary_map: dict[int, str] = {}
        for k, v in (page_summaries or {}).items():
            try:
                page = int(k)
            except (ValueError, TypeError):
                continue
            summary_map[page] = _normalize_summary(v)

        scores: dict[int, float] = {}
        for rank, page in enumerate(pages):
            summary = summary_map.get(page, "")
            features = self._compute_features(
                rank, page, summary, q_keywords, q_entities,
                q_numbers, q_tokens_lower,
            )
            scores[page] = self._weighted_score(features)

        return scores

    def annotate_page_context(
        self,
        pages: list[int],
        scores: dict[int, float],
        page_summaries: dict[Any, Any] | None = None,
    ) -> dict[int, str]:
        """Produce per-page annotations for the QA prompt.

        Returns:
            Dict mapping page number → annotation string.
            Low-score pages get "[审慎参考 - low relevance]" prefix.
        """
        annotations: dict[int, str] = {}
        if not self.enabled:
            return annotations

        summary_map: dict[int, str] = {}
        for k, v in (page_summaries or {}).items():
            try:
                page = int(k)
            except (ValueError, TypeError):
                continue
            summary_map[page] = _normalize_summary(v)

        for page in pages:
            score = scores.get(page, 0.5)
            summary = summary_map.get(page, "")

            if score < self.warning_threshold:
                annotations[page] = (
                    f"[{ANNOTATION_TAG} - relevance confidence: {score:.2f}] {summary}"
                )
            else:
                annotations[page] = summary

        return annotations

    def get_confidence_distribution(self, scores: dict[int, float]) -> dict:
        """Return summary statistics of the confidence distribution."""
        if not scores:
            return {
                "count": 0, "mean": 0.0, "min": 0.0, "max": 0.0,
                "below_threshold": 0,
            }

        vals = list(scores.values())
        below = sum(1 for v in vals if v < self.warning_threshold)
        return {
            "count": len(vals),
            "mean": round(sum(vals) / len(vals), 4) if vals else 0.0,
            "min": round(min(vals), 4),
            "max": round(max(vals), 4),
            "below_threshold": below,
            "below_threshold_ratio": round(below / len(vals), 4) if vals else 0.0,
        }

    # ------------------------------------------------------------------
    # Feature computation
    # ------------------------------------------------------------------

    def _compute_features(
        self,
        rank: int,
        page: int,
        summary: str,
        q_keywords: set[str],
        q_entities: set[str],
        q_numbers: set[str],
        q_tokens_lower: set[str],
    ) -> dict[str, float]:
        """Compute per-page feature scores."""
        summary_lower = summary.lower()
        summary_tokens = set(_tokenize(summary_lower))
        summary_numbers = set(_extract_number_like_tokens(summary))

        # Keyword overlap
        if q_keywords:
            keyword_overlap = len(q_keywords & summary_tokens) / len(q_keywords)
        else:
            keyword_overlap = 0.5

        # Entity match
        if q_entities:
            entity_match = sum(
                1 for e in q_entities if e in summary_lower
            ) / len(q_entities)
        else:
            entity_match = 0.5

        # Numeric match
        if q_numbers:
            numeric_match = len(q_numbers & summary_numbers) / len(q_numbers)
        else:
            numeric_match = 0.5

        # Retrieval rank (inverted)
        retrieval_rank = 1.0 / (1.0 + rank)

        # Title/caption relevance
        title_match = self._compute_title_match(summary_lower, q_tokens_lower)

        return {
            "keyword_overlap": _clip01(keyword_overlap),
            "entity_match": _clip01(entity_match),
            "numeric_match": _clip01(numeric_match),
            "retrieval_rank": _clip01(retrieval_rank),
            "title_match": _clip01(title_match),
        }

    def _compute_title_match(
        self, summary_lower: str, q_tokens_lower: set[str],
    ) -> float:
        """Check if question tokens appear in title-like parts of summary."""
        # Look for title patterns: "Title:", capitalized phrases at start
        title_candidates = []
        # Extract first sentence (often contains title)
        first_sent = summary_lower.split(".")[0] if summary_lower else ""
        title_candidates.append(first_sent)

        # Look for explicit title markers
        for m in re.finditer(
            r"(?:title|heading|section|caption|table|figure)\s*[:：]\s*(.+?)(?:\.|$)",
            summary_lower,
        ):
            title_candidates.append(m.group(1))

        if not q_tokens_lower:
            return 0.5

        title_text = " ".join(title_candidates)
        title_tokens = set(_tokenize(title_text))
        if not title_tokens:
            return 0.5

        return len(q_tokens_lower & title_tokens) / len(q_tokens_lower)

    def _weighted_score(self, features: dict[str, float]) -> float:
        """Combine features into a weighted score."""
        score = 0.0
        total_weight = 0.0
        for name, weight in self.weights.items():
            if name in features:
                score += weight * features[name]
                total_weight += weight
        if total_weight > 0:
            score /= total_weight
        return _clip01(score)
