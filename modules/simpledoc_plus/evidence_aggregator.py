"""
Evidence Aggregator: RRF fusion with overlap penalty and context window management.

Enhances the basic rrf_merge() from caar.py with:
- Jaccard-based overlap detection → down-weight stale rounds
- Round weighting (newer = higher)
- Context window management (new pages first, old high-RRF fill remaining)
"""

from __future__ import annotations

from typing import Any


def rrf_merge(
    page_lists: list[list[int]],
    k: int = 60,
    round_weights: list[float] | None = None,
) -> list[int]:
    """Reciprocal Rank Fusion across multiple ranked page lists.

    RRF(page) = sum_{r in lists} weight_r * 1 / (k + rank_r(page))
    If a page is absent from a list, its contribution is 0.

    Args:
        page_lists: Each inner list is a ranked list of page numbers.
        k: RRF smoothing constant (default 60).
        round_weights: Optional per-list weight. If None, all lists weighted equally.

    Returns:
        Merged, deduplicated list of page numbers sorted by descending RRF score.
    """
    weights = round_weights or [1.0] * len(page_lists)
    scores: dict[int, float] = {}

    for list_idx, pages in enumerate(page_lists):
        w = weights[list_idx] if list_idx < len(weights) else 1.0
        for rank, page in enumerate(pages):
            scores[page] = scores.get(page, 0.0) + w / (k + rank)

    merged = sorted(scores.items(), key=lambda x: -x[1])
    return [page for page, _ in merged]


def _compute_jaccard(list_a: list[int], list_b: list[int]) -> float:
    """Compute Jaccard similarity between two page lists."""
    set_a = set(list_a)
    set_b = set(list_b)
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


class EvidenceAggregator:
    """Manages multi-round page accumulation with smart fusion.

    Key features:
    - RRF merge across all rounds
    - Overlap penalty: if consecutive rounds overlap > 70%, down-weight earlier round
    - Round recency weighting: newer rounds get slight bonus
    - Context window: caps at max_pages, new pages prioritized
    """

    def __init__(self, args) -> None:
        self.rrf_k = int(getattr(args, "fb_rrf_k", 60))
        self.max_pages = int(getattr(args, "max_pages", 25))
        self.overlap_threshold = float(
            getattr(args, "fb_overlap_threshold", 0.7)
        )
        self.overlap_penalty = float(
            getattr(args, "fb_overlap_penalty", 0.5)
        )
        self.recency_bonus = float(
            getattr(args, "fb_recency_bonus", 0.15)
        )
        # Internal state
        self._round_page_lists: list[list[int]] = []
        self._round_weights: list[float] = []
        self._overlap_stats: list[dict] = []

    def add_round(
        self,
        pages: list[int],
        round_idx: int,
    ) -> None:
        """Register a new round's page list and compute its weight."""
        self._round_page_lists.append(list(pages))

        # Compute base weight with recency bonus
        base_weight = 1.0
        if round_idx > 1:
            base_weight = 1.0 + self.recency_bonus * (round_idx - 1)

        # Check overlap with previous round
        overlap_stat = {"jaccard": 0.0, "penalized": False}
        if len(self._round_page_lists) >= 2:
            prev = self._round_page_lists[-2]
            curr = pages
            jaccard = _compute_jaccard(prev, curr)
            overlap_stat["jaccard"] = round(jaccard, 4)
            if jaccard > self.overlap_threshold:
                # Penalize the earlier round
                overlap_stat["penalized"] = True
                if len(self._round_weights) > 0:
                    self._round_weights[-1] *= self.overlap_penalty

        self._round_weights.append(base_weight)
        self._overlap_stats.append(overlap_stat)

    def accumulate(self) -> list[int]:
        """RRF-fuse all registered rounds into a single ranked page list."""
        if not self._round_page_lists:
            return []
        if len(self._round_page_lists) == 1:
            return self._round_page_lists[0][: self.max_pages]

        return rrf_merge(
            self._round_page_lists,
            k=self.rrf_k,
            round_weights=self._round_weights,
        )[: self.max_pages]

    def get_context_for_round(
        self,
        new_round_pages: list[int] | None = None,
        max_context: int | None = None,
    ) -> list[int]:
        """Arrange pages for QA: new pages first, then high-RRF from previous rounds.

        Args:
            new_round_pages: Pages from the current (newest) round.
            max_context: Override max pages for this call.

        Returns:
            Ordered list of page numbers for the QA prompt.
        """
        cap = max_context or self.max_pages
        new_pages = list(new_round_pages or [])

        if not self._round_page_lists:
            return new_pages[:cap]

        # 1. Start with new pages (deduplicated against previous)
        prev_all: set[int] = set()
        for rlist in self._round_page_lists:
            prev_all.update(rlist)

        truly_new = [p for p in new_pages if p not in prev_all]
        result = list(truly_new)

        # 2. Fill remaining with RRF-ranked pages from all rounds
        if len(result) < cap:
            all_ranked = self.accumulate()
            for p in all_ranked:
                if p not in result:
                    result.append(p)
                if len(result) >= cap:
                    break

        return result[:cap]

    def get_overlap_summary(self) -> list[dict]:
        """Return overlap statistics per round pair."""
        return list(self._overlap_stats)

    def reset(self) -> None:
        """Clear all accumulated state for a new sample."""
        self._round_page_lists = []
        self._round_weights = []
        self._overlap_stats = []
