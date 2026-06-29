"""
Conservative Retry Gate: rule-based checks to skip unnecessary retry rounds.

Runs AFTER the verifier says "Retry" but BEFORE launching a new retrieval round.
If the current answer already looks reliable, the gate blocks the retry and keeps
the existing answer, preventing over-correction.

All rules are pure Python — no extra LLM calls.
"""

from __future__ import annotations

import re
from typing import Any


class RetryGate:
    """Rule-based gate to prevent unnecessary retrieval retries.

    Priority-ordered rules. The first rule to trigger skips the retry.
    """

    def __init__(self, args) -> None:
        self.max_rounds = int(getattr(args, "fb_max_iter", 2))
        # Thresholds
        self.short_answer_max_words = 15

    def should_skip_retry(
        self,
        answer: str,
        pages: list[int],
        page_summaries: dict[Any, Any],
        verifier_result: dict[str, Any],
        current_round: int = 1,
    ) -> tuple[bool, str]:
        """Check all gate rules in priority order.

        Returns (skip_retry: bool, reason: str).
        If skip_retry=True, the feedback loop should stop and keep current answer.
        """
        answer_text = str(answer or "").strip()
        if not answer_text:
            return False, ""

        # Normalise page summaries to text
        page_text = self._build_page_text(pages, page_summaries)

        # Rule 1: 数字保护 — answer contains a number found in retrieved pages
        if self._rule_number_protection(answer_text, page_text):
            return True, "number_protection"

        # Rule 2: 实体保护 — main nouns/proper nouns in answer found in pages
        if self._rule_entity_protection(answer_text, page_text):
            return True, "entity_protection"

        # Rule 3: 短答案保护 — short, non-NA answer
        if self._rule_short_answer(answer_text):
            return True, "short_answer_protection"

        # Rule 4: 置信保护 — verifier has no specific missing_info
        if self._rule_confidence(verifier_result):
            return True, "confidence_protection"

        return False, ""

    # ------------------------------------------------------------------
    # Rule implementations
    # ------------------------------------------------------------------

    def _rule_number_protection(self, answer: str, page_text: str) -> bool:
        """If answer contains a number AND that number appears in page text → skip."""
        numbers = re.findall(r"\b\d+(?:\.\d+)?%?\b", answer)
        if not numbers:
            return False

        for num in numbers:
            if num in page_text:
                return True
            # Try without % suffix
            clean = num.rstrip("%")
            if clean in page_text:
                return True

        return False

    def _rule_entity_protection(self, answer: str, page_text: str) -> bool:
        """If answer's main content words (>=4 chars, non-stopword) appear in page text → skip."""
        # Extract candidate entities: capitalized words, longer content words
        candidates = set()

        # Proper nouns (capitalized multi-word or single word)
        for m in re.findall(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*\b", answer):
            candidates.add(m.strip().lower())

        # Acronyms
        for m in re.findall(r"\b[A-Z]{2,}\b", answer):
            candidates.add(m.strip().lower())

        # Longer content words (>= 5 chars) that are likely meaningful
        _stopwords = {
            "the", "and", "for", "from", "with", "that", "this", "than",
            "which", "would", "could", "about", "their", "there", "these",
            "those", "have", "been", "were", "they", "them", "also", "into",
            "over", "after", "before", "between", "through", "during", "while",
            "according", "document", "report", "page", "pages", "question",
            "answer", "based", "information", "not", "answerable",
        }
        for word in re.findall(r"\b[a-zA-Z]{5,}\b", answer.lower()):
            if word not in _stopwords:
                candidates.add(word)

        page_lower = page_text.lower()
        match_count = 0
        for c in candidates:
            if c in page_lower:
                match_count += 1

        # Need at least 2 entity matches and at least 50% of candidates matched
        if len(candidates) >= 2 and match_count >= 2:
            return True
        if len(candidates) == 1 and match_count == 1:
            return True

        return False

    def _rule_short_answer(self, answer: str) -> bool:
        """If answer is short (< 15 words) and not 'Not answerable' → skip."""
        text = answer.strip()

        # Exclude explicit NA
        if re.match(r"^Not answerable", text, re.IGNORECASE):
            return False
        if text.lower() == "not answerable":
            return False
        if text.lower().startswith("the document does not contain"):
            return False

        word_count = len(text.split())
        return word_count < self.short_answer_max_words

    def _rule_confidence(self, verifier_result: dict[str, Any]) -> bool:
        """If verifier's missing_info is empty or None → skip."""
        missing_info = str(verifier_result.get("missing_info", "") or "").strip()
        return missing_info == ""

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_page_text(
        self, pages: list[int], page_summaries: dict[Any, Any]
    ) -> str:
        """Concatenate text from retrieved page summaries."""
        parts: list[str] = []
        for p in pages:
            val = page_summaries.get(p, page_summaries.get(str(p), None))
            if val is None:
                continue
            if isinstance(val, dict):
                text = str(val.get("summary", ""))
            else:
                text = str(val or "")
            if text.strip():
                parts.append(text)
        return " ".join(parts)
