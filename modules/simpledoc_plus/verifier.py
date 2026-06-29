import re
from typing import Any


INSUFFICIENT_RESPONSE_TEXT = (
    "The document does not contain sufficient evidence to answer the question."
)
CONFLICT_RESPONSE_TEXT = (
    "The document contains conflicting evidence and cannot support a reliable answer."
)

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

ABSTAIN_HINT_PATTERNS = [
    r"\bnot\s+answerable\b",
    r"\binsufficient\b",
    r"\bnot\s+enough\s+information\b",
    r"\bcannot\s+determine\b",
    r"\bunable\s+to\s+determine\b",
    r"\bnot\s+found\b",
    r"\bunknown\b",
    r"\bno\s+evidence\b",
]

CONFLICT_HINT_PATTERNS = [
    r"\bconflict(?:ing)?\b",
    r"\binconsistent\b",
    r"\bcontradict(?:ion|ory)?\b",
]

NUMERIC_NEED_PATTERNS = [
    r"\bhow\s+many\b",
    r"\bwhat\s+percent",
    r"\bpercentage\b",
    r"\brate\b",
    r"\bnumber\b",
    r"\bsum\b",
    r"\btotal\b",
    r"\byear\b",
    r"\bdate\b",
]


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _extract_keywords(text: str) -> set[str]:
    return {t for t in _tokenize(text) if len(t) > 2 and t not in STOPWORDS}


def _extract_entities(question: str) -> set[str]:
    ents = set()
    for m in re.findall(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b", question or ""):
        ents.add(m.lower().strip())
    for m in re.findall(r"\b[A-Z]{2,}\b", question or ""):
        ents.add(m.lower().strip())
    return {e for e in ents if e}


def _extract_numbers(text: str) -> set[str]:
    return set(re.findall(r"\b\d+(?:\.\d+)?%?\b", (text or "").lower()))


def _extract_units(text: str) -> set[str]:
    return {
        u.lower()
        for u in re.findall(
            r"\b(?:kg|g|mg|km|m|cm|mm|mile|miles|hour|hours|day|days|month|months|year|years|usd|dollar|dollars|%)\b",
            (text or "").lower(),
        )
    }


def _needs_numeric_answer(question: str) -> bool:
    q = (question or "").lower()
    return any(re.search(p, q) for p in NUMERIC_NEED_PATTERNS)


def _has_pattern(text: str, patterns: list[str]) -> bool:
    text = text or ""
    return any(re.search(p, text, flags=re.IGNORECASE) for p in patterns)


def _to_page_scores(page_scores: dict[Any, Any] | None) -> dict[int, float]:
    out = {}
    for k, v in (page_scores or {}).items():
        try:
            page = int(k)
            out[page] = float(v)
        except Exception:
            continue
    return out


def _to_page_summaries(page_summaries: dict[Any, Any] | None) -> dict[int, str]:
    out = {}
    for k, v in (page_summaries or {}).items():
        try:
            page = int(k)
        except Exception:
            continue
        out[page] = str(v or "")
    return out


def _normalize_pages(pages: list[Any] | None) -> list[int]:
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


class PostHocVerifier:
    def __init__(self, args) -> None:
        self.enable_verifier = bool(getattr(args, "enable_verifier", False))
        self.mode = str(getattr(args, "verifier_mode", "none") or "none").lower()
        self.answerable_threshold = float(
            getattr(args, "verifier_answerable_threshold", 0.45)
        )
        self.insufficient_threshold = float(
            getattr(args, "verifier_insufficient_threshold", 0.80)
        )
        self.conflict_threshold = float(
            getattr(args, "verifier_conflict_threshold", 0.85)
        )

    @property
    def enabled(self) -> bool:
        return self.enable_verifier and self.mode != "none"

    def decide(
        self,
        question: str,
        qa_candidate_answer: str,
        qa_response_type: str = "answer",
        qa_raw_response: str = "",
        qa_input_pages: list[Any] | None = None,
        page_scores: dict[Any, Any] | None = None,
        page_summaries: dict[Any, Any] | None = None,
        document_summary: str = "",
    ) -> dict[str, Any]:
        answer_text = str(qa_candidate_answer or "").strip()
        response_type = str(qa_response_type or "").lower()

        if not self.enabled:
            return {
                "final_decision_label": "answerable",
                "final_response_text": answer_text,
                "verifier_signals": {
                    "enabled": False,
                    "mode": self.mode,
                    "note": "verifier_disabled",
                },
                "verifier_scores": {},
            }

        pages = _normalize_pages(qa_input_pages)
        score_map = _to_page_scores(page_scores)
        summary_map = _to_page_summaries(page_summaries)

        evidence_chunks = [document_summary or ""]
        for p in pages:
            if p in summary_map:
                evidence_chunks.append(summary_map[p])
        evidence_text = "\n".join(chunk for chunk in evidence_chunks if chunk).strip()

        evidence_tokens = set(_tokenize(evidence_text))
        evidence_lower = evidence_text.lower()
        evidence_numbers = _extract_numbers(evidence_text)
        evidence_units = _extract_units(evidence_text)

        q_keywords = _extract_keywords(question)
        q_entities = _extract_entities(question)
        q_numbers = _extract_numbers(question)
        q_units = _extract_units(question)
        numeric_needed = _needs_numeric_answer(question) or bool(q_numbers)

        if q_keywords:
            keyword_coverage = len(q_keywords & evidence_tokens) / len(q_keywords)
        else:
            keyword_coverage = 0.5

        if q_entities:
            entity_hit = sum(1 for e in q_entities if e in evidence_lower) / len(q_entities)
        else:
            entity_hit = 0.5

        numeric_parts = []
        if q_numbers:
            numeric_parts.append(len(q_numbers & evidence_numbers) / len(q_numbers))
        if q_units:
            numeric_parts.append(len(q_units & evidence_units) / len(q_units))
        numeric_hit = sum(numeric_parts) / len(numeric_parts) if numeric_parts else 0.5

        abstain_hint = (
            response_type in {"not_answerable", "no_pages", "no_response"}
            or _has_pattern(answer_text, ABSTAIN_HINT_PATTERNS)
            or _has_pattern(qa_raw_response, ABSTAIN_HINT_PATTERNS)
        )
        conflict_hint = _has_pattern(answer_text, CONFLICT_HINT_PATTERNS) or _has_pattern(
            qa_raw_response, CONFLICT_HINT_PATTERNS
        )

        answer_keywords = _extract_keywords(answer_text)
        if answer_keywords:
            answer_in_evidence = len(answer_keywords & evidence_tokens) / len(answer_keywords)
        else:
            answer_in_evidence = 0.5

        answer_numbers = _extract_numbers(answer_text)
        if answer_numbers:
            answer_number_supported = len(answer_numbers & evidence_numbers) / len(answer_numbers)
        else:
            answer_number_supported = 0.5

        top_gap_available = False
        top_gap_conf = 0.5
        top1_score = None
        top2_score = None
        if pages:
            scored_pages = [(p, score_map.get(p)) for p in pages if p in score_map]
            if len(scored_pages) >= 2:
                top1_score = float(scored_pages[0][1])
                top2_score = float(scored_pages[1][1])
                gap = top1_score - top2_score
                top_gap_conf = _clip01((gap + 0.15) / 0.40)
                top_gap_available = True
            elif len(scored_pages) == 1:
                top1_score = float(scored_pages[0][1])
                top_gap_conf = 0.6
                top_gap_available = True

        distinct_evidence_numbers = len(evidence_numbers)
        numeric_spread_risk = (
            len(pages) >= 2 and distinct_evidence_numbers >= 5 and keyword_coverage < 0.55
        )

        insufficient_score = _clip01(
            0.35 * (1.0 - keyword_coverage)
            + 0.15 * (1.0 - entity_hit)
            + 0.15 * ((1.0 - numeric_hit) if numeric_needed else 0.0)
            + 0.25 * (1.0 if abstain_hint else 0.0)
            + 0.10 * (1.0 - answer_in_evidence)
        )

        conflict_score = _clip01(
            0.45 * (1.0 if conflict_hint else 0.0)
            + 0.35
            * (1.0 if (answer_numbers and answer_number_supported < 1e-6) else 0.0)
            + 0.20 * (1.0 if numeric_spread_risk else 0.0)
        )

        answerable_score = _clip01(
            0.35 * keyword_coverage
            + 0.15 * entity_hit
            + 0.10 * numeric_hit
            + 0.15 * top_gap_conf
            + 0.15 * answer_in_evidence
            + 0.10 * answer_number_supported
            - 0.25 * (1.0 if abstain_hint else 0.0)
        )

        decision_label = "answerable"
        if self.mode == "rule_based":
            if (
                conflict_score >= self.conflict_threshold
                and answerable_score < self.answerable_threshold
            ):
                decision_label = "conflict"
            elif (
                insufficient_score >= self.insufficient_threshold
                and answerable_score < self.answerable_threshold
            ):
                decision_label = "insufficient"
        else:  # score_based
            if (
                conflict_score >= self.conflict_threshold
                and conflict_score >= insufficient_score + 0.05
                and answerable_score < self.answerable_threshold
            ):
                decision_label = "conflict"
            elif (
                insufficient_score >= self.insufficient_threshold
                and answerable_score < self.answerable_threshold
            ):
                decision_label = "insufficient"

        if decision_label == "answerable":
            final_response_text = answer_text
        elif decision_label == "conflict":
            final_response_text = CONFLICT_RESPONSE_TEXT
        else:
            final_response_text = INSUFFICIENT_RESPONSE_TEXT

        missing_signals = []
        if not pages:
            missing_signals.append("qa_input_pages")
        if not evidence_text:
            missing_signals.append("evidence_text")
        if not top_gap_available:
            missing_signals.append("retrieval_top_gap")

        signals = {
            "enabled": True,
            "mode": self.mode,
            "qa_response_type": response_type,
            "qa_abstain_hint": bool(abstain_hint),
            "conflict_hint_from_qa_text": bool(conflict_hint),
            "keyword_coverage": round(float(keyword_coverage), 6),
            "entity_hit": round(float(entity_hit), 6),
            "numeric_hit": round(float(numeric_hit), 6),
            "answer_in_evidence": round(float(answer_in_evidence), 6),
            "answer_number_supported": round(float(answer_number_supported), 6),
            "numeric_needed": bool(numeric_needed),
            "retrieval_top_gap_available": bool(top_gap_available),
            "top1_score": round(float(top1_score), 6) if top1_score is not None else None,
            "top2_score": round(float(top2_score), 6) if top2_score is not None else None,
            "distinct_evidence_number_count": distinct_evidence_numbers,
            "numeric_spread_risk": bool(numeric_spread_risk),
            "missing_signals": missing_signals,
        }

        scores = {
            "answerable_score": round(float(answerable_score), 6),
            "insufficient_score": round(float(insufficient_score), 6),
            "conflict_score": round(float(conflict_score), 6),
            "answerable_threshold": float(self.answerable_threshold),
            "insufficient_threshold": float(self.insufficient_threshold),
            "conflict_threshold": float(self.conflict_threshold),
        }

        return {
            "final_decision_label": decision_label,
            "final_response_text": final_response_text,
            "verifier_signals": signals,
            "verifier_scores": scores,
        }

