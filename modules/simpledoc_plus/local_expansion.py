import re
from typing import Any


MULTIHOP_PATTERNS = [
    r"\band\b",
    r"\bcompare\b",
    r"\bdifference\b",
    r"\bboth\b",
    r"\bacross\b",
    r"\bsum\b",
    r"\btotal\b",
    r"\bcombined\b",
    r"\bbetween\b",
    r"\bfrom .* to\b",
]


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


def is_multihop_question(question: str) -> tuple[bool, list[str]]:
    reasons = []
    q = (question or "").lower()
    for pattern in MULTIHOP_PATTERNS:
        if re.search(pattern, q):
            reasons.append(pattern.replace(r"\b", ""))
    return len(reasons) > 0, reasons


def _seed_confidence(seed_page: int | None, page_scores: dict[str, Any]) -> float:
    if seed_page is None:
        return 0.0
    try:
        if str(seed_page) in page_scores:
            return float(page_scores[str(seed_page)])
        if seed_page in page_scores:
            return float(page_scores[seed_page])
    except Exception:
        return 0.0
    return 0.0


def expand_pages(
    question: str,
    pages: list[Any],
    page_scores: dict[str, Any] | None = None,
    max_page: int | None = None,
    max_extra_pages: int = 1,
    for_multihop_only: bool = True,
    min_seed_confidence: float = 0.65,
) -> dict[str, Any]:
    normalized = _normalize_pages(pages)
    scores = page_scores or {}
    is_multihop, multihop_reasons = is_multihop_question(question)
    seed_page = normalized[0] if normalized else None
    seed_conf = _seed_confidence(seed_page, scores)

    if max_extra_pages <= 0 or seed_page is None:
        return {
            "pages": normalized,
            "trace": {
                "enabled": True,
                "triggered": False,
                "reason": "no_seed_or_zero_budget",
                "is_multihop_question": is_multihop,
                "multihop_reasons": multihop_reasons,
                "seed_page": seed_page,
                "seed_confidence": round(float(seed_conf), 6),
                "added_pages": [],
            },
        }

    if for_multihop_only and not is_multihop:
        return {
            "pages": normalized,
            "trace": {
                "enabled": True,
                "triggered": False,
                "reason": "multihop_only_guard",
                "is_multihop_question": is_multihop,
                "multihop_reasons": multihop_reasons,
                "seed_page": seed_page,
                "seed_confidence": round(float(seed_conf), 6),
                "added_pages": [],
            },
        }

    if seed_conf < float(min_seed_confidence):
        return {
            "pages": normalized,
            "trace": {
                "enabled": True,
                "triggered": False,
                "reason": "seed_confidence_below_threshold",
                "is_multihop_question": is_multihop,
                "multihop_reasons": multihop_reasons,
                "seed_page": seed_page,
                "seed_confidence": round(float(seed_conf), 6),
                "min_seed_confidence": float(min_seed_confidence),
                "added_pages": [],
            },
        }

    candidates = []
    if seed_page - 1 > 0:
        candidates.append(seed_page - 1)
    if max_page is None or seed_page + 1 <= int(max_page):
        candidates.append(seed_page + 1)

    added = []
    existing = set(normalized)
    for p in candidates:
        if p in existing:
            continue
        added.append(p)
        existing.add(p)
        if len(added) >= int(max_extra_pages):
            break

    expanded = normalized + added
    return {
        "pages": expanded,
        "trace": {
            "enabled": True,
            "triggered": len(added) > 0,
            "reason": "neighbor_expansion",
            "is_multihop_question": is_multihop,
            "multihop_reasons": multihop_reasons,
            "seed_page": seed_page,
            "seed_confidence": round(float(seed_conf), 6),
            "neighbors_considered": candidates,
            "added_pages": added,
            "max_extra_pages": int(max_extra_pages),
        },
    }

