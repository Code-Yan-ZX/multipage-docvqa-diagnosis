"""
Conflict Detector: lightweight cross-page conflict detection for multi-document QA.

Checks for contradictory claims across evidence pages (e.g., different numbers
for the same entity) and generates warning annotations for the VLM prompt.

Heuristic-based — uses regex entity extraction and numeric comparison, not LLM.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from modules.simpledoc_plus.rerank import (
    _extract_entities,
    _extract_number_like_tokens,
    _tokenize,
)


def _normalize_summary(val: Any) -> str:
    """Normalize a page summary value to a string."""
    if isinstance(val, dict):
        return str(val.get("summary", ""))
    return str(val or "")


def _extract_number_pairs(text: str) -> list[tuple[str, str]]:
    """Extract (entity/context, number) pairs from text.

    Looks for patterns like:
    - "$X million", "X percent", "X%"
    - "revenue of $X", "X employees"
    - Numbers near capitalized entities
    """
    pairs = []
    numbers = list(re.finditer(r"\b(\d+(?:\.\d+)?)\s*(%|million|billion|thousand|percent)?", text))
    entities = list(re.finditer(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b", text))

    for n_match in numbers:
        num_val = n_match.group(1)
        num_pos = n_match.start()

        # Find the closest preceding entity within 50 chars
        closest_entity = None
        closest_dist = 999
        for e_match in entities:
            if e_match.end() <= num_pos and (num_pos - e_match.end()) < 50:
                dist = num_pos - e_match.end()
                if dist < closest_dist:
                    closest_dist = dist
                    closest_entity = e_match.group(1).lower()

        if closest_entity:
            pairs.append((closest_entity, num_val))
        else:
            # Use surrounding text as context
            ctx_start = max(0, num_pos - 30)
            ctx_end = min(len(text), num_pos + 30)
            ctx = text[ctx_start:ctx_end].strip()
            pairs.append((f"context:[{ctx}]", num_val))

    return pairs


class ConflictDetector:
    """Detects contradictory claims across evidence pages.

    For multi-document (MUL) scenarios, groups pages by evidence source
    if available, then cross-compares numeric claims.
    """

    def __init__(self, args) -> None:
        self.enabled = bool(getattr(args, "enable_conflict_detector", True))
        self.conflict_threshold = float(
            getattr(args, "conflict_threshold", 0.7)
        )
        # Consider conflict only if numeric difference exceeds this ratio
        self.numeric_diff_ratio = float(
            getattr(args, "conflict_numeric_ratio", 0.05)
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(
        self,
        question: str,
        pages: list[int],
        page_summaries: dict[Any, Any] | None = None,
        per_page_scores: dict[int, float] | None = None,
        evidence_sources: list[str] | None = None,
    ) -> dict:
        """Detect conflicts across pages.

        Returns a ConflictReport dict:
        {
            "has_conflicts": bool,
            "conflict_pairs": [{"page_a": int, "page_b": int, "description": str}, ...],
            "conflict_summary": str  (human-readable, for prompt injection),
            "source_groups": {source: [pages], ...}  (if evidence_sources available)
        }
        """
        if not self.enabled or len(pages) < 2:
            return self._empty_report()

        summary_map: dict[int, str] = {}
        for k, v in (page_summaries or {}).items():
            try:
                page = int(k)
            except (ValueError, TypeError):
                continue
            summary_map[page] = _normalize_summary(v)

        # Group pages by source if available
        source_groups: dict[str, list[int]] = {}
        if evidence_sources and len(evidence_sources) == len(pages):
            for page, src in zip(pages, evidence_sources):
                source_groups.setdefault(str(src), []).append(page)
        else:
            source_groups["all"] = list(pages)

        # Extract claims per page
        page_claims: dict[int, list[tuple[str, str]]] = {}
        for page in pages:
            summary = summary_map.get(page, "")
            if summary:
                page_claims[page] = _extract_number_pairs(summary)

        # Cross-compare claims
        conflicts = self._find_conflicts(
            pages, page_claims, summary_map, source_groups,
        )

        has_conflicts = len(conflicts) > 0
        conflict_summary = self._build_summary(conflicts) if has_conflicts else ""

        return {
            "has_conflicts": has_conflicts,
            "conflict_pairs": conflicts,
            "conflict_summary": conflict_summary,
            "source_groups": {
                src: pg_list for src, pg_list in source_groups.items()
            },
        }

    def build_conflict_context(self, report: dict) -> str:
        """Format conflict findings for injection into VLM prompt.

        Returns an empty string if no conflicts, otherwise a warning block.
        """
        if not report.get("has_conflicts"):
            return ""

        lines = [
            "",
            "=" * 40,
            "ATTENTION: POTENTIAL EVIDENCE CONFLICTS DETECTED",
            "The following pages may contain contradictory information.",
            "Please cross-check these claims and indicate which is more reliable.",
            "",
        ]
        for cp in report.get("conflict_pairs", [])[:5]:
            lines.append(
                f"  Page {cp['page_a']} vs Page {cp['page_b']}: {cp['description']}"
            )
        lines.append("=" * 40)
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Conflict finding
    # ------------------------------------------------------------------

    def _find_conflicts(
        self,
        pages: list[int],
        page_claims: dict[int, list[tuple[str, str]]],
        summary_map: dict[int, str],
        source_groups: dict[str, list[int]],
    ) -> list[dict]:
        """Find conflicting numeric claims across pages."""
        conflicts: list[dict] = []

        if len(source_groups) > 1:
            # Cross-source comparison
            src_list = list(source_groups.values())
            for i in range(len(src_list)):
                for j in range(i + 1, len(src_list)):
                    cross = self._compare_page_groups(
                        src_list[i], src_list[j], page_claims,
                    )
                    conflicts.extend(cross)
        else:
            # Within single source: compare all page pairs
            for i in range(len(pages)):
                for j in range(i + 1, len(pages)):
                    pi, pj = pages[i], pages[j]
                    pair_conflicts = self._compare_pages(
                        pi, pj, page_claims.get(pi, []), page_claims.get(pj, []),
                    )
                    conflicts.extend(pair_conflicts)

        # Deduplicate and limit
        seen = set()
        unique = []
        for c in conflicts:
            key = (min(c["page_a"], c["page_b"]), max(c["page_a"], c["page_b"]),
                   c["entity"])
            if key not in seen:
                seen.add(key)
                unique.append(c)

        return unique[:10]

    def _compare_page_groups(
        self,
        group_a: list[int],
        group_b: list[int],
        page_claims: dict[int, list[tuple[str, str]]],
    ) -> list[dict]:
        """Compare claims between two page groups."""
        conflicts = []
        for pa in group_a:
            for pb in group_b:
                pair = self._compare_pages(
                    pa, pb, page_claims.get(pa, []), page_claims.get(pb, []),
                )
                conflicts.extend(pair)
        return conflicts

    def _compare_pages(
        self,
        page_a: int,
        page_b: int,
        claims_a: list[tuple[str, str]],
        claims_b: list[tuple[str, str]],
    ) -> list[dict]:
        """Compare claims between two pages."""
        conflicts = []

        # Build entity → number lookup per page
        nums_a: dict[str, set[str]] = defaultdict(set)
        for entity, num in claims_a:
            nums_a[entity].add(num)
        nums_b: dict[str, set[str]] = defaultdict(set)
        for entity, num in claims_b:
            nums_b[entity].add(num)

        # Find entities appearing in both pages
        common = set(nums_a.keys()) & set(nums_b.keys())
        for entity in common:
            if "context:" in entity:  # skip context-only matches
                continue
            vals_a = nums_a[entity]
            vals_b = nums_b[entity]
            if vals_a != vals_b:
                try:
                    # Check if numeric difference is significant
                    all_vals = []
                    for v in vals_a | vals_b:
                        v_clean = v.rstrip("%")
                        all_vals.append(float(v_clean))
                    if len(all_vals) >= 2:
                        max_v, min_v = max(all_vals), min(all_vals)
                        if min_v > 0 and (max_v - min_v) / min_v > self.numeric_diff_ratio:
                            conflicts.append({
                                "page_a": page_a,
                                "page_b": page_b,
                                "entity": entity,
                                "values_a": sorted(vals_a),
                                "values_b": sorted(vals_b),
                                "description": (
                                    f"'{entity}' has different values: "
                                    f"Page {page_a}: {', '.join(sorted(vals_a))}, "
                                    f"Page {page_b}: {', '.join(sorted(vals_b))}"
                                ),
                            })
                except (ValueError, TypeError):
                    # Non-numeric comparison: simple string mismatch
                    conflicts.append({
                        "page_a": page_a,
                        "page_b": page_b,
                        "entity": entity,
                        "values_a": sorted(vals_a),
                        "values_b": sorted(vals_b),
                        "description": (
                            f"'{entity}' has conflicting claims: "
                            f"Page {page_a}: {', '.join(sorted(vals_a))}, "
                            f"Page {page_b}: {', '.join(sorted(vals_b))}"
                        ),
                    })

        return conflicts

    def _build_summary(self, conflicts: list[dict]) -> str:
        """Build a human-readable conflict summary."""
        if not conflicts:
            return ""
        lines = ["Evidence conflicts detected:"]
        for c in conflicts[:5]:
            lines.append(f"  - {c['description']}")
        return "\n".join(lines)

    @staticmethod
    def _empty_report() -> dict:
        return {
            "has_conflicts": False,
            "conflict_pairs": [],
            "conflict_summary": "",
            "source_groups": {},
        }
