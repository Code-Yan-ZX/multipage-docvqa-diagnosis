import math
import re
from collections import Counter

import numpy as np


FEATURE_NAMES = [
    "top1_score",
    "top2_score",
    "top3_mean",
    "top_margin",
    "score_std",
    "num_relevant_pages",
    "num_candidates",
    "table_ratio",
    "figure_ratio",
    "title_ratio",
    "route_table_or_stat",
    "route_global_overview",
    "route_default_page",
    "question_has_number",
    "question_len_tokens",
]


LABEL_MAP = {"sufficient": 0, "insufficient": 1, "contradictory": 2}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def build_feature_vector(
    question: str,
    route: str,
    fused_page_scores: dict[int, float],
    evidence_candidates: list[dict],
    relevant_pages: list[int],
) -> list[float]:
    sorted_scores = sorted(fused_page_scores.values(), reverse=True)
    top1 = float(sorted_scores[0]) if len(sorted_scores) >= 1 else 0.0
    top2 = float(sorted_scores[1]) if len(sorted_scores) >= 2 else 0.0
    top3_mean = float(np.mean(sorted_scores[:3])) if sorted_scores else 0.0
    margin = top1 - top2
    score_std = float(np.std(sorted_scores)) if sorted_scores else 0.0

    num_relevant_pages = float(len(relevant_pages))
    num_candidates = float(len(evidence_candidates))

    block_types = [c.get("block_type", "") for c in evidence_candidates]
    cnt = Counter(block_types)
    total = max(1.0, float(len(block_types)))
    table_ratio = cnt.get("table", 0) / total
    figure_ratio = cnt.get("figure_caption", 0) / total
    title_ratio = cnt.get("title", 0) / total

    route_table = 1.0 if route == "table_or_stat" else 0.0
    route_global = 1.0 if route == "global_overview" else 0.0
    route_default = 1.0 if route == "default_page" else 0.0

    tokens = _tokenize(question)
    has_number = 1.0 if re.search(r"\d", question or "") else 0.0
    q_len = float(len(tokens))

    vec = [
        top1,
        top2,
        top3_mean,
        margin,
        score_std,
        num_relevant_pages,
        num_candidates,
        float(table_ratio),
        float(figure_ratio),
        float(title_ratio),
        route_table,
        route_global,
        route_default,
        has_number,
        q_len,
    ]
    return vec


def weak_label_from_overlap(
    gt_pages: list[int],
    relevant_pages: list[int],
    evidence_candidates: list[dict],
) -> str:
    gt = set(int(p) for p in gt_pages)
    pred = set(int(p) for p in relevant_pages)
    if not gt:
        return "insufficient"

    overlap = len(gt & pred)
    overlap_ratio = overlap / max(1, len(gt))

    # Heuristic contradiction signal: multiple top candidates on different pages with table blocks
    top_cands = evidence_candidates[:5]
    top_pages = {int(c.get("page_id", -1)) for c in top_cands if c.get("page_id") is not None}
    top_types = [c.get("block_type", "") for c in top_cands]
    contradiction_signal = (
        len(top_pages) >= 3 and top_types.count("table") >= 2 and overlap_ratio < 0.5
    )

    if contradiction_signal:
        return "contradictory"
    if overlap_ratio >= 0.6:
        return "sufficient"
    if overlap == 0:
        return "insufficient"
    if overlap_ratio < 0.3 and len(pred) >= 4:
        return "contradictory"
    return "insufficient"
