from collections import defaultdict


def minmax_normalize(score_map: dict[int, float]) -> dict[int, float]:
    if not score_map:
        return {}
    vals = list(score_map.values())
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        return {k: 1.0 for k in score_map}
    return {k: (v - lo) / (hi - lo) for k, v in score_map.items()}


def fuse_page_scores(
    vision_scores: dict[int, float],
    text_scores: dict[int, float],
    alpha: float,
) -> dict[int, float]:
    v_norm = minmax_normalize(vision_scores)
    t_norm = minmax_normalize(text_scores)

    pages = set(v_norm) | set(t_norm)
    fused = {}
    for p in pages:
        fused[p] = alpha * v_norm.get(p, 0.0) + (1.0 - alpha) * t_norm.get(p, 0.0)
    return fused


def merge_candidate_scores(candidates: list[dict], page_scores: dict[int, float]) -> list[dict]:
    merged = []
    for c in candidates:
        page_id = int(c.get("page_id", -1))
        out = dict(c)
        out["score"] = float(out.get("score", 0.0) + page_scores.get(page_id, 0.0))
        merged.append(out)

    by_key = defaultdict(dict)
    for c in merged:
        key = (c.get("page_id"), c.get("block_id"), c.get("source_type"))
        if key not in by_key or c["score"] > by_key[key].get("score", -1e9):
            by_key[key] = c

    return sorted(by_key.values(), key=lambda x: x.get("score", 0.0), reverse=True)
