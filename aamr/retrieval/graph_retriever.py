import math
import re
from collections import Counter

from aamr.retrieval.query_router import route_question
from aamr.utils.io_utils import load_json


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _cosine_from_counts(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = 0.0
    for k, va in a.items():
        dot += va * b.get(k, 0.0)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class GraphRetriever:
    def __init__(self, block_index_file: str) -> None:
        self.block_index = load_json(block_index_file, default={}) or {}
        self.docs = self.block_index.get("docs", {})

    def retrieve(
        self,
        doc_id: str,
        question: str,
        topk_blocks: int = 15,
        preferred_pages: set[int] | None = None,
    ) -> tuple[str, list[dict]]:
        doc = self.docs.get(doc_id)
        if not doc:
            return route_question(question), []

        route = route_question(question)
        q_counter = Counter(_tokenize(question))
        preferred_pages = preferred_pages or set()

        candidates = []
        for page_id, page_data in doc.get("pages", {}).items():
            try:
                page_int = int(page_id)
            except Exception:
                continue

            for b in page_data.get("blocks", []):
                text_counter = Counter(_tokenize(b.get("text", "")))
                sim = _cosine_from_counts(q_counter, text_counter)

                btype = b.get("block_type", "body")
                type_boost = 1.0
                if route == "table_or_stat":
                    if btype == "table":
                        type_boost = 1.35
                    elif btype == "figure_caption":
                        type_boost = 1.15
                elif route == "global_overview":
                    if btype == "title":
                        type_boost = 1.20
                    elif btype == "body":
                        type_boost = 1.08

                page_prior = 1.0
                if preferred_pages and page_int in preferred_pages:
                    page_prior = 1.15

                score = sim * type_boost * page_prior
                candidates.append(
                    {
                        "page_id": page_int,
                        "block_id": b.get("block_id", ""),
                        "bbox": b.get("bbox", [0, 0, 0, 0]),
                        "score": float(score),
                        "source_type": "block",
                        "block_type": btype,
                    }
                )

        candidates = sorted(candidates, key=lambda x: x["score"], reverse=True)
        return route, candidates[:topk_blocks]
