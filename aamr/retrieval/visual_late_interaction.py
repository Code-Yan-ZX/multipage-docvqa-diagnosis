import os
from dataclasses import dataclass

import torch

from aamr.utils.io_utils import load_json

try:
    from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
except Exception:  # pragma: no cover - runtime dependency guard
    ColQwen2_5 = None
    ColQwen2_5_Processor = None


def resolve_local_hf_snapshot(model_id: str) -> str:
    repo_dir = os.path.expanduser(
        os.path.join("~/.cache/huggingface/hub", f"models--{model_id.replace('/', '--')}")
    )
    snapshots_dir = os.path.join(repo_dir, "snapshots")
    if not os.path.isdir(snapshots_dir):
        return model_id
    candidates = [
        os.path.join(snapshots_dir, d)
        for d in os.listdir(snapshots_dir)
        if os.path.isdir(os.path.join(snapshots_dir, d))
    ]
    if not candidates:
        return model_id
    candidates.sort(key=os.path.getmtime, reverse=True)
    return candidates[0]


@dataclass
class VisualScore:
    page_id: int
    score: float


class VisualLateInteractionRetriever:
    def __init__(
        self,
        page_index_file: str,
        model_id: str = "vidore/colqwen2.5-v0.2",
        device: str = "auto",
    ) -> None:
        self.page_index_file = page_index_file
        self.page_index = load_json(page_index_file, default={}) or {}
        self.docs = self.page_index.get("docs", {})
        self.model_id = model_id
        self.model_ref = resolve_local_hf_snapshot(model_id)
        self.device = (
            "cuda" if device == "auto" and torch.cuda.is_available() else device
        )
        if self.device == "auto":
            self.device = "cpu"
        if self.device == "cuda":
            try:
                free_mem, _ = torch.cuda.mem_get_info()
                # Keep retrieval robust under crowded GPUs.
                if free_mem < 2 * 1024**3:
                    self.device = "cpu"
            except Exception:
                pass
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        self.processor = None
        self.model = None
        self.model_ready = False
        self._embedding_cache = {}

        if ColQwen2_5 is not None and ColQwen2_5_Processor is not None:
            try:
                self.processor = ColQwen2_5_Processor.from_pretrained(
                    self.model_ref, local_files_only=True
                )
                self.model = ColQwen2_5.from_pretrained(
                    self.model_ref, torch_dtype=self.dtype, local_files_only=True
                ).to(self.device).eval()
                self.model_ready = True
            except Exception:
                self.model_ready = False

    def _switch_to_cpu(self) -> None:
        if self.device == "cpu":
            return
        self.device = "cpu"
        self.dtype = torch.float32
        try:
            if self.model is not None:
                self.model = self.model.to("cpu").eval()
        except Exception:
            self.model_ready = False
        for k, v in list(self._embedding_cache.items()):
            try:
                self._embedding_cache[k] = v.to("cpu")
            except Exception:
                self._embedding_cache.pop(k, None)

    def _load_doc_embeddings(self, doc_id: str) -> torch.Tensor | None:
        if doc_id in self._embedding_cache:
            return self._embedding_cache[doc_id]

        doc_info = self.docs.get(doc_id, {})
        emb_path = doc_info.get("embedding_path")
        if not emb_path or not os.path.exists(emb_path):
            return None

        page_embeddings = torch.load(emb_path, map_location="cpu")
        if page_embeddings.dtype != self.dtype:
            page_embeddings = page_embeddings.to(dtype=self.dtype)
        if self.device != "cpu":
            page_embeddings = page_embeddings.to(self.device)
        self._embedding_cache[doc_id] = page_embeddings
        return page_embeddings

    def _score_with_model(self, question: str, page_embeddings: torch.Tensor) -> list[float]:
        if not self.model_ready:
            return [0.0] * int(page_embeddings.shape[0])

        try:
            with torch.no_grad():
                query_batch = self.processor.process_queries([question]).to(self.device)
                query_embeddings = self.model(**query_batch)
                pe = page_embeddings
                if pe.device.type != self.device:
                    pe = pe.to(self.device)
                scores = self.processor.score_multi_vector(query_embeddings, pe)
            return scores.squeeze(0).float().cpu().tolist()
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and self.device == "cuda":
                torch.cuda.empty_cache()
                self._switch_to_cpu()
                return self._score_with_model(question, page_embeddings.to("cpu"))
            return [0.0] * int(page_embeddings.shape[0])

    def score_doc_pages(self, doc_id: str, question: str, topk_pages: int = 30) -> list[VisualScore]:
        page_embeddings = self._load_doc_embeddings(doc_id)
        if page_embeddings is None:
            return []

        scores = self._score_with_model(question, page_embeddings)
        page_ids = list(range(1, len(scores) + 1))
        pairs = sorted(zip(page_ids, scores), key=lambda x: x[1], reverse=True)
        return [VisualScore(page_id=p, score=float(s)) for p, s in pairs[:topk_pages]]
