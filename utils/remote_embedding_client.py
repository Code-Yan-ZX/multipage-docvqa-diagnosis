"""
Client for remote ColQwen embedding server.

Enables query embedding + MaxSim scoring without local ColQwen installation.
Call the ColQwen server at 10.8.21.255:8001 for embedding operations.
"""

import base64
import json
import requests
from typing import Optional


class RemoteColQwenClient:
    def __init__(self, base_url: str = "http://10.8.21.255:8001", timeout: int = 30):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def health(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/health", timeout=5)
            return r.status_code == 200
        except Exception:
            return False

    def embed_query(self, query: str):
        """Embed a query and return multi-vector embeddings tensor (needs torch)."""
        import torch
        import numpy as np
        r = requests.post(
            f"{self.base_url}/embed_query",
            json={"query": query},
            timeout=self.timeout,
        )
        r.raise_for_status()
        data = r.json()
        buf = base64.b64decode(data["embeddings_b64"])
        arr = np.frombuffer(buf, dtype=getattr(np, data["dtype"])).reshape(data["shape"])
        return torch.from_numpy(arr)

    def score_pages(
        self,
        query: str,
        page_embeddings,  # torch.Tensor — needs torch installed locally
        max_pages: int = 30,
    ) -> list:
        """Score query against page embeddings and return ranked pages (needs torch)."""
        import torch
        import numpy as np
        emb_cpu = page_embeddings.cpu()
        buf = emb_cpu.numpy().tobytes()
        payload = {
            "query": query,
            "page_embeddings_b64": base64.b64encode(buf).decode("ascii"),
            "page_embeddings_shape": list(emb_cpu.shape),
            "page_embeddings_dtype": str(emb_cpu.dtype).split(".")[-1],
            "max_pages": max_pages,
        }
        r = requests.post(
            f"{self.base_url}/score_pages",
            json=payload,
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()["ranked_pages"]

    def score_query_on_doc(
        self,
        query: str,
        doc_id: str,
        embeddings_dir: str = "data/MMLongBench/embeddings",
        max_pages: int = 30,
    ) -> dict:
        """Score query against a doc's pre-computed embeddings (local load + remote score)."""
        import torch
        import os
        # Find the .pt file for this doc_id
        pt_path = os.path.join(embeddings_dir, f"{doc_id}.pt")
        if not os.path.exists(pt_path):
            # Try fuzzy match
            candidates = [
                f for f in os.listdir(embeddings_dir)
                if f.endswith(".pt") and doc_id.replace(".pdf", "") in f.replace(".pt", "")
            ]
            if candidates:
                pt_path = os.path.join(embeddings_dir, candidates[0])
            else:
                raise FileNotFoundError(f"No embedding file found for doc_id={doc_id}")
        page_embeddings = torch.load(pt_path, map_location="cpu")
        ranked = self.score_pages(query, page_embeddings, max_pages=max_pages)
        return {"ranked_pages": ranked}


# Module-level singleton
_client: Optional[RemoteColQwenClient] = None


def get_remote_colqwen_client(base_url: Optional[str] = None) -> RemoteColQwenClient:
    global _client
    if _client is None:
        url = base_url or "http://10.8.21.255:8001"
        _client = RemoteColQwenClient(url)
    return _client
