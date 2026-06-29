"""
ColQwen2.5 embedding server for SimpleDoc retrieval.

Run on the A40 server (192.168.180.190):
    python colqwen_embedding_server.py --port 8001 --device cuda

Endpoints:
    POST /embed_query   — embed a text query and return multi-vector embeddings
    POST /score_pages   — score query against pre-loaded page embeddings (MaxSim)
    GET  /health        — health check
"""

import argparse
import base64
import json
import os
import io
import torch
import numpy as np
from PIL import Image
from typing import Optional
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


# ---- Globals ----
model = None
processor = None
device = None
page_embedding_cache: dict = {}


# ---- Request/Response models ----
class EmbedQueryRequest(BaseModel):
    query: str


class EmbedQueryResponse(BaseModel):
    # multi-vector embedding shape: [1, num_tokens, dim]
    shape: list[int]
    dtype: str
    embeddings_b64: str  # base64-encoded numpy buffer


class EmbedPagesRequest(BaseModel):
    images_b64: list[str]  # list of base64-encoded PNG images
    batch_size: int = 8    # inference batch size


class EmbedPagesResponse(BaseModel):
    shape: list[int]
    dtype: str
    embeddings_b64: str  # base64-encoded numpy buffer


class ScorePagesRequest(BaseModel):
    query: str
    # base64-encoded page embeddings (same format as .pt files)
    page_embeddings_b64: str
    page_embeddings_shape: list[int]
    page_embeddings_dtype: str
    max_pages: int = 30


class ScorePagesResponse(BaseModel):
    # ranked page indices (1-based) with scores
    ranked_pages: list[dict]  # [{"page": 1, "score": 0.85}, ...]


# ---- App lifecycle ----
@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, processor, device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ColQwenServer] Loading ColQwen2.5 on {device}...")
    from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor

    model_ref = _resolve_local_hf_snapshot("vidore/colqwen2.5-v0.2")
    processor = ColQwen2_5_Processor.from_pretrained(model_ref)
    model = ColQwen2_5.from_pretrained(
        model_ref, torch_dtype=torch.bfloat16
    ).to(device).eval()
    print(f"[ColQwenServer] Ready on {device}")
    yield
    print("[ColQwenServer] Shutting down")


app = FastAPI(title="ColQwen Embedding Server", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "device": str(device)}


@app.post("/embed_query", response_model=EmbedQueryResponse)
def embed_query(req: EmbedQueryRequest):
    if processor is None or model is None:
        raise HTTPException(503, "Model not loaded")
    with torch.no_grad():
        batch = processor.process_queries([req.query]).to(device)
        embeddings = model(**batch)
    # Move to CPU, convert bfloat16→float32 (numpy doesn't support bf16), and encode
    emb_cpu = embeddings.float().cpu()
    buf = emb_cpu.numpy().tobytes()
    import base64
    return EmbedQueryResponse(
        shape=list(emb_cpu.shape),
        dtype=str(emb_cpu.dtype).split(".")[-1],
        embeddings_b64=base64.b64encode(buf).decode("ascii"),
    )


@app.post("/embed_pages", response_model=EmbedPagesResponse)
def embed_pages(req: EmbedPagesRequest):
    """Embed PDF page images: PIL decode → ColQwen processor → model → base64 embeddings."""
    if processor is None or model is None:
        raise HTTPException(503, "Model not loaded")

    import io
    from PIL import Image

    # Decode base64 images to PIL
    pil_images = []
    for img_b64 in req.images_b64:
        img_bytes = base64.b64decode(img_b64)
        pil_images.append(Image.open(io.BytesIO(img_bytes)).convert("RGB"))

    # Process images through ColQwen processor (on CPU)
    batch_images = processor.process_images(pil_images).to(device)

    # Run model in batches
    total_pages = batch_images["input_ids"].shape[0]
    all_embeddings = []
    bs = req.batch_size
    with torch.no_grad():
        for i in range(0, total_pages, bs):
            mini_batch = {k: v[i:i + bs] for k, v in batch_images.items()}
            emb = model(**mini_batch)
            all_embeddings.append(emb.float().cpu())
            if device.type == "cuda":
                torch.cuda.empty_cache()

    result = torch.cat(all_embeddings, dim=0)
    buf = result.numpy().tobytes()
    return EmbedPagesResponse(
        shape=list(result.shape),
        dtype=str(result.dtype).split(".")[-1],
        embeddings_b64=base64.b64encode(buf).decode("ascii"),
    )


@app.post("/score_pages", response_model=ScorePagesResponse)
def score_pages(req: ScorePagesRequest):
    if processor is None or model is None:
        raise HTTPException(503, "Model not loaded")

    import base64
    # Decode page embeddings
    page_buf = base64.b64decode(req.page_embeddings_b64)
    page_dtype = getattr(torch, req.page_embeddings_dtype.split(".")[-1], torch.float32)
    page_emb = torch.from_numpy(
        np.frombuffer(page_buf, dtype=getattr(np, req.page_embeddings_dtype.split(".")[-1], np.float32))
    ).reshape(req.page_embeddings_shape).to(device)

    # Embed query
    with torch.no_grad():
        batch = processor.process_queries([req.query]).to(device)
        query_emb = model(**batch)

    # MaxSim scoring
    if page_emb.dtype != query_emb.dtype:
        page_emb = page_emb.to(dtype=query_emb.dtype)
    scores = processor.score_multi_vector(query_emb, page_emb)
    scores = scores.squeeze(0).tolist()

    # Rank pages (1-based)
    ranked = sorted(
        [{"page": i + 1, "score": round(s, 6)} for i, s in enumerate(scores)],
        key=lambda x: x["score"],
        reverse=True,
    )[:req.max_pages]

    return ScorePagesResponse(ranked_pages=ranked)


def _resolve_local_hf_snapshot(model_id: str) -> str:
    """Resolve a local HuggingFace snapshot path."""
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


if __name__ == "__main__":
    import uvicorn
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
