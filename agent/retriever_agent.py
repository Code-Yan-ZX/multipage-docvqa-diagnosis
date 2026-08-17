from autogen import Agent, ConversableAgent
import os
import json
import hashlib
import torch
from modules.step02_page_retrieval import (
    query_llm_for_page_retrieval,
    extract_relevant_pages,
    extract_document_summary
)
from utils.openai_helper import initialize_client
from os.path import join


def _query_cache_key(doc_id: str, question: str) -> str:
    return hashlib.sha1(f"{doc_id}\n{question}".encode("utf-8")).hexdigest()


def _load_query_top_pages_cache(cache_path: str) -> dict:
    if not cache_path or not os.path.exists(cache_path):
        return {}
    with open(cache_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    entries = payload.get("entries", payload)
    cache = {}
    if isinstance(entries, dict):
        for key, value in entries.items():
            if isinstance(value, dict):
                top_pages = value.get("top_pages", [])
            else:
                top_pages = value
            if isinstance(top_pages, list):
                cache[key] = top_pages
    return cache


def _get_maxsim_scores(colqwen, embeddings_dir, doc_id, query):
    """Get MaxSim scores for all pages of a document via ColQwen server."""
    pt_path = os.path.join(embeddings_dir, f"{doc_id}.pt")
    if not os.path.exists(pt_path):
        candidates = [
            f for f in os.listdir(embeddings_dir)
            if f.endswith(".pt") and doc_id.replace(".pdf", "") in f.replace(".pt", "")
        ]
        if candidates:
            pt_path = os.path.join(embeddings_dir, candidates[0])
        else:
            return {}
    emb = torch.load(pt_path, map_location="cpu")
    if emb.dtype == torch.bfloat16:
        emb = emb.float()
    total = emb.shape[0]
    try:
        ranked = colqwen.score_pages(query, emb, max_pages=total)
        return {r["page"]: r["score"] for r in ranked}
    except Exception:
        return {}


def _format_summaries_with_scores(page_summaries, scores, top30):
    """Format page summaries with normalized MaxSim relevance scores."""
    top_scores = [scores.get(p, 0) for p in top30]
    max_score = max(top_scores) if top_scores else 1.0
    min_score = min(top_scores) if top_scores else 0.0
    score_range = max_score - min_score if max_score > min_score else 1.0

    lines = []
    for page_num in sorted(top30, key=lambda x: int(x)):
        pkey = str(page_num)
        val = page_summaries.get(pkey, page_summaries.get(str(int(page_num)), None))
        if val is None:
            continue
        summary = val.get("summary", str(val)) if isinstance(val, dict) else str(val)
        if not summary.strip():
            continue
        raw = scores.get(page_num, 0)
        normalized = (raw - min_score) / score_range
        lines.append(f"Page {page_num} [relevance: {normalized:.3f}]: {summary}")
    return "\n\n".join(lines)


def _get_top5_pages(scores, top30):
    """Return top-5 pages by MaxSim score within top-30."""
    sorted_pages = sorted(
        [(p, scores.get(p, 0)) for p in top30],
        key=lambda x: x[1], reverse=True,
    )
    return [p for p, _ in sorted_pages[:5]]


class RetrieverAgent(ConversableAgent):
    def __init__(self, args, **kwargs):
        super().__init__(name="RetrieverAgent", **kwargs)
        self.args = args
        self.client = initialize_client(args, base_url=args.base_url_retrieval, model_name=args.retrieval_model)

        self.query_top_pages_cache = _load_query_top_pages_cache(
            getattr(args, "query_top_pages_file", "")
        )

        self.use_maxsim_scores = getattr(args, "use_maxsim_scores", False)
        self.force_top5_maxsim = getattr(args, "force_top5_maxsim", False)
        self.budget_replace = getattr(args, "maxsim_budget_replace", False)
        self.retrieval_temperature = getattr(args, "retrieval_temperature", 0.6)
        self.embeddings_dir = getattr(args, "embeddings_dir", "data/MMLongBench/embeddings")

        if self.use_maxsim_scores:
            from utils.remote_embedding_client import RemoteColQwenClient
            self.colqwen = RemoteColQwenClient(
                getattr(args, "colqwen_url", "http://127.0.0.1:8001"), timeout=60
            )

        self.register_reply(trigger=[Agent, None], reply_func=custom_generate_reply, position=0)


def custom_generate_reply(agent, messages, sender, config):
    message = json.loads(messages[-1]["content"])
    doc_id = message["doc_id"]
    question = message["question"]

    summary_path = os.path.join(agent.args.summaries_dir, f"{doc_id}.json")
    with open(summary_path, "r", encoding="utf-8") as f:
        summary_data = json.load(f)

    page_summaries = summary_data.get("pages", {})
    original_summaries = page_summaries.copy()

    use_scored = getattr(agent, "use_maxsim_scores", False)
    force_top5 = getattr(agent, "force_top5_maxsim", False)
    budget_replace = getattr(agent, "budget_replace", False)
    retrieval_temp = getattr(agent, "retrieval_temperature", 0.6)
    embeddings_dir = getattr(agent, "embeddings_dir", "data/MMLongBench/embeddings")
    top30_pages = None

    if getattr(agent.args, "use_embedding_based_retrieval", False):
        cache_key = _query_cache_key(doc_id, question)
        cached_top_pages = agent.query_top_pages_cache.get(cache_key)
        if cached_top_pages:
            top_pages = [int(p) for p in cached_top_pages[:agent.args.max_page_retrieval]]
            top30_pages = top_pages
            page_summaries = {str(p): original_summaries[str(p)] for p in top_pages if str(p) in original_summaries}

    # --- MaxSim score injection ---
    formatted_summaries_override = None
    prompt_file = agent.args.retrieval_prompt_file
    maxsim_top5 = []

    if use_scored and top30_pages:
        scores = _get_maxsim_scores(agent.colqwen, embeddings_dir, doc_id, question)
        if scores:
            formatted_summaries_override = _format_summaries_with_scores(
                original_summaries, scores, top30_pages
            )
            prompt_file = "prompts/page_retrieval_prompt_scored.txt"
            if force_top5:
                maxsim_top5 = _get_top5_pages(scores, top30_pages)

    import time as _time
    import traceback as _tb
    max_retries = 3
    llm_response = None
    for _attempt in range(max_retries):
        try:
            llm_response = query_llm_for_page_retrieval(
                question,
                page_summaries,
                agent.args.retrieval_model,
                agent.client,
                agent.args.max_tokens_retrieval,
                prompt_file,
                temperature=retrieval_temp,
                formatted_summaries_override=formatted_summaries_override,
            )
        except Exception as _exc:
            print(f"[RetrieverAgent] LLM error (attempt {_attempt+1}/{max_retries}): {_exc}")
            _tb.print_exc()
            llm_response = None
        print(llm_response)
        if llm_response is not None and hasattr(llm_response, "content"):
            break
        if _attempt < max_retries - 1:
            _time.sleep(5)

    if llm_response is None or not hasattr(llm_response, "content"):
        return True, json.dumps({
            "doc_id": doc_id,
            "question": question,
            "relevant_pages": [],
            "document_summary": "",
            "error": "LLM failed"
        })

    relevant_pages = extract_relevant_pages(llm_response.content)
    document_summary = extract_document_summary(llm_response.content)

    # --- Force top-5 MaxSim pages ---
    if force_top5 and maxsim_top5:
        existing = set(relevant_pages)
        for p in maxsim_top5:
            if p not in existing:
                relevant_pages.append(p)

    # --- Fixed-budget MaxSim replacement (R2-3 control) ---
    # Budget is the LLM's own selection size. Build the union of the LLM
    # selection and the ColQwen top-MaxSim candidates, then keep exactly
    # `budget` pages: the highest-MaxSim ones, with LLM-selected pages kept
    # on score ties. This replaces lower-ranked selected pages with top-MaxSim
    # pages while keeping the page VOLUME identical to the baseline, so the
    # comparison against the append-based VGDA-force isolates retrieval
    # quality from context-volume effects. (Reviewer 2, major point 3.)
    if budget_replace and scores and top30_pages:
        budget = len(relevant_pages)
        seen = set()
        union = []
        for p in relevant_pages:
            if p not in seen:
                seen.add(p)
                union.append(p)
        for p in sorted(top30_pages, key=lambda x: scores.get(x, 0.0), reverse=True):
            if p not in seen:
                seen.add(p)
                union.append(p)
        keyed = [(scores.get(p, float("-inf")), p in set(relevant_pages), p) for p in union]
        keyed.sort(key=lambda x: (-x[0], -int(x[1])))
        relevant_pages = [p for _, _, p in keyed][: max(budget, 0)]

    result = {
        "doc_id": doc_id,
        "question": question,
        "relevant_pages": relevant_pages,
        "document_summary": document_summary
    }

    return True, json.dumps(result)
