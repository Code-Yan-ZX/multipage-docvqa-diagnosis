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
from modules.simpledoc_plus.hooks import apply_post_retrieval_hooks
from utils.openai_helper import initialize_client
from os.path import join

try:
    from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
    _HAS_COLPALI = True
except ImportError:
    ColQwen2_5 = None
    ColQwen2_5_Processor = None
    _HAS_COLPALI = False


def _resolve_local_hf_snapshot(model_id: str) -> str:
    """Resolve a local HuggingFace snapshot path if present, else return model_id."""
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


def _build_selected_page_summaries(page_summaries: dict, pages: list[int]) -> dict:
    out = {}
    for p in pages or []:
        key = str(p)
        if key not in page_summaries:
            continue
        entry = page_summaries.get(key, {})
        if isinstance(entry, dict):
            out[key] = str(entry.get("summary", ""))
        else:
            out[key] = str(entry or "")
    return out


class RetrieverPlusAgent(ConversableAgent):
    def __init__(self, args, **kwargs):
        super().__init__(name="RetrieverAgent", **kwargs)
        self.args = args
        self.client = initialize_client(
            args,
            base_url=args.base_url_retrieval,
            model_name=args.retrieval_model,
            timeout=getattr(args, "retrieval_timeout", None),
        )

        self.query_top_pages_cache = _load_query_top_pages_cache(
            getattr(args, "query_top_pages_file", "")
        )
        self.device = torch.device("cpu")
        self.processor_emb = None
        self.model_emb = None

        use_embedding = getattr(args, "use_embedding_based_retrieval", False)
        disable_live_query_embedding = getattr(args, "disable_live_query_embedding", False)

        # Set up online query embedding only when enabled and not forced to offline cache mode.
        if use_embedding and not disable_live_query_embedding:
            if not _HAS_COLPALI:
                print("[RetrieverAgent] colpali_engine not installed, using cache-only mode.")
            else:
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model_ref = _resolve_local_hf_snapshot("vidore/colqwen2.5-v0.2")
                try:
                    self.processor_emb = ColQwen2_5_Processor.from_pretrained(
                        model_ref, local_files_only=True
                    )
                    self.model_emb = ColQwen2_5.from_pretrained(
                        model_ref, torch_dtype=torch.bfloat16, local_files_only=True
                    ).to(self.device).eval()
                except Exception as exc:
                    print(f"[RetrieverAgent] Failed to load online embedding model, fallback to cache-only mode: {exc}")
                    self.processor_emb = None
                    self.model_emb = None

        self.register_reply(trigger=[Agent, None], reply_func=custom_generate_reply, position=0)

def custom_generate_reply(agent, messages, sender, config):
    message = json.loads(messages[-1]["content"])
    doc_id = message["doc_id"]
    question = message.get("updated_question") or message["question"]

    summary_path = os.path.join(agent.args.summaries_dir, f"{doc_id}.json")
    with open(summary_path, "r", encoding="utf-8") as f:
        summary_data = json.load(f)

    page_summaries = summary_data.get("pages", {})
    original_summaries = page_summaries.copy()

    top_pages = None
    cache_key = _query_cache_key(doc_id, question)
    cached_top_pages = agent.query_top_pages_cache.get(cache_key)
    if isinstance(cached_top_pages, list) and cached_top_pages:
        top_pages = []
        for page_id in cached_top_pages:
            try:
                page_int = int(page_id)
            except Exception:
                continue
            if page_int > 0:
                top_pages.append(page_int)
        top_pages = top_pages[:agent.args.max_page_retrieval] if top_pages else None

    if (
        top_pages is None
        and getattr(agent.args, "use_embedding_based_retrieval", False)
        and agent.model_emb is not None
        and agent.processor_emb is not None
    ):
        page_embeddings = torch.load(join(
            agent.args.data_base_path.replace("documents", "embeddings"),
            f"{doc_id.replace('.pdf', '.pt')}"
        ), map_location=agent.device)
        page_keys = list(range(1, len(page_embeddings) + 1))
        batch_queries = agent.processor_emb.process_queries([question]).to(agent.device)
        with torch.no_grad():
            query_embeddings = agent.model_emb(**batch_queries)
        if page_embeddings.dtype != query_embeddings.dtype:
            page_embeddings = page_embeddings.to(dtype=query_embeddings.dtype)
        scores = agent.processor_emb.score_multi_vector(query_embeddings, page_embeddings)
        scores = scores.squeeze(0).tolist()
        top_pages = [
            p for p, _ in sorted(
                zip(page_keys, scores), key=lambda x: x[1], reverse=True
            )[:agent.args.max_page_retrieval]
        ]

    if top_pages:
        filtered_summaries = {
            str(p): original_summaries[str(p)] for p in top_pages if str(p) in original_summaries
        }
        if filtered_summaries:
            page_summaries = filtered_summaries

    # Optional fast path for experiments: bypass retrieval LLM and use cached top pages directly.
    if getattr(agent.args, "use_cached_top_pages_only", False) and top_pages:
        relevant_pages = top_pages[: agent.args.max_page_retrieval]
        document_summary = (
            "retrieval_llm_skipped; using cached query_top_pages candidates directly."
        )
        hook_outputs = apply_post_retrieval_hooks(
            question=question,
            raw_pages=relevant_pages,
            page_summaries=original_summaries,
            args=agent.args,
        )
        qa_input_pages = hook_outputs.get("qa_input_pages", relevant_pages)
        selected_page_summaries = _build_selected_page_summaries(
            original_summaries,
            qa_input_pages,
        )

        result = {
            "doc_id": doc_id,
            "question": question,
            "relevant_pages": qa_input_pages,
            "document_summary": document_summary,
            "raw_topk_pages": hook_outputs.get("raw_topk_pages", relevant_pages),
            "reranked_topk_pages": hook_outputs.get("reranked_topk_pages", relevant_pages),
            "qa_input_pages": qa_input_pages,
            "page_scores": hook_outputs.get("page_scores", {}),
            "rerank_debug": hook_outputs.get("rerank_debug", {}),
            "local_expansion_trace": hook_outputs.get("local_expansion_trace", {}),
            "qa_budget_trace": hook_outputs.get("qa_budget_trace", {}),
            "selected_page_summaries": selected_page_summaries,
        }
        return True, json.dumps(result)

    llm_response = query_llm_for_page_retrieval(
        question,
        page_summaries,
        agent.args.retrieval_model,
        agent.client,
        agent.args.max_tokens_retrieval,
        agent.args.retrieval_prompt_file,
        timeout=getattr(agent.args, "retrieval_timeout", None),
    )

    if llm_response is None or not hasattr(llm_response, "content"):
        return True, json.dumps({
            "doc_id": doc_id,
            "question": question,
            "relevant_pages": [],
            "raw_topk_pages": [],
            "reranked_topk_pages": [],
            "qa_input_pages": [],
            "document_summary": "",
            "page_scores": {},
            "rerank_debug": {"enabled": False, "reason": "llm_failed"},
            "local_expansion_trace": {"enabled": False, "reason": "llm_failed"},
            "selected_page_summaries": {},
            "error": "LLM failed"
        })

    relevant_pages = extract_relevant_pages(llm_response.content)
    document_summary = extract_document_summary(llm_response.content)

    hook_outputs = apply_post_retrieval_hooks(
        question=question,
        raw_pages=relevant_pages,
        page_summaries=original_summaries,
        args=agent.args,
    )
    qa_input_pages = hook_outputs.get("qa_input_pages", relevant_pages)
    selected_page_summaries = _build_selected_page_summaries(
        original_summaries,
        qa_input_pages,
    )

    result = {
        "doc_id": doc_id,
        "question": question,
        "relevant_pages": qa_input_pages,
        "document_summary": document_summary,
        "raw_topk_pages": hook_outputs.get("raw_topk_pages", relevant_pages),
        "reranked_topk_pages": hook_outputs.get("reranked_topk_pages", relevant_pages),
        "qa_input_pages": qa_input_pages,
        "page_scores": hook_outputs.get("page_scores", {}),
        "rerank_debug": hook_outputs.get("rerank_debug", {}),
        "local_expansion_trace": hook_outputs.get("local_expansion_trace", {}),
        "qa_budget_trace": hook_outputs.get("qa_budget_trace", {}),
        "selected_page_summaries": selected_page_summaries,
    }

    return True, json.dumps(result)
