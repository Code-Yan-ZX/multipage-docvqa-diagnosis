#!/usr/bin/env python3
import argparse
import ast
import hashlib
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict
from types import SimpleNamespace

from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

# Some environments export socks proxies that break autogen/httpx initialization.
for _proxy_key in [
    "ALL_PROXY",
    "all_proxy",
    "HTTP_PROXY",
    "http_proxy",
    "HTTPS_PROXY",
    "https_proxy",
]:
    _val = os.environ.get(_proxy_key, "")
    if _val.lower().startswith("socks://"):
        os.environ.pop(_proxy_key, None)

from aamr.abstention.policy import decide_abstain
from aamr.retrieval.fusion import fuse_page_scores, merge_candidate_scores
from aamr.retrieval.graph_retriever import GraphRetriever
from aamr.retrieval.visual_late_interaction import VisualLateInteractionRetriever
from aamr.utils.io_utils import load_json, save_json
from aamr.verifier.feature_builder import build_feature_vector
from aamr.verifier.infer_verifier import VerifierInferencer
from modules.step03_target_page_qa import (
    convert_pdf_pages_to_base64_images,
    postprocess_answer,
    query_llm_with_images,
)
from utils.openai_helper import initialize_client


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AAMR end-to-end QA pipeline")
    parser.add_argument(
        "--mode",
        type=str,
        default="aamr_full",
        choices=[
            "baseline_aamr_no_verifier",
            "aamr_with_verifier_no_calibration",
            "aamr_full",
        ],
    )

    parser.add_argument("--input_file", type=str, default="data/MMLongBench/samples.json")
    parser.add_argument("--documents_dir", type=str, default="data/MMLongBench/documents")
    parser.add_argument(
        "--summaries_dir",
        type=str,
        default="data/MMLongBench/summary/qwen25_32b/summaries",
    )

    parser.add_argument(
        "--page_index_file",
        type=str,
        default="outputs/aamr/indexes/page_visual_index.json",
    )
    parser.add_argument(
        "--block_index_file",
        type=str,
        default="outputs/aamr/indexes/block_region_index.json",
    )

    parser.add_argument("--output_file", type=str, default="outputs/aamr/results.json")
    parser.add_argument(
        "--retrieval_cache_file",
        type=str,
        default="outputs/aamr/cache/retrieval_cache.json",
    )
    parser.add_argument(
        "--qa_cache_file",
        type=str,
        default="outputs/aamr/cache/qa_cache.json",
    )

    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--topk_pages", type=int, default=8)
    parser.add_argument("--topk_blocks", type=int, default=15)

    parser.add_argument(
        "--qa_model",
        type=str,
        default="Qwen/Qwen3-VL-8B-Instruct",
    )
    parser.add_argument("--qa_base_url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--qa_api_key_file", type=str, default="./local_vllm_api_key")
    parser.add_argument("--qa_timeout", type=float, default=240.0)
    parser.add_argument("--qa_max_tokens", type=int, default=2048)
    parser.add_argument(
        "--qa_prompt_file",
        type=str,
        default="prompts/aamr_doc_qa_prompt.txt",
    )

    parser.add_argument("--retrieval_model", type=str, default="zcjgpt3")
    parser.add_argument(
        "--retrieval_base_url",
        type=str,
        default="http://61.172.169.173:10883/v1",
    )
    parser.add_argument("--retrieval_api_key_file", type=str, default="./zcjgpt_api_key")
    parser.add_argument("--retrieval_timeout", type=float, default=120.0)
    parser.add_argument("--max_tokens_retrieval", type=int, default=2048)
    parser.add_argument(
        "--retrieval_prompt_file",
        type=str,
        default="prompts/aamr_page_retrieval_prompt.txt",
    )

    parser.add_argument("--verifier_dir", type=str, default="outputs/aamr/verifier")
    parser.add_argument("--sufficient_threshold", type=float, default=0.5)
    parser.add_argument("--contradictory_threshold", type=float, default=0.45)
    parser.add_argument("--min_margin", type=float, default=0.08)

    parser.add_argument("--image_dpi", type=int, default=150)
    parser.add_argument("--cache_seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subsample", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")

    return parser.parse_args()


def _summary_path(summaries_dir: str, doc_id: str) -> str:
    p1 = os.path.join(summaries_dir, f"{doc_id}.json")
    if os.path.exists(p1):
        return p1
    p2 = os.path.join(summaries_dir, doc_id)
    if os.path.exists(p2):
        return p2
    return p1


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _parse_gt_pages(x) -> list[int]:
    if isinstance(x, list):
        vals = x
    elif isinstance(x, str):
        try:
            vals = ast.literal_eval(x)
        except Exception:
            vals = []
    else:
        vals = []
    out = []
    for v in vals:
        try:
            iv = int(v)
            if iv > 0:
                out.append(iv)
        except Exception:
            continue
    return out


def _local_text_page_scores(question: str, page_summaries: dict[int, str]) -> dict[int, float]:
    q_tokens = _tokenize(question)
    if not q_tokens:
        return {}

    q_cnt = Counter(q_tokens)
    doc_freq = defaultdict(int)
    page_tfs = {}

    for page_id, text in page_summaries.items():
        toks = _tokenize(text)
        cnt = Counter(toks)
        page_tfs[int(page_id)] = cnt
        for tk in set(toks):
            doc_freq[tk] += 1

    n_pages = max(1, len(page_tfs))
    avg_len = sum(sum(c.values()) for c in page_tfs.values()) / n_pages

    scores = {}
    for page_id, cnt in page_tfs.items():
        dl = sum(cnt.values())
        bm25 = 0.0
        tfidf = 0.0
        for tk, qf in q_cnt.items():
            tf = cnt.get(tk, 0)
            if tf == 0:
                continue
            df = doc_freq.get(tk, 0)
            idf = math.log((n_pages - df + 0.5) / (df + 0.5) + 1.0)
            k1 = 1.2
            b = 0.75
            denom = tf + k1 * (1 - b + b * dl / max(avg_len, 1e-6))
            bm25 += idf * (tf * (k1 + 1)) / max(denom, 1e-6)
            tfidf += (1.0 + math.log(tf)) * idf * qf
        scores[page_id] = 0.65 * bm25 + 0.35 * tfidf
    return scores


def _hash_key(*parts: str) -> str:
    return hashlib.sha1("\n".join(parts).encode("utf-8")).hexdigest()


def _extract_json(text: str) -> dict:
    if not text:
        return {}
    text = text.strip()

    # fenced json
    if "```json" in text:
        try:
            inner = text.split("```json", 1)[1].split("```", 1)[0]
            return json.loads(inner)
        except Exception:
            pass

    # generic code fence
    if "```" in text:
        try:
            inner = text.split("```", 1)[1].split("```", 1)[0]
            return json.loads(inner)
        except Exception:
            pass

    # braces extraction
    lidx = text.find("{")
    ridx = text.rfind("}")
    if lidx != -1 and ridx != -1 and ridx > lidx:
        try:
            return json.loads(text[lidx : ridx + 1])
        except Exception:
            return {}
    return {}


def _llm_rerank_pages(
    question: str,
    page_summaries: dict[int, str],
    local_text_scores: dict[int, float],
    retrieval_client,
    retrieval_model: str,
    prompt_file: str,
    max_tokens: int,
    timeout: float,
    topn: int = 18,
) -> tuple[dict[int, float], str]:
    ranked = sorted(local_text_scores.items(), key=lambda x: x[1], reverse=True)[:topn]
    if not ranked:
        return local_text_scores, ""

    candidate_str_lines = []
    for p, s in ranked:
        summary = page_summaries.get(int(p), "")
        candidate_str_lines.append(
            f"Page {p} | local_score={s:.4f}\nSummary: {summary[:1800]}"
        )
    candidate_pages = "\n\n".join(candidate_str_lines)

    with open(prompt_file, "r", encoding="utf-8") as f:
        prompt = f.read()
    prompt = prompt.replace("{QUESTION}", question).replace(
        "{CANDIDATE_PAGES}", candidate_pages
    )

    try:
        response = retrieval_client.create(
            model=retrieval_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            top_p=0.95,
            max_tokens=max_tokens,
            timeout=timeout,
        )
        text = response.choices[0].message.content
    except Exception:
        return local_text_scores, ""

    parsed = _extract_json(text)
    rerank_scores = dict(local_text_scores)
    page_scores = parsed.get("page_scores", {}) if isinstance(parsed, dict) else {}
    for k, v in page_scores.items():
        try:
            p = int(k)
            rerank_scores[p] = float(v)
        except Exception:
            continue

    summary = parsed.get("document_summary", "") if isinstance(parsed, dict) else ""
    return rerank_scores, summary


def _qa_answer(
    sample: dict,
    relevant_pages: list[int],
    document_summary: str,
    qa_client,
    args,
) -> tuple[str, str, str]:
    doc_id = sample["doc_id"]
    question = sample["question"]
    pdf_path = os.path.join(args.documents_dir, doc_id)
    images, _ = convert_pdf_pages_to_base64_images(
        pdf_path,
        relevant_pages,
        args.image_dpi,
        extract_text=False,
    )

    page_texts = ["" for _ in relevant_pages]

    class _QaRuntimeArgs:
        def __getattr__(self, _name):
            return False

    qa_runtime_args = _QaRuntimeArgs()
    ori_response = query_llm_with_images(
        question=question,
        base64_images_list=images,
        model_name=args.qa_model,
        client=qa_client,
        max_tokens=args.qa_max_tokens,
        prompt_file=args.qa_prompt_file,
        original_page_numbers=relevant_pages,
        page_texts=page_texts,
        document_summary=document_summary,
        args=qa_runtime_args,
        client_img=qa_client,
        timeout=args.qa_timeout,
    )

    if not ori_response:
        return (
            "The document does not contain sufficient evidence to answer the question.",
            "no_response",
            "",
        )

    parsed, response_type = postprocess_answer(ori_response)
    if response_type == "query_update":
        if isinstance(parsed, tuple):
            parsed = parsed[0]
        answer = (
            "The document does not contain sufficient evidence to answer the question. "
            f"Potential follow-up query: {parsed}"
        )
    elif response_type == "not_answerable":
        answer = "The document does not contain sufficient evidence to answer the question."
    else:
        answer = str(parsed)

    return answer, response_type, ori_response


def _load_processed(output_file: str) -> tuple[list[dict], set[str]]:
    if not os.path.exists(output_file):
        return [], set()
    with open(output_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    done = set()
    for item in data:
        inp = item.get("input", {})
        key = _hash_key(inp.get("doc_id", ""), inp.get("question", ""), item.get("mode", ""))
        done.add(key)
    return data, done


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    os.makedirs(os.path.dirname(args.retrieval_cache_file), exist_ok=True)
    os.makedirs(os.path.dirname(args.qa_cache_file), exist_ok=True)

    with open(args.input_file, "r", encoding="utf-8") as f:
        samples = json.load(f)
    if args.subsample is not None:
        random.shuffle(samples)
        samples = samples[: args.subsample]

    retrieval_cache = load_json(args.retrieval_cache_file, default={}) or {}
    qa_cache = load_json(args.qa_cache_file, default={}) or {}

    output_rows, done_keys = _load_processed(args.output_file)

    # clients
    retrieval_client_args = SimpleNamespace(
        model=args.retrieval_model,
        api_key_file=args.retrieval_api_key_file,
        base_url=args.retrieval_base_url,
        cache_seed=args.cache_seed,
    )
    retrieval_client = initialize_client(
        retrieval_client_args,
        base_url=args.retrieval_base_url,
        model_name=args.retrieval_model,
        timeout=args.retrieval_timeout,
    )

    qa_client_args = SimpleNamespace(
        model=args.qa_model,
        api_key_file=args.qa_api_key_file,
        base_url=args.qa_base_url,
        cache_seed=args.cache_seed,
    )
    qa_client = initialize_client(
        qa_client_args,
        base_url=args.qa_base_url,
        model_name=args.qa_model,
        timeout=args.qa_timeout,
    )

    visual = VisualLateInteractionRetriever(
        page_index_file=args.page_index_file,
        device=args.device,
    )
    graph_retriever = GraphRetriever(args.block_index_file)

    verifier = None
    use_verifier = args.mode in {"aamr_with_verifier_no_calibration", "aamr_full"}
    if use_verifier:
        try:
            verifier = VerifierInferencer(
                args.verifier_dir,
                use_calibration=(args.mode == "aamr_full"),
            )
        except Exception as exc:
            print(f"[aamr] verifier load failed: {exc}; fallback to no verifier")
            verifier = None

    summary_cache = {}

    for sample in tqdm(samples, desc=f"Running {args.mode}"):
        doc_id = sample.get("doc_id")
        question = sample.get("question", "")
        if not doc_id or not question:
            continue

        run_key = _hash_key(doc_id, question, args.mode)
        if run_key in done_keys:
            continue

        retrieval_key = _hash_key(
            doc_id,
            question,
            f"alpha={args.alpha}",
            f"topk_pages={args.topk_pages}",
            f"topk_blocks={args.topk_blocks}",
        )

        if retrieval_key in retrieval_cache:
            retrieval = retrieval_cache[retrieval_key]
        else:
            if doc_id not in summary_cache:
                spath = _summary_path(args.summaries_dir, doc_id)
                sdata = load_json(spath, default={}) or {}
                summary_cache[doc_id] = {
                    int(k): str(v.get("summary", ""))
                    for k, v in (sdata.get("pages", {}) or {}).items()
                    if str(k).isdigit()
                }
            page_summaries = summary_cache.get(doc_id, {})

            visual_scores_list = visual.score_doc_pages(doc_id, question, topk_pages=max(30, args.topk_pages))
            vision_scores = {int(x.page_id): float(x.score) for x in visual_scores_list}

            local_text_scores = _local_text_page_scores(question, page_summaries)
            rerank_text_scores, doc_summary = _llm_rerank_pages(
                question=question,
                page_summaries=page_summaries,
                local_text_scores=local_text_scores,
                retrieval_client=retrieval_client,
                retrieval_model=args.retrieval_model,
                prompt_file=args.retrieval_prompt_file,
                max_tokens=args.max_tokens_retrieval,
                timeout=args.retrieval_timeout,
            )

            fused_scores = fuse_page_scores(vision_scores, rerank_text_scores, alpha=args.alpha)
            relevant_pages = [
                int(p)
                for p, _ in sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)[
                    : args.topk_pages
                ]
            ]

            route, block_candidates = graph_retriever.retrieve(
                doc_id=doc_id,
                question=question,
                topk_blocks=args.topk_blocks,
                preferred_pages=set(relevant_pages),
            )

            page_candidates = [
                {
                    "page_id": p,
                    "block_id": f"page_{p}",
                    "bbox": [0.0, 0.0, 1.0, 1.0],
                    "score": float(fused_scores.get(p, 0.0)),
                    "source_type": "page",
                    "block_type": "body",
                }
                for p in relevant_pages
            ]
            evidence_candidates = merge_candidate_scores(block_candidates + page_candidates, fused_scores)

            retrieval = {
                "doc_id": doc_id,
                "question": question,
                "vision_scores": vision_scores,
                "text_scores": rerank_text_scores,
                "fused_scores": fused_scores,
                "relevant_pages": relevant_pages,
                "route": route,
                "document_summary": doc_summary,
                "evidence_candidates": evidence_candidates,
            }
            retrieval_cache[retrieval_key] = retrieval

        relevant_pages = [int(p) for p in retrieval.get("relevant_pages", []) if int(p) > 0]
        document_summary = retrieval.get("document_summary", "")
        evidence_candidates = retrieval.get("evidence_candidates", [])
        route = retrieval.get("route", "default_page")

        # Keep a stable cache namespace for VL QA.
        qa_key = _hash_key(
            doc_id,
            question,
            json.dumps(relevant_pages, ensure_ascii=False),
            "qa_variant=vl",
            f"qa_model={args.qa_model}",
        )
        if qa_key in qa_cache:
            qa_data = qa_cache[qa_key]
            final_answer = qa_data.get("answer", "")
            qa_response_type = qa_data.get("response_type", "cached")
            qa_raw_response = qa_data.get("raw_response", "")
        else:
            final_answer, qa_response_type, qa_raw_response = _qa_answer(
                sample=sample,
                relevant_pages=relevant_pages,
                document_summary=document_summary,
                qa_client=qa_client,
                args=args,
            )
            qa_cache[qa_key] = {
                "answer": final_answer,
                "response_type": qa_response_type,
                "raw_response": qa_raw_response,
            }

        verifier_probs = {
            "sufficient": 0.0,
            "insufficient": 0.0,
            "contradictory": 0.0,
        }
        calibrated_score = 1.0
        abstain_decision = False
        abstain_reason = "no_verifier"

        if verifier is not None:
            features = build_feature_vector(
                question=question,
                route=route,
                fused_page_scores={int(k): float(v) for k, v in retrieval.get("fused_scores", {}).items()},
                evidence_candidates=evidence_candidates,
                relevant_pages=relevant_pages,
            )
            pred = verifier.infer(features)
            verifier_probs = pred["verifier_probs"]
            calibrated_score = float(pred["calibrated_score"])

            abstain_decision, abstain_reason = decide_abstain(
                verifier_probs=verifier_probs,
                calibrated_score=calibrated_score,
                margin=float(pred["margin"]),
                contradictory_threshold=args.contradictory_threshold,
                sufficient_threshold=args.sufficient_threshold,
                min_margin=args.min_margin,
            )

            if args.mode == "aamr_with_verifier_no_calibration":
                abstain_reason = f"no_calibration::{abstain_reason}"

        if args.mode == "baseline_aamr_no_verifier":
            abstain_decision = False
            abstain_reason = "baseline_no_verifier"
        elif args.mode == "aamr_with_verifier_no_calibration" and verifier is None:
            abstain_decision = False
            abstain_reason = "verifier_missing"
        elif args.mode == "aamr_full" and verifier is None:
            abstain_decision = False
            abstain_reason = "verifier_missing"

        if abstain_decision:
            final_answer = "The document does not contain sufficient evidence to answer the question."

        out = {
            "input": sample,
            "final_answer": final_answer,
            "relevant_pages": relevant_pages,
            "document_summary": document_summary,
            "evidence_candidates": evidence_candidates,
            "mode": args.mode,
            "qa_model": args.qa_model,
            "retrieval_route": route,
            "verifier_probs": verifier_probs,
            "calibrated_score": calibrated_score,
            "abstain_decision": bool(abstain_decision),
            "abstain_reason": abstain_reason,
            "qa_response_type": qa_response_type,
            "qa_raw_response": qa_raw_response,
        }

        output_rows.append(out)
        done_keys.add(run_key)

        save_json(args.output_file, output_rows)
        save_json(args.retrieval_cache_file, retrieval_cache)
        save_json(args.qa_cache_file, qa_cache)

    print(f"[aamr] done mode={args.mode} results={len(output_rows)} saved={args.output_file}")


if __name__ == "__main__":
    main()
