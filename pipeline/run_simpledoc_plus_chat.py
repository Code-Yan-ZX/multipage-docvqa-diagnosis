import os
import json
import ast
import sys
import argparse
import signal
from tqdm import tqdm
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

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

from groupchat_plus_controller import create_groupchat
from modules.simpledoc_plus.verifier import PostHocVerifier


def parse_arguments():
    parser = argparse.ArgumentParser(description="Run SimpleDoc with AG² GroupChat")
    parser.add_argument("--experiment_id", type=str, default="simpledoc_chat")
    parser.add_argument("--input_file", type=str, default="data/MMLongBench/samples.json")
    parser.add_argument("--output_file", type=str, default="outputs/simpledoc_chat/results.json")
    parser.add_argument("--summaries_dir", type=str, default="outputs/qwen25_32b/summaries")
    parser.add_argument("--data_base_path", type=str, default="data/MMLongBench/documents")
    parser.add_argument("--retrieval_model", type=str, default="Qwen/Qwen3-30B-A3B")
    parser.add_argument("--qa_model", type=str, default="Qwen/Qwen2.5-VL-32B-Instruct")
    parser.add_argument("--api_key_file", type=str, default="./deepinfrakey")
    parser.add_argument("--base_url_retrieval", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--base_url_qa", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--retrieval_prompt_file", type=str, default="prompts/page_retrieval_prompt.txt")
    parser.add_argument("--qa_prompt_file", type=str, default="prompts/doc_qa_prompt.txt")
    parser.add_argument("--max_tokens_retrieval", type=int, default=32768)
    parser.add_argument("--max_tokens_qa", type=int, default=2048)
    parser.add_argument("--image_dpi", type=int, default=150)
    parser.add_argument("--extract_text", action="store_true", default=True)
    parser.add_argument(
        "--no_extract_text",
        dest="extract_text",
        action="store_false",
        help="Disable page raw text injection for QA prompt to reduce context size.",
    )
    parser.add_argument("--text_only", action="store_true", default=False)
    parser.add_argument("--max_iter", type=int, default=4)
    parser.add_argument("--max_pages", type=int, default=25)
    parser.add_argument("--max_page_retrieval", type=int, default=30)
    parser.add_argument(
        "--qa_page_budget",
        type=int,
        default=0,
        help=(
            "Hard cap on final QA input pages after rerank/local expansion. "
            "0 means no extra cap beyond max_pages."
        ),
    )
    parser.add_argument(
        "--qa_page_text_char_limit",
        type=int,
        default=1200,
        help="Max chars kept per page for PAGE_TEXT prompt field.",
    )
    parser.add_argument(
        "--qa_total_text_char_limit",
        type=int,
        default=12000,
        help="Max chars kept across all pages for PAGE_TEXT prompt field.",
    )
    parser.add_argument(
        "--sample_timeout_sec",
        type=int,
        default=0,
        help="Hard timeout per sample. 0 disables the outer timeout.",
    )
    parser.add_argument("--subsample", type=int, default=None)
    parser.add_argument("--cache_seed", type=int, default=123, help="Seed for OpenAI cache")
    parser.add_argument(
        "--query_top_pages_file",
        type=str,
        default="",
        help="Optional JSON cache produced by preprocess/generate_query_top_pages.py.",
    )
    parser.add_argument(
        "--disable_live_query_embedding",
        action="store_true",
        default=False,
        help="When set, do not run query embedding online; only use cached top pages if provided.",
    )
    parser.add_argument(
        "--use_cached_top_pages_only",
        action="store_true",
        default=False,
        help="Use cached top-pages directly as retrieval output (plus hooks), skipping retrieval LLM call.",
    )
    parser.add_argument(
        "--retrieval_timeout",
        type=float,
        default=120.0,
        help="Timeout in seconds for retrieval LLM requests.",
    )
    parser.add_argument(
        "--qa_timeout",
        type=float,
        default=240.0,
        help="Timeout in seconds for QA LLM requests.",
    )
    parser.add_argument(
        "--use_embedding_based_retrieval",
        dest="use_embedding_based_retrieval",
        action="store_true",
        help="Enable embedding-based page pre-filtering before retrieval LLM.",
    )
    parser.add_argument(
        "--no_embedding_based_retrieval",
        dest="use_embedding_based_retrieval",
        action="store_false",
        help="Disable embedding-based page pre-filtering.",
    )

    # SimpleDoc+ toggles: keep these as pure config passthrough.
    parser.add_argument("--enable_verifier", dest="enable_verifier", action="store_true")
    parser.add_argument("--disable_verifier", dest="enable_verifier", action="store_false")
    parser.add_argument(
        "--verifier_mode",
        type=str,
        default="none",
        choices=["none", "rule_based", "score_based"],
    )
    parser.add_argument("--verifier_answerable_threshold", type=float, default=0.45)
    parser.add_argument("--verifier_insufficient_threshold", type=float, default=0.80)
    parser.add_argument("--verifier_conflict_threshold", type=float, default=0.85)

    parser.add_argument("--enable_page_rerank", dest="enable_page_rerank", action="store_true")
    parser.add_argument("--disable_page_rerank", dest="enable_page_rerank", action="store_false")
    parser.add_argument("--rerank_topk", type=int, default=8)
    parser.add_argument(
        "--rerank_feature_weights",
        type=str,
        default="{}",
        help="JSON/py-dict string for rerank weights.",
    )

    parser.add_argument(
        "--enable_local_expansion",
        dest="enable_local_expansion",
        action="store_true",
    )
    parser.add_argument(
        "--disable_local_expansion",
        dest="enable_local_expansion",
        action="store_false",
    )
    parser.add_argument("--local_expansion_max_extra_pages", type=int, default=1)
    parser.add_argument(
        "--local_expansion_for_multihop_only",
        dest="local_expansion_for_multihop_only",
        action="store_true",
    )
    parser.add_argument(
        "--disable_local_expansion_for_multihop_only",
        dest="local_expansion_for_multihop_only",
        action="store_false",
    )
    parser.add_argument("--local_expansion_min_seed_confidence", type=float, default=0.65)

    parser.set_defaults(use_embedding_based_retrieval=True)
    parser.set_defaults(enable_verifier=False)
    parser.set_defaults(enable_page_rerank=False)
    parser.set_defaults(enable_local_expansion=False)
    parser.set_defaults(local_expansion_for_multihop_only=True)
    return parser.parse_args()


def _parse_feature_weights(raw: str) -> dict:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    return {}


def _normalize_pages(pages):
    out = []
    seen = set()
    for p in pages or []:
        try:
            page = int(p)
        except Exception:
            continue
        if page <= 0 or page in seen:
            continue
        seen.add(page)
        out.append(page)
    return out


def _load_results_file(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        content = f.read().strip()
    if not content:
        return []
    try:
        data = json.loads(content)
        if isinstance(data, list):
            return data
    except Exception:
        pass
    rows = []
    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


class SampleTimeoutError(TimeoutError):
    pass


def _raise_sample_timeout(signum, frame):
    raise SampleTimeoutError


def main():
    args = parse_arguments()
    args.rerank_feature_weights = _parse_feature_weights(args.rerank_feature_weights)
    args = SimpleNamespace(**vars(args))  # allows dot notation access

    # Load dataset
    with open(args.input_file, "r", encoding="utf-8") as f:
        samples = json.load(f)
    if args.subsample is not None:
        samples = samples[: int(args.subsample)]

    # Create output dir
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)

    if os.path.exists(args.output_file):
        all_results = _load_results_file(args.output_file)
        processed_inputs = set()
        for r in all_results:
            sample = r.get("input", {}) if isinstance(r, dict) else {}
            if isinstance(sample, dict):
                processed_inputs.add(json.dumps(sample, sort_keys=True))
        print(f"Loaded {len(all_results)} previously processed results.")
    else:
        all_results = []
        processed_inputs = set()

    verifier = PostHocVerifier(args)

    for sample in tqdm(samples, desc="Running SimpleDoc Chat"):
        sample_key = json.dumps(sample, sort_keys=True)
        if sample_key in processed_inputs:
            continue
        manager = create_groupchat(args)
        manager.reset()
        chat_result = None
        timed_out = False
        sample_timeout_sec = int(getattr(args, "sample_timeout_sec", 0) or 0)
        if sample_timeout_sec > 0:
            previous_handler = signal.getsignal(signal.SIGALRM)
            signal.signal(signal.SIGALRM, _raise_sample_timeout)
            signal.alarm(sample_timeout_sec)
        try:
            chat_result = manager.initiate_chat(
                message={"content": json.dumps(sample)},
                recipient=manager.groupchat.agents[0],
                silent=True,
            )
        except SampleTimeoutError:
            timed_out = True
            print(
                f"Sample timed out after {sample_timeout_sec}s: "
                f"{sample.get('doc_id', '')} | {sample.get('question', '')[:120]}"
            )
        finally:
            if sample_timeout_sec > 0:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, previous_handler)

        reasoning_reply = None
        retriever_output = None

        if chat_result is not None:
            for msg in reversed(chat_result.chat_history):
                if msg.get("name", "") == "ReasoningAgent" and reasoning_reply is None:
                    reasoning_reply = msg["content"]
                elif msg.get("name", "") == "RetrieverAgent" and retriever_output is None:
                    try:
                        retriever_output = json.loads(msg["content"])
                    except Exception:
                        retriever_output = {}

                if reasoning_reply and retriever_output:
                    break

        if retriever_output is None:
            retriever_output = {}

        parsed_reasoning = {}
        if timed_out:
            parsed_reasoning = {
                "final_answer": "",
                "response_type": "no_response",
                "qa_raw_response": "",
            }
        else:
            try:
                if reasoning_reply:
                    parsed_reasoning = json.loads(reasoning_reply)
            except Exception:
                parsed_reasoning = {
                    "final_answer": reasoning_reply or "",
                    "response_type": "original",
                }

        qa_candidate_answer = str(parsed_reasoning.get("final_answer", "") or "")
        qa_response_type = str(parsed_reasoning.get("response_type", "answer") or "answer")
        qa_raw_response = str(parsed_reasoning.get("qa_raw_response", "") or "")
        qa_input_pages_reasoning = parsed_reasoning.get("qa_input_pages", [])
        qa_input_pages_retriever = retriever_output.get(
            "qa_input_pages",
            retriever_output.get("relevant_pages", []),
        )
        qa_input_pages = _normalize_pages(
            qa_input_pages_reasoning if qa_input_pages_reasoning else qa_input_pages_retriever
        )

        decision = verifier.decide(
            question=sample.get("question", ""),
            qa_candidate_answer=qa_candidate_answer,
            qa_response_type=qa_response_type,
            qa_raw_response=qa_raw_response,
            qa_input_pages=qa_input_pages,
            page_scores=retriever_output.get("page_scores", {}),
            page_summaries=retriever_output.get("selected_page_summaries", {}),
            document_summary=retriever_output.get("document_summary", ""),
        )

        final_result = {
            "experiment_id": args.experiment_id,
            "input": sample,
            "qa_candidate_answer": qa_candidate_answer,
            "qa_response_type": qa_response_type,
            "qa_raw_response": qa_raw_response,
            "final_decision_label": decision.get("final_decision_label", "answerable"),
            "final_response_text": decision.get("final_response_text", qa_candidate_answer),
            # Keep compatibility with evaluation/evaluate_responses.py
            "final_answer": decision.get("final_response_text", qa_candidate_answer),
            "document_summary": retriever_output.get("document_summary", ""),
            "raw_topk_pages": retriever_output.get("raw_topk_pages", []),
            "reranked_topk_pages": retriever_output.get("reranked_topk_pages", []),
            "qa_input_pages": qa_input_pages,
            "relevant_pages": qa_input_pages,
            "page_scores": retriever_output.get("page_scores", {}),
            "rerank_debug": retriever_output.get("rerank_debug", {}),
            "local_expansion_trace": retriever_output.get("local_expansion_trace", {}),
            "qa_budget_trace": retriever_output.get("qa_budget_trace", {}),
            "selected_page_summaries": retriever_output.get("selected_page_summaries", {}),
            "verifier_signals": decision.get("verifier_signals", {}),
            "verifier_scores": decision.get("verifier_scores", {}),
        }
        if timed_out:
            final_result["runtime_error"] = f"sample_timeout_after_{sample_timeout_sec}s"

        all_results.append(final_result)
        processed_inputs.add(sample_key)

        # Save after each sample
        with open(args.output_file, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"All results saved to {args.output_file}")

if __name__ == "__main__":
    main()
