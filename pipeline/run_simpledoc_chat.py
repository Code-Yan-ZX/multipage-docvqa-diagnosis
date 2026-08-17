import os
import json
import gc
import argparse
from tqdm import tqdm
from types import SimpleNamespace

from autogen import GroupChat, GroupChatManager
from agent.retriever_agent import RetrieverAgent
from agent.reasoning_agent import ReasoningAgent


def parse_arguments():
    parser = argparse.ArgumentParser(description="Run SimpleDoc with AG² GroupChat")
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
    parser.add_argument("--qa_prompt_file", type=str, default="prompts/doc_qa_prompt_v3.5.txt")
    parser.add_argument("--max_tokens_retrieval", type=int, default=32768)
    parser.add_argument("--max_tokens_qa", type=int, default=2048)
    parser.add_argument("--image_dpi", type=int, default=150)
    parser.add_argument("--extract_text", action="store_true", default=True)
    parser.add_argument("--text_only", action="store_true", default=False)
    parser.add_argument("--max_iter", type=int, default=3)
    parser.add_argument("--max_pages", type=int, default=10)
    parser.add_argument("--max_page_retrieval", type=int, default=30)
    parser.add_argument("--cache_seed", type=int, default=123, help="Seed for OpenAI cache")
    parser.add_argument("--use_embedding_based_retrieval", action="store_true", default=True)
    parser.add_argument("--query_top_pages_file", type=str, default="",
                        help="Path to pre-computed query->top_pages cache JSON (bypasses live ColQwen)")
    parser.add_argument("--use_maxsim_scores", action="store_true", default=False,
                        help="Inject ColQwen MaxSim relevance scores into page selection prompt")
    parser.add_argument("--force_top5_maxsim", action="store_true", default=False,
                        help="Force-include top-5 MaxSim pages into selected pages (requires --use_maxsim_scores)")
    parser.add_argument("--maxsim_budget_replace", action="store_true", default=False,
                        help="Fixed-budget VGDA control: keep the page count equal to the LLM selection "
                             "size, but replace the lowest-MaxSim selected pages with the highest-MaxSim "
                             "candidate pages (requires --use_maxsim_scores). Reviewer 2, major point 3.")
    parser.add_argument("--colqwen_url", type=str, default="http://127.0.0.1:8001",
                        help="Base URL of the ColQwen embedding server (used with --use_maxsim_scores)")
    parser.add_argument("--retrieval_temperature", type=float, default=0.6,
                        help="Temperature for retrieval LLM (default 0.6, set 0 for deterministic)")
    parser.add_argument("--embeddings_dir", type=str, default="data/MMLongBench/embeddings",
                        help="Directory containing pre-computed ColQwen page embeddings")
    return parser.parse_args()


def main():
    args = parse_arguments()
    args = SimpleNamespace(**vars(args))  # allows dot notation access

    # Load dataset
    with open(args.input_file, "r", encoding="utf-8") as f:
        samples = json.load(f)

    # Create output dir
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)


    if os.path.exists(args.output_file):
        with open(args.output_file, "r", encoding="utf-8") as f:
            all_results = json.load(f)
        processed_inputs = {json.dumps(r["input"], sort_keys=True) for r in all_results}
        print(f"Loaded {len(all_results)} previously processed results.")
    else:
        all_results = []
        processed_inputs = set()

    # Create agents once to avoid memory leak from repeated agent creation
    retriever = RetrieverAgent(args)
    reasoner = ReasoningAgent(args)

    def _custom_selector(last, groupchat):
        if last is None:
            return retriever
        return reasoner if last == retriever else retriever

    for sample in tqdm(samples, desc="Running SimpleDoc Chat"):
        sample_key = json.dumps(sample, sort_keys=True)
        if sample_key in processed_inputs:
            continue
        groupchat = GroupChat(
            agents=[retriever, reasoner],
            messages=[],
            max_round=args.max_iter
        )
        groupchat.select_speaker = _custom_selector

        manager = GroupChatManager(groupchat=groupchat, llm_config=False)
        chat_result = manager.initiate_chat(message={"content": json.dumps(sample)}, recipient=retriever)

        reasoning_reply = None
        retriever_output = None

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

        try:
            parsed_reasoning = json.loads(reasoning_reply)
            final_answer_clean = parsed_reasoning.get("final_answer", reasoning_reply)
        except Exception:
            final_answer_clean = reasoning_reply

        final_result = {
            "input": sample,
            "final_answer": final_answer_clean,
            "relevant_pages": retriever_output.get("relevant_pages", []),
            "document_summary": retriever_output.get("document_summary", "")
        }

        all_results.append(final_result)

        # Save after each sample
        with open(args.output_file, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)

        # Release per-iteration objects
        del manager, groupchat, chat_result
        gc.collect()

    print(f"All results saved to {args.output_file}")

if __name__ == "__main__":
    main()
