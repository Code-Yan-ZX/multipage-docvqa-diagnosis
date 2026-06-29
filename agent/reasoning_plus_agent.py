from autogen import Agent, ConversableAgent
import os
import json
from modules.step03_target_page_qa_plus import (
    convert_pdf_pages_to_base64_images,
    query_llm_with_images,
    postprocess_answer
)
from utils.openai_helper import initialize_client


class ReasoningPlusAgent(ConversableAgent):
    def __init__(self, args, **kwargs):
        super().__init__(name="ReasoningAgent", **kwargs)
        self.args = args
        # print(f"[ReasoningAgent] Using QA model: {args.qa_model}")
        self.client = initialize_client(
            args,
            base_url=args.base_url_qa,
            model_name=args.qa_model,
            timeout=getattr(args, "qa_timeout", None),
        )
        self.client_img = self.client  # fallback if needed
        self.register_reply(trigger=[Agent, None], reply_func=custom_generate_reply, position=0)


def _fallback_page_sets(retrieved_pages: list[int]) -> list[list[int]]:
    candidates = []
    for budget in (len(retrieved_pages), 8, 6, 4):
        if budget <= 0:
            continue
        pages = retrieved_pages[: min(len(retrieved_pages), int(budget))]
        if pages and pages not in candidates:
            candidates.append(pages)
    return candidates

def custom_generate_reply(agent, messages, sender, config):
    msg = json.loads(messages[-1]["content"])
    question = msg["question"]
    doc_id = msg["doc_id"]
    raw_pages = msg.get("relevant_pages", [])
    document_summary = msg.get("document_summary", "")

    # Normalize and de-duplicate retrieved page ids.
    normalized_pages = []
    for p in raw_pages:
        try:
            page_id = int(p)
        except Exception:
            continue
        if page_id > 0 and page_id not in normalized_pages:
            normalized_pages.append(page_id)

    over_page_budget = False
    retrieved_pages = normalized_pages
    max_pages = getattr(agent.args, "max_pages", -1)

    # Respect max_pages in pipeline args to avoid overlong multimodal prompts.
    if max_pages > 0 and len(retrieved_pages) > max_pages:
        over_page_budget = True
        retrieved_pages = retrieved_pages[:max_pages]

    pdf_path = os.path.join(agent.args.data_base_path, doc_id)

    if not retrieved_pages:
        result = {
            "doc_id": doc_id,
            "question": question,
            "final_answer": "",
            "response_type": "no_pages",
            "qa_input_pages": [],
            "qa_raw_response": "",
        }
        return True, json.dumps(result)

    if agent.args.extract_text:
        try:
            with open(pdf_path.replace('.pdf', '.txt').replace('/documents/', '/text_doc/'), 'rb') as f:
                pdf_data = json.load(f)
            page_texts = [str(pdf_data[int(i) - 1]) for i in retrieved_pages if int(i) - 1 < len(pdf_data)]
            if len(page_texts) < len(retrieved_pages):
                page_texts.extend([""] * (len(retrieved_pages) - len(page_texts)))
        except:
            page_texts = ["" for _ in retrieved_pages]
    else:
        page_texts = ["" for _ in retrieved_pages]

    llm_response = None
    effective_pages = retrieved_pages
    for candidate_pages in _fallback_page_sets(retrieved_pages):
        candidate_texts = page_texts[: len(candidate_pages)]
        images, _ = convert_pdf_pages_to_base64_images(
            pdf_path, candidate_pages, agent.args.image_dpi, extract_text=False
        )
        llm_response = query_llm_with_images(
            question,
            images,
            agent.args.qa_model,
            agent.client,
            agent.args.max_tokens_qa,
            agent.args.qa_prompt_file,
            candidate_pages,
            candidate_texts,
            document_summary,
            args=agent.args,
            client_img=agent.client_img,
            timeout=getattr(agent.args, "qa_timeout", None),
        )
        effective_pages = candidate_pages
        if llm_response:
            break

    if llm_response:
        parsed_answer, response_type = postprocess_answer(llm_response)
    else:
        parsed_answer, response_type = None, "no_response"

    if response_type == "query_update":
        if isinstance(parsed_answer, tuple):
            updated_query, notes = parsed_answer
        else:
            updated_query, notes = str(parsed_answer or ""), ""

        # Stop iterative retrieval when page budget is exceeded.
        if over_page_budget:
            final_answer = (
                f"Stopped iterative retrieval because retrieved pages exceeded the page budget "
                f"({max_pages}). Please answer using the current pages only."
            )
            result = {
                "doc_id": doc_id,
                "question": question,
                "updated_question": "",
                "notes": notes,
                "final_answer": final_answer,
                "response_type": "not_answerable",
                "stop_reason": "page_budget_reached",
                "qa_input_pages": effective_pages,
                "qa_raw_response": llm_response or "",
            }
            return True, json.dumps(result)

        result = {
            "doc_id": doc_id,
            "question": question,
            "updated_question": updated_query,
            "notes": notes,
            "final_answer": updated_query,
            "response_type": "query_update",
            "qa_input_pages": effective_pages,
            "qa_raw_response": llm_response or "",
        }
        return True, json.dumps(result)

    result = {
        "doc_id": doc_id,
        "question": question,
        "final_answer": parsed_answer,
        "response_type": response_type,
        "qa_input_pages": effective_pages,
        "qa_raw_response": llm_response or "",
    }

    return True, json.dumps(result)
