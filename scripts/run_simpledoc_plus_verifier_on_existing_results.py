#!/usr/bin/env python3
import argparse
import ast
import json
import os
import sys
from types import SimpleNamespace

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.simpledoc_plus.verifier import PostHocVerifier


def parse_args():
    parser = argparse.ArgumentParser(
        description="Apply SimpleDoc+ post-hoc verifier on existing SimpleDoc results."
    )
    parser.add_argument(
        "--input_file",
        type=str,
        default="outputs/simpledoc_chat/results.json",
        help="Existing results file (.json list or .jsonl).",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="outputs/simpledoc_plus/simpledoc_plus_verifier_on_existing_results/results.json",
    )
    parser.add_argument(
        "--summaries_dir",
        type=str,
        default="data/MMLongBench/summary/qwen25_32b/summaries",
    )
    parser.add_argument(
        "--experiment_id",
        type=str,
        default="simpledoc_plus_verifier_on_existing_results",
    )

    parser.add_argument("--enable_verifier", action="store_true", default=False)
    parser.add_argument(
        "--verifier_mode",
        type=str,
        default="score_based",
        choices=["none", "rule_based", "score_based"],
    )
    parser.add_argument("--verifier_answerable_threshold", type=float, default=0.45)
    parser.add_argument("--verifier_insufficient_threshold", type=float, default=0.80)
    parser.add_argument("--verifier_conflict_threshold", type=float, default=0.85)
    return parser.parse_args()


def _load_results(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        content = f.read().strip()
    if not content:
        return []
    try:
        parsed = json.loads(content)
        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass
    rows = []
    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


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


def _load_doc_summaries(summaries_dir: str, doc_id: str) -> dict[int, str]:
    candidates = [
        os.path.join(summaries_dir, f"{doc_id}.json"),
        os.path.join(summaries_dir, doc_id),
    ]
    path = None
    for p in candidates:
        if os.path.exists(p):
            path = p
            break
    if path is None:
        return {}

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out = {}
    for k, v in (data.get("pages", {}) or {}).items():
        try:
            page = int(k)
        except Exception:
            continue
        if isinstance(v, dict):
            out[page] = str(v.get("summary", ""))
        else:
            out[page] = str(v or "")
    return out


def _safe_eval_dict(value):
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return {}


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    rows = _load_results(args.input_file)
    verifier = PostHocVerifier(SimpleNamespace(**vars(args)))

    doc_summary_cache = {}
    out_rows = []

    for item in rows:
        sample = item.get("input", {}) if isinstance(item, dict) else {}
        question = item.get("question") or sample.get("question", "")
        doc_id = item.get("doc_id") or sample.get("doc_id", "")

        qa_candidate_answer = (
            item.get("qa_candidate_answer")
            or item.get("final_answer")
            or item.get("processed_response")
            or ""
        )
        qa_response_type = item.get("qa_response_type", item.get("response_type", "answer"))
        qa_raw_response = item.get("qa_raw_response", item.get("ori_response", ""))

        qa_input_pages = _normalize_pages(
            item.get("qa_input_pages", item.get("relevant_pages", []))
        )
        page_scores = _safe_eval_dict(item.get("page_scores", {}))

        selected_page_summaries = item.get("selected_page_summaries", {})
        if not isinstance(selected_page_summaries, dict):
            selected_page_summaries = {}

        if not selected_page_summaries and doc_id:
            if doc_id not in doc_summary_cache:
                doc_summary_cache[doc_id] = _load_doc_summaries(args.summaries_dir, doc_id)
            full_map = doc_summary_cache.get(doc_id, {})
            selected_page_summaries = {
                str(p): full_map.get(p, "") for p in qa_input_pages if p in full_map
            }

        decision = verifier.decide(
            question=question,
            qa_candidate_answer=str(qa_candidate_answer or ""),
            qa_response_type=str(qa_response_type or "answer"),
            qa_raw_response=str(qa_raw_response or ""),
            qa_input_pages=qa_input_pages,
            page_scores=page_scores,
            page_summaries=selected_page_summaries,
            document_summary=item.get("document_summary", ""),
        )

        out = dict(item)
        out["experiment_id"] = args.experiment_id
        out["qa_candidate_answer"] = str(qa_candidate_answer or "")
        out["final_decision_label"] = decision["final_decision_label"]
        out["final_response_text"] = decision["final_response_text"]
        out["final_answer"] = decision["final_response_text"]
        out["qa_input_pages"] = qa_input_pages
        out["relevant_pages"] = qa_input_pages
        out["verifier_signals"] = decision["verifier_signals"]
        out["verifier_scores"] = decision["verifier_scores"]
        if "selected_page_summaries" not in out:
            out["selected_page_summaries"] = selected_page_summaries

        out_rows.append(out)

    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(out_rows, f, indent=2, ensure_ascii=False)
    print(f"[simpledoc_plus] saved {len(out_rows)} rows to {args.output_file}")


if __name__ == "__main__":
    main()
