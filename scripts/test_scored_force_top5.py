"""
Test: MaxSim score injection + force-include top-5 MaxSim pages.

Compares three GT page selection rates on the 85 RETRIEVAL_FAILURE subset:
  1. Baseline (no scores) — from existing SimpleDoc+ results
  2. MaxSim injection (existing scored prompt)
  3. MaxSim injection + top-5 force inclusion (NEW)

Only runs the 85 RF cases where GT is already in top-30.
"""

import json
import os
import sys
import hashlib
import re
import torch
from collections import defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.openai_helper import initialize_client as _init_openai_client
from utils.remote_embedding_client import RemoteColQwenClient

EMBEDDINGS_DIR = "data/MMLongBench/embeddings"
SUMMARIES_DIR = "data/MMLongBench/summary/qwen25_32b/summaries"
SAMPLES_PATH = "data/MMLongBench/samples.json"
WRONG_CASES_PATH = "outputs/error_analysis/wrong_cases_simpledocplus.jsonl"
CACHE_PATH = "data/MMLongBench/query_top_pages/top_pages_k30_full.json"
RETRIEVAL_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
RETRIEVAL_BASE_URL = "http://192.168.180.190:8000/v1"
API_KEY_FILE = ".api_key"
MAX_TOKENS = 4096

PROMPT_SCORED = """You are a document understanding agent tasked with identifying the most promising page(s) for a given user query. You will be presented with summaries of each page in a document and a user query. Your task is to determine which page(s) should be examined in detail in a subsequent step.

Each page includes a relevance score [relevance: X.XX]. The relevance score indicates how semantically similar each page is to the query based on visual embeddings. Higher scores suggest stronger relevance even if the summary text does not explicitly match the query keywords.

First, review the summaries of each page in the document:

<page_summaries>
{PAGE_SUMMARIES}
</page_summaries>

Now, consider the following user query:

<user_query>
{USER_QUERY}
</user_query>

Important context about your task:
1. You are performing an initial screening of pages based on limited information (summaries only).
2. The pages you select will be analyzed in depth by another agent who will have access to the full page content.
3. These summaries are inherently incomplete and may miss details that could be relevant to the query.
4. It's better to include a potentially relevant page than to exclude it at this stage.

To determine which pages warrant closer examination:

1. Pay attention to the relevance scores — a high score means the page is visually/semantically similar to the query, even if the summary text seems unrelated. Prioritize high-scoring pages.
2. Identify keywords, topics, and themes in the query that might appear in the document.
3. Select any page(s) whose summaries suggest they might contain information related to the query.
4. Be inclusive rather than exclusive - if a page seems even somewhat related or contains terminology connected to the query, include it for further analysis.
5. Always select at least one page, even if the connection seems tenuous - the detailed examination will determine true relevance.
6. The page order should be from most relevant to less relevant in your answer.

Additionally, create a comprehensive document-level summary that addresses the user query based on your understanding of the entire document. This summary should:
1. Provide a high-level perspective on how the document relates to the query
2. Synthesize relevant information across multiple pages
3. Highlight key concepts, definitions, or facts from the document that pertain to the query
4. Outline a strategic approach to solving the query based on the document's content
5. Identify potential solution paths and the types of information that should be prioritized
6. Do not be too certain about the conclusions drawn from the summaries, as they may not capture all relevant details
7. Be concise but informative (5-8 sentences)

After your analysis, provide your final answer in the following format:

<document_summary>
[A comprehensive summary addressing how the document relates to the user query AND your strategic thoughts on how to solve the query based on the document's content and structure]
</document_summary>

<selected_pages>
[List the indices of selected pages, separated by commas if there are multiple]
</selected_pages>

Remember, your final output should consist of only the <document_summary> and <selected_pages> tags with their contents. Do not include the scratchpad or any other text in your final answer."""


def _parse_evidence_pages(raw):
    if isinstance(raw, list):
        return set(int(p) for p in raw)
    if isinstance(raw, str):
        try:
            return set(int(p) for p in json.loads(raw))
        except (json.JSONDecodeError, ValueError, TypeError):
            return set()
    return set()


def _read_api_key(filepath):
    if not os.path.exists(filepath):
        return ""
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read().strip()
    for line in content.splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" not in line:
            return line
    return ""


def _extract_pages(response):
    if not response:
        return []
    m = re.search(r"<selected_pages>(.*?)</selected_pages>", response, re.DOTALL)
    if not m:
        return []
    return [int(n) for n in re.findall(r"\d+", m.group(1))]


def get_scores(client, doc_id, query):
    pt_path = os.path.join(EMBEDDINGS_DIR, f"{doc_id}.pt")
    if not os.path.exists(pt_path):
        candidates = [
            f for f in os.listdir(EMBEDDINGS_DIR)
            if f.endswith(".pt") and doc_id.replace(".pdf", "") in f.replace(".pt", "")
        ]
        if candidates:
            pt_path = os.path.join(EMBEDDINGS_DIR, candidates[0])
        else:
            return {}

    emb = torch.load(pt_path, map_location="cpu")
    if emb.dtype == torch.bfloat16:
        emb = emb.float()

    total = emb.shape[0]
    try:
        ranked = client.score_pages(query, emb, max_pages=total)
        return {r["page"]: r["score"] for r in ranked}
    except Exception:
        return {}


def load_cases():
    with open(SAMPLES_PATH) as f:
        samples = json.load(f)
    gt_lookup = {(s["doc_id"], s["question"]): s for s in samples}

    with open(CACHE_PATH) as f:
        cache = json.load(f)
    entries = cache.get("entries", cache)

    with open(WRONG_CASES_PATH) as f:
        rf_cases = [
            json.loads(l) for l in f if l.strip()
            and json.loads(l).get("error_category") == "RETRIEVAL_FAILURE"
        ]

    valid = []
    for c in rf_cases:
        ck = hashlib.sha1(f"{c['doc_id']}\n{c['question']}".encode()).hexdigest()
        entry = entries.get(ck, {})
        cached = entry.get("top_pages", entry if isinstance(entry, list) else [])
        if isinstance(cached, dict):
            cached = cached.get("top_pages", [])
        cached = set(int(p) for p in cached[:30])

        gt = gt_lookup.get((c["doc_id"], c["question"]), {})
        gt_pages = _parse_evidence_pages(gt.get("evidence_pages", "[]"))

        if gt_pages & cached:
            valid.append({
                "doc_id": c["doc_id"],
                "question": c["question"],
                "gt_pages": gt_pages,
                "cached_top30": [int(p) for p in cached],
            })

    return valid


def format_summaries(page_summaries, scores=None, top30=None):
    if scores and top30:
        top_scores = [scores.get(p, 0) for p in top30]
        max_score = max(top_scores) if top_scores else 1.0
        min_score = min(top_scores) if top_scores else 0.0
        score_range = max_score - min_score if max_score > min_score else 1.0

    lines = []
    for page_num in top30 or sorted(page_summaries.keys(), key=lambda x: int(x)):
        pkey = str(page_num)
        val = page_summaries.get(pkey, page_summaries.get(str(int(page_num)), None))
        if val is None:
            continue
        summary = val.get("summary", str(val)) if isinstance(val, dict) else str(val)
        if not summary.strip():
            continue

        if scores and top30:
            raw = scores.get(page_num, 0)
            normalized = (raw - min_score) / score_range
            lines.append(f"Page {page_num} [relevance: {normalized:.3f}]: {summary}")
        else:
            lines.append(f"Page {page_num}: {summary}")

    return "\n\n".join(lines)


def call_llm(prompt_text, llm_client):
    try:
        resp = llm_client.create(
            model=RETRIEVAL_MODEL,
            messages=[{"role": "user", "content": prompt_text}],
            temperature=0.6,
            top_p=0.95,
            extra_body={"top_k": 20, "min_p": 0},
            max_tokens=MAX_TOKENS,
        )
        return resp.choices[0].message.content
    except Exception as exc:
        print(f"    LLM error: {exc}")
        return None


def get_top5_pages(scores, top30):
    """Return top-5 pages by MaxSim score within top-30."""
    sorted_pages = sorted(
        [(p, scores.get(p, 0)) for p in top30],
        key=lambda x: x[1],
        reverse=True,
    )
    return [p for p, _ in sorted_pages[:5]]


def main():
    cases = load_cases()
    print(f"Cases: {len(cases)}")

    colqwen = RemoteColQwenClient("http://192.168.180.190:8001", timeout=60)
    api_key = _read_api_key(API_KEY_FILE)
    from utils.openai_helper import _OpenAICompatWrapper
    llm_client = _OpenAICompatWrapper(config_list=[{
        "model": RETRIEVAL_MODEL,
        "base_url": RETRIEVAL_BASE_URL,
        "api_key": api_key,
        "api_type": "openai",
        "price": [0.08 / 1000, 0.24 / 1000],
    }])

    with open("outputs/simpledoc_chat/results.json") as f:
        sd_data = json.load(f)
    sd_lookup = {(r["input"]["doc_id"], r["input"]["question"]): r for r in sd_data}

    baseline_hits = 0
    scored_hits = 0
    force_hits = 0
    details = []

    for i, case in enumerate(cases):
        doc_id = case["doc_id"]
        question = case["question"]
        gt_pages = case["gt_pages"]
        top30 = case["cached_top30"]

        summary_path = os.path.join(SUMMARIES_DIR, f"{doc_id}.json")
        if not os.path.exists(summary_path):
            continue
        with open(summary_path) as f:
            page_summaries = json.load(f).get("pages", {})

        sd_r = sd_lookup.get((doc_id, question), {})
        baseline_pages = set(sd_r.get("relevant_pages", []))
        baseline_hit = bool(gt_pages & baseline_pages)

        scores = get_scores(colqwen, doc_id, question)
        if not scores:
            print(f"[{i+1}/{len(cases)}] {doc_id[:40]}... SKIP (no scores)")
            continue

        top5 = set(get_top5_pages(scores, top30))

        scored_summaries = format_summaries(page_summaries, scores, top30)
        scored_prompt = PROMPT_SCORED.format(
            PAGE_SUMMARIES=scored_summaries, USER_QUERY=question
        )

        print(f"[{i+1}/{len(cases)}] {doc_id[:50]}...")
        print(f"  GT: {sorted(gt_pages)}")

        response = call_llm(scored_prompt, llm_client)
        scored_pages = set(_extract_pages(response or ""))
        force_pages = scored_pages | top5

        scored_hit = bool(gt_pages & scored_pages)
        force_hit = bool(gt_pages & force_pages)

        print(f"  Baseline:  {sorted(baseline_pages)} (hit={baseline_hit})")
        print(f"  Scored:    {sorted(scored_pages)} (hit={scored_hit})")
        print(f"  Top-5:     {sorted(top5)}")
        print(f"  Force(union): {sorted(force_pages)} (hit={force_hit})")

        if baseline_hit:
            baseline_hits += 1
        if scored_hit:
            scored_hits += 1
        if force_hit:
            force_hits += 1

        details.append({
            "doc_id": doc_id,
            "question": question[:120],
            "gt_pages": sorted(gt_pages),
            "baseline_hit": baseline_hit,
            "scored_pages": sorted(scored_pages),
            "scored_hit": scored_hit,
            "top5_pages": sorted(top5),
            "force_pages": sorted(force_pages),
            "force_hit": force_hit,
        })

    actual = len(details)
    print("\n" + "=" * 70)
    print("GT PAGE SELECTION RATE (85 RETRIEVAL_FAILURE cases)")
    print("=" * 70)
    print(f"  Baseline (no scores):              {baseline_hits}/{actual} = {baseline_hits/actual*100:.1f}%")
    print(f"  MaxSim injection:                  {scored_hits}/{actual} = {scored_hits/actual*100:.1f}%")
    print(f"  MaxSim injection + top-5 force:    {force_hits}/{actual} = {force_hits/actual*100:.1f}%")
    print()

    # Breakdown
    scored_only_cases = [d for d in details if d["scored_hit"] and not d["baseline_hit"]]
    force_extra_cases = [d for d in details if d["force_hit"] and not d["scored_hit"]]
    still_miss = [d for d in details if not d["force_hit"]]
    scored_regress = [d for d in details if d["baseline_hit"] and not d["scored_hit"]]
    force_regress = [d for d in details if d["baseline_hit"] and not d["force_hit"]]

    print(f"  Scored-only gains:       {len(scored_only_cases)}")
    print(f"  Force-extra gains (over scored): {len(force_extra_cases)}")
    print(f"  Still miss after force:  {len(still_miss)}")
    print(f"  Scored regressions:      {len(scored_regress)}")
    print(f"  Force regressions:       {len(force_regress)}")
    print(f"  Net force vs scored:     {len(force_extra_cases):+d}")

    if force_extra_cases:
        print(f"\n  --- Cases where top-5 force fixed the MaxSim-injection miss ---")
        for d in force_extra_cases:
            print(f"  + {d['doc_id'][:50]}")
            print(f"    Q: {d['question'][:100]}")
            print(f"    GT: {d['gt_pages']}")
            print(f"    Scored selected: {d['scored_pages']}")
            print(f"    Top-5 forced:    {d['top5_pages']}")

    if still_miss:
        print(f"\n  --- Cases STILL missed with force ---")
        for d in still_miss:
            print(f"  ! {d['doc_id'][:50]}")
            print(f"    Q: {d['question'][:100]}")
            print(f"    GT: {d['gt_pages']}  Top-5: {d['top5_pages']}")

    # Save details
    out_path = "outputs/test_scored_force_top5.json"
    with open(out_path, "w") as f:
        json.dump(details, f, indent=2, ensure_ascii=False)
    print(f"\nDetails saved to {out_path}")


if __name__ == "__main__":
    main()
