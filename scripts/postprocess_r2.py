#!/usr/bin/env python3
"""
R2 post-processing:
1) NA budget: join evidence_pages, DeepSeek-evaluate each budget file,
   print NA accuracy + over-answering rate per budget (R2-4).
2) Seeds: DeepSeek-evaluate each seed results.json, then compute cross-run
   page-set Jaccard / answer agreement / correctness flip matrix (R2-1).
Call after the background runs finish:
  bash scripts/postprocess_r2.sh eval_all
"""
import json
import os
import sys
import subprocess
import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def load_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def run_eval(results_file, out_file, extra_gray=None):
    cmd = [
        sys.executable, os.path.join(ROOT, "evaluation", "evaluate_responses.py"),
        "--results_file", results_file,
        "--ground_truth_file", os.path.join(ROOT, "data", "MMLongBench", "samples.json"),
        "--output_file", out_file,
        "--model", "deepseek-chat",
        "--base_url", "https://api.deepseek.com",
        "--api_key_file", os.path.join(ROOT, ".deepseek_api_key"),
        "--max_tokens", "512",
        "--n_jobs", "8",
        "--add_notanswerable",
    ]
    print("[eval]", os.path.basename(results_file), "->", os.path.basename(out_file))
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        print("   !! eval failed", r.returncode)


def prepare_na_budget_inputs():
    """NA budget records carry no evidence_pages; join from samples.json."""
    samples = load_json(os.path.join(ROOT, "data", "MMLongBench", "samples.json"))
    gt = {(s["doc_id"], s["question"]): s for s in samples}
    src_dir = os.path.join(ROOT, "outputs", "na_budget")
    out_dir = os.path.join(ROOT, "outputs", "na_budget", "eval_in")
    os.makedirs(out_dir, exist_ok=True)
    for k in (0, 2, 4, 6, 8, 10):
        src = os.path.join(src_dir, f"na_budget_{k}.jsonl")
        if not os.path.exists(src):
            continue
        dst = os.path.join(out_dir, f"na_budget_{k}.jsonl")
        with open(dst, "w", encoding="utf-8") as fw:
            for line in open(src, encoding="utf-8"):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                g = gt.get((rec["doc_id"], rec["question"])) or {}
                rec["evidence_pages"] = g.get("evidence_pages", [])
                fw.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out_dir


def eval_na_budget():
    out_dir = prepare_na_budget_inputs()
    for k in (0, 2, 4, 6, 8, 10):
        src = os.path.join(out_dir, f"na_budget_{k}.jsonl")
        if not os.path.exists(src):
            continue
        n = sum(1 for _ in open(src))
        if n == 0:
            continue
        run_eval(src, os.path.join(out_dir, f"eval_{k}.jsonl"))


def eval_seeds():
    for i in (1, 2, 3):
        results = os.path.join(ROOT, "outputs", "r2_seeds", f"seed{i}", "results.json")
        if not os.path.exists(results):
            continue
        out = os.path.join(ROOT, "outputs", "r2_seeds", f"seed{i}", "eval.jsonl")
        run_eval(results, out)


def print_na_budget_summary():
    gt = set()
    for rec in json.load(open(os.path.join(ROOT, "data", "MMLongBench", "samples.json"))):
        if rec["answer"] == "Not answerable":
            gt.add((rec["doc_id"], rec["question"]))
    print("\n===== NA BUDGET CURVE (R2-4) =====")
    for k in (0, 2, 4, 6, 8, 10):
        p = os.path.join(ROOT, "outputs", "na_budget", "eval_in", f"eval_{k}.jsonl")
        if not os.path.exists(p):
            print(f"budget {k}: (no eval)")
            continue
        rows = [json.loads(l) for l in open(p) if l.strip()]
        n = len(rows)
        # NA accuracy = fraction of NA samples where model abstains (i.e., judge says correct?)
        # over-answering = model gave concrete answer on NA sample
        score1 = sum(1 for r in rows if r.get("score") == 1)
        abst = 0
        na_abst_phrases = ("not contain", "not answerable", "unable", "cannot answer")
        for r in rows:
            a = (r.get("predicted_answer") or "").lower()
            if any(ph in a for ph in na_abst_phrases):
                abst += 1
        print(f"budget {k}: N={n} NA_acc={score1}/{n}={score1/n*100:.1f}%  abstain={abst} ({abst/n*100:.1f}%)")


def seed_stats():
    print("\n===== RELIABILITY (R2-1) =====")
    evals = {}
    for i in (1, 2, 3):
        p = os.path.join(ROOT, "outputs", "r2_seeds", f"seed{i}", "eval.jsonl")
        if not os.path.exists(p):
            print(f"seed{i}: missing eval")
            continue
        rows = [json.loads(l) for l in open(p) if l.strip()]
        evals[i] = {(r["doc_id"], r["question"]): r for r in rows}
    res = {}
    for i in (1, 2, 3):
        p = os.path.join(ROOT, "outputs", "r2_seeds", f"seed{i}", "results.json")
        if os.path.exists(p):
            res[i] = {(r["input"].get("doc_id"), r["input"].get("question")): r.get("relevant_pages") or []
                      for r in json.load(open(p))}
    if len(evals) < 3 or len(res) < 3:
        print("not all evals done yet")
        return
    keys = sorted(set(evals[1]) & set(evals[2]) & set(evals[3]))
    print(f"shared samples: {len(keys)}")
    # Jaccard between seeds
    import math
    for a, b in [(1, 2), (1, 3), (2, 3)]:
        js = []
        for k in keys:
            sa, sb = set(res[a][k]), set(res[b][k])
            if not sa and not sb:
                j = 1.0
            elif not sa or not sb:
                j = 0.0
            else:
                j = len(sa & sb) / len(sa | sb)
            js.append(j)
        js.sort()
        mean = sum(js) / len(js)
        med = js[len(js) // 2]
        print(f"seed{a}-seed{b}: Jaccard mean={mean:.3f} median={med:.3f} identical_sets={sum(1 for j in js if j>=0.9999)}/{len(js)}")
    # score agreement / flips
    for a, b in [(1, 2), (1, 3), (2, 3)]:
        agree = sum(1 for k in keys if evals[a][k].get("score") == evals[b][k].get("score"))
        flip = len(keys) - agree
        print(f"seed{a}-seed{b}: score agreement={agree}/{len(keys)} ({agree/len(keys)*100:.1f}%)  flips={flip} ({flip/len(keys)*100:.1f}%)")
    # per-seed accuracy
    for i in (1, 2, 3):
        s = sum(1 for r in evals[i].values() if r.get("score") == 1)
        print(f"seed{i}: acc={s}/{len(evals[i])} = {s/len(evals[i])*100:.2f}%")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("na", "all"):
        eval_na_budget()
        print_na_budget_summary()
    if which in ("seeds", "all"):
        eval_seeds()
        seed_stats()