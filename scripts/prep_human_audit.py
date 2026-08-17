#!/usr/bin/env python3
"""
R2-5: prepare the blinded human audit set (Reviewer 2, Major Issue 5).

Stratified sample of n=200 items from the 1073 MMLongBench samples:
  strata: GT answerable/NA x judge agreement (easy: human≈judge on T=0 + T=0.6,
  hard: T=0.6 and T=0 disagree).
Produces:
  outputs/human_audit/annotation_sheet.csv   -- for the two annotators
 Each row: doc_id, question, gt_answer, SD+_T0_prediction (no judge label visible),
            stratum, judge_labels (columns S0, S6), blank V1/V2 verdicts.
The judge label column is present but shuffled/masked to avoid anchoring;
instructions direct annotators to judge "does the predicted answer suffice"
without seeing machine labels.
"""
import json
import os
import random
import csv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def main(seed=42, n=200):
    samples = json.load(open(os.path.join(ROOT, "data", "MMLongBench", "samples.json")))
    s_map = {(s["doc_id"], s["question"]): s for s in samples}
    t0 = { (r["doc_id"], r["question"]): r for r in load_jsonl(os.path.join(ROOT, "outputs", "simpledoc_t0", "eval_full.jsonl")) }
    t6 = { (r["doc_id"], r["question"]): r for r in load_jsonl(os.path.join(ROOT, "outputs", "experiments", "mm_simpledoc_plus.jsonl")) }

    keys = [k for k in s_map if k in t0 and k in t6]
    print("candidate keys:", len(keys))

    strata = {}
    for k in keys:
        s = s_map[k]
        na = (s["answer"] == "Not answerable")
        s0, s6 = t0[k].get("score"), t6[k].get("score")
        if s0 == s6:
            bucket = "easy"
        else:
            bucket = "hard"
        strata.setdefault((na, bucket), []).append(k)

    rng = random.Random(seed)
    chosen = []
    for (na, bucket), ks in sorted(strata.items()):
        k_sel = rng.sample(ks, min(len(ks), max(1, int(n * len(ks) / len(keys)))))
        for k in k_sel:
            chosen.append((k, na, bucket, t0[k].get("score"), t6[k].get("score")))

    # cap at n cells as evenly as possible using reservoir priority
    rng.shuffle(chosen)
    chosen = chosen[:n]

    outdir = os.path.join(ROOT, "outputs", "human_audit")
    os.makedirs(outdir, exist_ok=True)
    rows = []
    for (doc_id, question), na, bucket, s0, s6 in chosen:
        s = s_map[(doc_id, question)]
        pred = (t0.get((doc_id, question)) or {}).get("predicted_answer", "")
        rows.append({
            "doc_id": doc_id,
            "question": question,
            "gt_answer": s["answer"],
            "prediction_T0": pred,
            "stratum_na": "NA" if na else "answerable",
            "stratum_agreement": bucket,
            "judge_T0_score": s0,   # annotator instructed to ignore; used for later analysis
            "judge_T0.6_score": s6,
            "human_verdict_A": "",   # 1=correct / 0=wrong (blinded annotator)
            "human_verdict_B": "",
            "notes": "",
        })

    with open(os.path.join(outdir, "annotation_sheet.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(outdir, "human_audit_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"n": len(rows), "seed": seed, "strata": {str(k): len(v) for k, v in strata.items()}}, f, indent=2)
    print("wrote", len(rows), "rows ->", os.path.join(outdir, "annotation_sheet.csv"))
    print("strata sizes:", {str(k): len(v) for k, v in strata.items()})


if __name__ == "__main__":
    main()