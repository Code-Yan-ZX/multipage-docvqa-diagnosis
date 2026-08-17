#!/usr/bin/env python3
"""
Post-eval analysis for:
- R2-1: 3-seed same-config reliability (page-set Jaccard, answer agreement, flips).
- R2-3: fixed-budget VGDA vs baseline (T=0) and VGDA-force.
Run after the DeepSeek evals finish:
  python scripts/analyze_r2_1_3.py
"""
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_json(p):
    return json.load(open(p))


def load_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def key(r):
    return (r["doc_id"], r["question"])


def pages_of(results, i):
    """(doc_id,question) -> set of relevant_pages for a results.json list."""
    out = {}
    for r in results:
        if "doc_id" in r:
            k = (r["doc_id"], r["question"])
        else:
            k = (r["input"]["doc_id"], r["input"]["question"])
        out[k] = set(r.get("relevant_pages") or [])
    return out


def summarize(eval_rows, label):
    n = len(eval_rows)
    na = sum(1 for r in eval_rows if r.get("is_notanswerable_gt"))
    ans = n - na
    c = sum(1 for r in eval_rows if r.get("score") == 1)
    c_ans = sum(1 for r in eval_rows if (not r.get("is_notanswerable_gt")) and r.get("score") == 1)
    c_na = sum(1 for r in eval_rows if r.get("is_notanswerable_gt") and r.get("score") == 1)
    print(f"{label}: N={n} overall={c/n*100:.2f}% ({c}) | ans={c_ans}/{ans}={c_ans/ans*100:.2f}% | na={c_na}/{na}={c_na/na*100:.2f}%")
    return n, c, c_ans, c_na


def main():
    print("=" * 70)
    print("R2-1 RELIABILITY (3 same-config seeds, T=0.6, max_iter=4)")
    print("=" * 70)
    evals, res = {}, {}
    for i in (1, 2, 3):
        p = os.path.join(ROOT, "outputs", "r2_seeds", f"seed{i}")
        if not (os.path.exists(os.path.join(p, "eval.jsonl")) and os.path.exists(os.path.join(p, "results.json"))):
            print(f"seed{i}: missing eval/results — run evals first")
            return
        evals[i] = {key(r): r for r in load_jsonl(os.path.join(p, "eval.jsonl"))}
        res[i] = pages_of(load_json(os.path.join(p, "results.json")), i)

    common = sorted(set(evals[1]) & set(evals[2]) & set(evals[3]))
    print(f"shared samples: {len(common)}")

    for i in (1, 2, 3):
        s = sum(1 for k in common if evals[i][k].get("score") == 1)
        print(f"seed{i}: acc={s}/{len(common)} = {s/len(common)*100:.2f}%")

    # per-seed answer agreement / flips
    print("\nCross-seed pair consistency:")
    for a, b in ((1, 2), (1, 3), (2, 3)):
        agree = sum(1 for k in common if evals[a][k].get("score") == evals[b][k].get("score"))
        flip = len(common) - agree
        print(f"  seed{a}-seed{b}: score agree={agree}/{len(common)} ({agree/len(common)*100:.1f}%)  flips={flip} ({flip/len(common)*100:.1f}%)")

    # Jaccard
    print("\nSelected-page SET statistics (all 3 seeds):")
    js = []
    for k in common:
        sets = [res[i][k] for i in (1, 2, 3)]
        nz = [s for s in sets if s]
        if not nz:
            j = 1.0
        else:
            inter = set.intersection(*[set(s) for s in sets]) if all(sets) else set()
            union = set.union(*[set(s) for s in sets])
            j = len(inter) / len(union) if union else 1.0
        js.append(j)
    js_sorted = sorted(js)
    mean = sum(js) / len(js)
    import statistics
    print(f"  three-way Jaccard: mean={mean:.3f} median={statistics.median(js):.3f}")
    print(f"  all-three identical sets: {sum(1 for j in js if j >= 0.9999)}/{len(js)} ({sum(1 for j in js if j >= 0.9999)/len(js)*100:.1f}%)")
    print(f"  fully disjoint across 3: {sum(1 for j in js if j <= 1e-9)}/{len(js)}")
    # pair Jaccard
    for a, b in ((1, 2), (1, 3), (2, 3)):
        jp = []
        for k in common:
            sa, sb = res[a][k], res[b][k]
            if not sa and not sb:
                jp.append(1.0)
            elif not sa or not sb:
                jp.append(0.0)
            else:
                jp.append(len(sa & sb) / len(sa | sb))
        print(f"  seed{a}-seed{b}: Jaccard mean={sum(jp)/len(jp):.3f} median={statistics.median(sorted(jp)):.3f} identical={sum(1 for j in jp if j>=0.9999)}/{len(jp)}")

    # final-answer (text) agreement between seeds
    ans_txt = {}
    for i in (1, 2, 3):
        tmp = {}
        for r in load_json(os.path.join(ROOT, "outputs", "r2_seeds", f"seed{i}", "results.json")):
            k = (r["doc_id"], r["question"]) if "doc_id" in r else (r["input"]["doc_id"], r["input"]["question"])
            tmp[k] = r.get("final_answer")
        ans_txt[i] = tmp
    for a, b in ((1, 2), (1, 3), (2, 3)):
        same = sum(1 for k in common if (ans_txt[a][k] or "") == (ans_txt[b][k] or ""))
        print(f"  seed{a}-seed{b}: identical final-answer text={same}/{len(common)} ({same/len(common)*100:.1f}%)")

    print()
    print("=" * 70)
    print("R2-3 FIXED-BUDGET VGDA (T=0, budget = LLM selection size)")
    print("=" * 70)
    vdb = os.path.join(ROOT, "outputs", "r2_vgda_budget")
    if not os.path.exists(os.path.join(vdb, "eval.jsonl")):
        print("vdb eval missing — run evals first")
        return
    ev_vdb = {key(r): r for r in load_jsonl(os.path.join(vdb, "eval.jsonl"))}
    ev_base = {key(r): r for r in load_jsonl(os.path.join(ROOT, "outputs", "simpledoc_t0", "eval_full.jsonl"))}
    ev_force = {key(r): r for r in load_jsonl(os.path.join(ROOT, "outputs", "vgda_ablation_full", "eval_full.jsonl"))}

    summarize(list(ev_vdb.values()), "Fixed-budget VGDA (T=0)")
    summarize(list(ev_base.values()), "Baseline SimpleDoc+ T=0     ")
    summarize(list(ev_force.values()), "VGDA force (append top-5)   ")

    res_vdb = pages_of(load_json(os.path.join(vdb, "results.json")), "vdb")
    res_base = pages_of(load_json(os.path.join(ROOT, "outputs", "simpledoc_t0", "results.json")), "b")
    common2 = [k for k in ev_base if k in ev_vdb and k in ev_force]
    print(f"\npaired comparisons on {len(common2)} shared samples:")
    # page volume
    pv = [ (len(res_base[k]), len(res_vdb[k])) for k in common2 ]
    mean_base = sum(x for x, _ in pv) / len(pv)
    mean_vdb = sum(y for _, y in pv) / len(pv)
    print(f"  mean pages fed: baseline={mean_base:.2f}  fixed-budget={mean_vdb:.2f}")
    changed = sum(1 for k in common2 if res_base[k] != res_vdb[k])
    print(f"  selection sets changed: {changed}/{len(common2)} ({changed/len(common2)*100:.1f}%)")

    # answerable/NA decomposition of deltas vs baseline
    for name, ev_other in (("Fixed-budget vs baseline", ev_base), ("VGDA-force vs baseline", ev_force), ("Fixed-budget vs VGDA-force", ev_force)):
        if name.startswith("Fixed-budget vs baseline"):
            A, B = ev_vdb, ev_base
        elif name.startswith("VGDA-force vs baseline"):
            A, B = ev_force, ev_base
        else:
            A, B = ev_vdb, ev_force
        b_ans = c_ans = b_na = c_na = 0
        for k in common2:
            if k not in A or k not in B:
                continue
            if A[k].get("is_notanswerable_gt"):
                if B[k].get("score") == 1 and A[k].get("score") == 0:
                    c_na += 1
                if A[k].get("score") == 1 and B[k].get("score") == 0:
                    b_na += 1
            else:
                if B[k].get("score") == 1 and A[k].get("score") == 0:
                    c_ans += 1
                if A[k].get("score") == 1 and B[k].get("score") == 0:
                    b_ans += 1
        n_ans = sum(1 for k in common2 if not A[k].get("is_notanswerable_gt"))
        n_na = sum(1 for k in common2 if A[k].get("is_notanswerable_gt"))
        print(f"  {name}: ansΔ={ (b_ans-c_ans)/n_ans*100:+.2f}pp (B->A wins {b_ans}, loses {c_ans}) | "
              f"NAΔ={ (b_na-c_na)/n_na*100:+.2f}pp ({b_na} vs {c_na}) | "
              f"overallΔ={ (b_ans-c_ans + b_na-c_na)/len(common2)*100:+.2f}pp")

    # selection hit rate vs GT (evidence pages) for the retrieval-induced view
    samples = {key(s): s for s in load_json(os.path.join(ROOT, "data", "MMLongBench", "samples.json"))}
    for lbl, pmap in (("baseline", res_base), ("fixed-budget", res_vdb)):
        hit = 0
        tot = 0
        for k in pmap:
            s = samples.get(k)
            if not s:
                continue
            ep = s.get("evidence_pages") or []
            if isinstance(ep, str):
                try:
                    ep = json.loads(ep)
                except (ValueError, json.JSONDecodeError):
                    ep = []
            if not ep:
                continue
            tot += 1
            if set(int(p) for p in ep) & set(pmap[k]):
                hit += 1
        if tot:
            print(f"  GT-page hit rate ({lbl}): {hit}/{tot} = {hit/tot*100:.1f}%")


if __name__ == "__main__":
    main()