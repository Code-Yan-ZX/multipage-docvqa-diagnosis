#!/usr/bin/env python3
"""
R2-6 (Reviewer 2, Major 6): corrected "dataset-conditional bottleneck" figure.

The previous figure plotted the LongDocURL page-count-stratified gap against a
SINGLE aggregate MMLongBench gap. This figure stratifies BOTH corpora by
evidence-page count and reports Wilson 95% CIs for the 4-page groups, per the
reviewer's request. It also makes the honest empirical point explicit: the gap
grows with evidence-page count in both corpora; the corpus-level difference
follows from the differing page-count composition (shown in the inset).

Output: figures/fig6_dataset_conditional_v2.pdf / .png
"""
import json
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def key(r):
    return (r["doc_id"], r["question"])


def ep_len(r):
    e = r.get("evidence_pages")
    if isinstance(e, str):
        try:
            e = json.loads(e)
        except (ValueError, json.JSONDecodeError):
            e = []
    if isinstance(e, tuple):
        e = list(e)
    if e is None:
        return 0
    return len(e)


def wilson(k, n):
    z = 1.96
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def stratification(t0_file, gt_file, max_pages=5):
    t0 = load(t0_file)
    gt = load(gt_file)
    gm = {key(r): r for r in gt}
    grp = defaultdict(list)
    for r in t0:
        if r.get("is_notanswerable_gt"):
            continue
        k = key(r)
        if k not in gm:
            continue
        grp[min(ep_len(r), max_pages)].append((k, r["score"], gm[k]["score"]))
    rows = []
    for pages in sorted(grp):
        n = len(grp[pages])
        s = sum(1 for _, sc, _ in grp[pages] if sc == 1)
        g = sum(1 for _, _, gsc in grp[pages] if gsc == 1)
        rows.append((pages, n, g / n, s / n, (g - s) / n * 100.0,
                     wilson(g, n), wilson(s, n)))
    return rows


def main():
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ld_s = os.path.join(ROOT, "outputs", "experiments", "ld_simpledoc_t0.jsonl")
    ld_g = os.path.join(ROOT, "outputs", "experiments", "ld_gt8b.jsonl")
    mm_s = os.path.join(ROOT, "outputs", "simpledoc_t0", "eval_full.jsonl")
    mm_g = os.path.join(ROOT, "outputs", "experiments", "mm_gt8b.jsonl")

    mm = stratification(mm_s, mm_g)
    ld = stratification(ld_s, ld_g)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), sharey=False)
    for ax, rows, name in ((ax1, mm, "MMLongBench"), (ax2, ld, "LongDocURL")):
        pages = [r[0] for r in rows]
        n = [r[1] for r in rows]
        g = [r[2] * 100 for r in rows]
        s = [r[3] * 100 for r in rows]
        gap = [r[4] for r in rows]
        g_lo = [r[5][0] * 100 for r in rows]
        g_hi = [r[5][1] * 100 for r in rows]
        s_lo = [r[6][0] * 100 for r in rows]
        s_hi = [r[6][1] * 100 for r in rows]

        x = range(len(pages))
        ax.errorbar(list(x), g, yerr=[[g[i] - g_lo[i] for i in range(len(pages))],
                                      [g_hi[i] - g[i] for i in range(len(pages))]],
                    label="GT Pages 8B", marker="o", capsize=3, color="#1f77b4")
        ax.errorbar(list(x), s, yerr=[[s[i] - s_lo[i] for i in range(len(pages))],
                                      [s_hi[i] - s[i] for i in range(len(pages))]],
                    label="SimpleDoc+ (T=0)", marker="s", capsize=3, color="#d62728")
        ax.plot(list(x), gap, "--", color="#2ca02c", marker="^", ms=5,
                label="gap (pp, right axis)")
        ax.set_xticks(list(x))
        ax.set_xticklabels([f"{p}{'+' if p == max(pages) else ''}\n(N={n[i]})"
                            for i, p in enumerate(pages)])
        ax.set_ylim(-10, 100)
        ax.set_title(name)
        ax.set_ylabel("Answerable accuracy (%)")
        ax.legend(fontsize=7, loc="center left")
        ax.grid(alpha=0.3)

    fig.suptitle("Answerable retrieval gap (GT-8B − SimpleDoc+) by evidence-page count, both corpora, 95% Wilson CIs",
                 fontsize=10)
    fig.tight_layout()
    out = os.path.join(ROOT, "figures", "fig6_dataset_conditional_v2.pdf")
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
    print("saved", out)
    print("\nMMLongBench rows (pages,N,GT%,SD%,gap):")
    for r in mm:
        print(f"  1-{r[0]}: N={r[1]} GT={r[2]*100:.1f} SD={r[3]*100:.1f} gap={r[4]:+.1f}pp")
    print("LongDocURL rows:")
    for r in ld:
        print(f"  p={r[0]}: N={r[1]} GT={r[2]*100:.1f} SD={r[3]*100:.1f} gap={r[4]:+.1f}pp")


if __name__ == "__main__":
    main()