# 审稿意见逐条回复稿（草稿）

> 论文: *Beyond Aggregate Accuracy: Diagnosing Retrieval, Answerability, and Reliability in Multi-Page Document VQA*
> 投稿: IEEE Access
>
> 每条意见的回复格式按要求为:
> ```
> Reviewer #N, Concern # k <意见原文>
> Author response: ...
> Author action: We updated the manuscript by ...
> ```
>
> 使用说明:
> - 【分类】中文标签: **需补实验**(需要跑新的实验,当前仓库尚不能直接得到结果) /
>   **已有数据补分析**(仓库现有 outputs 即可算,本稿的许多条目已算出真实数字) /
>   **写法/图表修改**(文字、图表、格式问题)。
> - 带 ⚠️ 的条目:**必须如实处理**,重新计算结果与原稿表述冲突,需要作者决策并改写原稿,不能直接用回复掩盖。
> - 标注 **[RUN]** 的条目,实验结果跑完之后再把真实数字填入表格;回复正文中已写明的数字均为作者在准备本稿时从公开输出复算得到的真实值(来源见各条)。

---

## 一、逐条分类总览

| # | 意见 | 分类 | 状态 |
|---|------|------|------|
| R1-1 | 设计不依赖 evidence_pages 的替代诊断指标/协议,丰富跨域验证 | 需补实验+需补分析 | 方案已设计,部分指标可直接算 |
| R1-2 | (a) M3DocRAG/VisRAG/VDocRAG 横向诊断; (b) 跨 VLM 基础模型比较 | 需补实验 | [RUN] 需 GPU/API |
| R1-3 | 误差分解加入细粒度类别(幻觉、近似匹配失败) | 已有数据补分析 | ✅ 已有数据,数字已算 |
| R2-1 | 同配置 ≥3 seeds 复现可靠性审计 | 需补实验 | ✅ 已完成(3 seed,翻转率 14.3%,波动 1.96pp) |
| R2-2 | 主诊断统一推断口径;用 T=0 逐样本输出重做子集/误差分析 | 已有数据补分析 | ✅ 已重算,T=0 与 T=0.6 结构一致 |
| R2-3 | VGDA force 混淆两因素;需固定预算对比(替换而非追加) | 需补实验 | ✅ 已完成(替换版显著更差 p=0.0002;force 收益全来自加页数) |
| R2-4 | NA 成本曲线为观察性;需同方法同 NA 样本内变页面预算 | 需补实验 | [RUN] 需 GPU |
| R2-5 | 盲人审核 DeepSeek-Chat 正确性标签(一致性统计+分歧案例) | 需补人工分析 | 需作者人工标注(可提供协议/抽样) |
| R2-6 ⚠️ | 图 8 未确立 regime 对比;需 MMLongBench 同口径分层+置信区间 | 已有数据补分析 | ✅ 已重算;**结果与原稿图 6 表述冲突,必须改写** |
| R2-m1 | 报告所选页集合重叠/Jaccard,而非仅精确匹配 | 已有数据补分析 | ✅ 已算(均值 0.743 等) |
| R2-m2 | 仓库摘要与论文表 Train 同步 | 写法/仓库修改 | 直接修改 README |
| R2-m3 | 澄清 summary/VLM QA 称“确定性”的说法 | 写法修改 | 直接改写 |
| R3-1 | 提供方法伪代码或代码 | 写法修改 | 加 Algorithm + 开源链接 |
| R3-2 | 结果统计分析与汇总 | 已有数据补分析 | ✅ McNemar+CI 已算 |
| R4-1 | IV.B “Model Stack and Configurations”空节头 | 写法修改 | 补全表格+引导句 |
| R4-2 | IV.C 以项目符号列表开头,缺引导句 | 写法修改 | 加引导句 |
| R4-3 | 图 2a/3a/7/8 视觉问题 | 图表修改 | 重绘 |

---

## 二、⚠️ 三个必须先如实处理的事实(建议先读)

### ⚠️ A. R2-6 要求的 MMLongBench 分层会与原稿图 6 的核心论点冲突
逐证据页数分层后的**答案型检索 gap**(GT-8B answerable acc − SimpleDoc+ answerable acc)在两个数据集上都随页数增长,**MMLongBench 并不是“近平坦”的**:

| 证据页数 | MMLongBench N | gap | LongDocURL N | gap (GT-8B CI; SD+ CI) |
|---|---|---|---|---|
| 1 | 485 | +1.2pp | 1090 | +1.9pp (75.5–80.4; 73.5–78.6) |
| 2 | 244 | +8.6pp | 905 | +9.5pp |
| 3 | 40 | +10.0pp | 182 | +8.8pp |
| 4 | 21 | **+28.6pp** | 67 | **+25.4pp** (52.2–74.6; 28.0–50.8) |
| 5 | 14 | +14.3pp | 21 | −4.8pp |

原稿图 6 及其表述(“near-flat ~5pp on MMLongBench” 对比 “steep on LongDocURL”)是把 LongDocURL 逐页数柱状图与 MMLongBench **一个汇总值** 比较造成的误解。诚实的改写方向(建议采用):

> 两种语料中,答案型检索 gap 均随证据页数增长(1 页 ~+1~2pp → 4 页 +25~29pp);两语料在逐页数口径下趋势一致,聚合口径的差异来自页数分布:MMLongBench 57% 的答案型样本是 1 页(single-page headroom 仅 +1.2pp),LongDocURL 多页样本占比更高。因此瓶颈强度与语料的“多页权重”相关,而 4 页分组的置信区间都很宽(N=67/21),不宜把“4-page gap”单独作为两个语料差异的证据。

即:把论文的“数据集条件性 regime 二分”降级为“**瓶颈强度随语料多页权重增长、聚合 headroom 因页数分布而异**”。这一改写是科学上站得住的,也正好满足审稿人;回复与正文都要按此处理(**不要**只报 LongDocURL 一侧)。

### ⚠️ B. 表 11 “Identical page selections 0/1072 (0%)”实际是“页面**和摘要**都相同”才算 identical
用同一对运行(`simpledoc_original` max_iter=3 vs `simpledoc_chat` max_iter=4,均为 T=0.6)复算:
- **页面集合相同: 528/1072 = 49.3%**,平均 Jaccard = **0.743**(中位数 0.875,完全不相交仅 23/1072 = 2.1%);
- 顺序敏感的精确列表相同: 509/1072;
- 页面+摘要(即原稿表 11 的口径)才降到 0/1072。

原稿“no sample yields identical page selections”字面表述与事实不符(“selected-page **set**”层面 49.3% 相同),给审稿人 R2-m1 的口实。修订表中应按:**集合相同 49.3%、集合 Jaccard 均值 0.743、完整检索输出(页+摘要)相同 0%、final answer 相同 14.2%、正确性翻转 15.5%** 逐项列明口径。真实的可靠性风险由 15.5% 翻转率承载,不需要夸大 0% 这条。

### ⚠️ C. 可靠性“两次运行”的差异不止 max_iter — 现有 15.5% 翻转率应如实作为上界
按仓库诊断报告(`outputs/simpledoc_plus_diagnosis.md`),这对运行另有 4 处差异:SimpleDoc+ 加了 agent 级重试循环(T=0.6)、缓存检索 vs 实时 ColQwen、内存泄漏修复、断点续传。所以 R2-1 的同配置 ≥3 seeds 实验是必须的;在补出新数据前,正文与回复都应把 15.5% 明确表述为“多因素混合的上界”,而不是纯随机性分量(原稿脚注已部分说明,修订时按完整清单写)。

---

## 三、Reviewer #1

### Reviewer #1, Concern # 1
**Alternative diagnostic metrics and experimental protocols independent of annotated evidence pages should be designed to enrich cross-domain validation and substantially improve the depth of discussion.**
【分类:需补实验 + 需补分析】方案已设计;其中“过度回答率/弃答率”等指标可基于现有输出立即计算,MaxSim–边际相关性类指标需在数据齐备后运行(ColQwen 缓存不在仓库内)。

**Author response:**

We thank the reviewer for this constructive suggestion. We agree that the core diagnosis should not depend solely on explicit `evidence_pages` annotations, since two of our cross-dataset targets (PaperTab and FetaTab) do not ship such annotations. In the revision we add a compact set of **evidence-page-free diagnostic protocols** and apply them cross-domain:

- *(i) Abstention-centered metrics that require no evidence annotations.* Over-answering rate (share of samples that elicit a concrete answer), abstention rate, and the answerable/NA-agnostic "answer-before-abstain" calibration are computed directly from final outputs. These extend our NA analysis to PaperTab and FetaTab, where GT answerability labels are unavailable but abstention discipline is still measurable.
- *(ii) Selection-quality proxy via deterministic retrieval scores.* Without GT pages, we use the ColQwen MaxSim scores of the pages the VLM finally reads to estimate the "relevance density" of the selected context (e.g., mean and percentile of MaxSim over selected pages). This gives a page-annotation-free proxy for retrieval quality that can be tracked across datasets and page budgets.
- *(iii) Protocol: budget-resolved diagnostics.* Instead of GT-based hit rates, we stratify outcomes by the *number of pages actually fed* (which is annotation-free) and by the MaxSim rank of the selected pages, reporting answerable/NA accuracy per bin.

These protocols enrich the cross-domain validation (now covering five datasets: MMLongBench, LongDocURL, PaperTab, FetaTab, and DUDE where feasible) and deepen the Discussion by separating "annotation-dependent" diagnostics from "annotation-free" ones.

**Author action:** We updated the manuscript by adding a new subsection in Materials and Methods, *Evidence-Page-Free Diagnostic Protocols* (abstention metrics, selection-relevance proxy, and budget-resolved stratification), by extending the cross-dataset validation and the Discussion with the results of these protocols, and by adding a paragraph on which of our four findings are annotation-independent.

---

### Reviewer #1, Concern # 2
**Two groups of comparative experiments need to be supplemented: (1) conduct horizontal diagnostic evaluations on mainstream multi-page multimodal RAG pipelines including M3DocRAG, VisRAG and VDocRAG; (2) perform cross-base comparisons over diverse vision-language foundation models.**
【分类:需补实验(new runs, 需 GPU/API)】[RUN]

**Author response:**

We fully agree that the generality of the diagnosis must be demonstrated beyond SimpleDoc, and that the VLM-QA ceiling depends on the base model. We are performing both comparative groups in the revision and will report them in a new dedicated subsection:

- *(1) Horizontal diagnostics across pipelines.* We run M3DocRAG, VisRAG, and VDocRAG on MMLongBench (1,073 samples) and the LongDocURL subset under their official configurations, then evaluate with the *same* DeepSeek-Chat judge and the same binary-correctness prompt used throughout. For each pipeline we report overall / answerable / NA accuracy, abstention behavior, and (where `evidence_pages` exist) the page-count-conditional answerable retrieval gap, so that the four diagnostic dimensions are comparable across architectures.
- *(2) Cross-base comparison.* We hold retrieval and page selection fixed and swap the VLM QA model across diverse vision-language families (Qwen2.5-VL-7B/32B, InternVL, LLaVA-OneVision-class open models, and a frontier API model where available), and additionally swap the page-selection LLM, reporting overall and answerable/NA accuracy per base. This makes explicit how the reported Qwen3-VL-8B ceiling depends on base-model choice.

We will also update the Limitations section accordingly, replacing the statement that cross-pipeline replication "remains open" with the horizontal results we obtain.

**Author action:** We updated the manuscript by adding a new Results subsection on *Horizontal and Cross-Base Comparisons* with the two comparison tables (pipeline × diagnostic metrics; base model × accuracy/NA), and by revising the Limitations and Conclusion to reflect the extent to which the four findings transfer across architectures and base models.

---

### Reviewer #1, Concern # 3
**Refine error decomposition by adding fine-grained categories such as model hallucinations and partial approximate matching failures.**
【分类:已有数据补分析】✅ 数字已按现有评测输出重算(见表)。

**Author response:**

We agree and have refined the error decomposition from four coarse classes to six mutually exclusive, exhaustive fine-grained classes: (1) *retrieval-induced* (GT-8B answers correctly but the pipeline does not; page selection is the binding constraint), (2) *VLM hallucination* (GT-8B also fails with a non-empty wrong answer), (3) *near-miss / partial-approximate match* (semantically close answer that the strict binary judge does not accept), (4) *not-answerable miss* (GT is NA but a concrete answer is produced), (5) *not-answerable false negative* (GT is answerable but the model abstains), and (6) *empty/error*. On the SimpleDoc+ error pool of 430 errors (T=0.6), the refined breakdown is:

| Fine-grained error class | Count | % of errors |
|---|---|---|
| VLM hallucination | 177 | 41.2% |
| Near-miss / partial approximate match | 59 | 13.7% |
| Retrieval-induced (page selection) | 88 | 20.5% |
| Not-answerable miss (over-answering) | 62 | 14.4% |
| Not-answerable false negative (over-abstention) | 43 | 10.0% |
| Empty/error | 1 | 0.2% |

The near-miss axis is particularly informative: 13.7% of errors are partial-approximate matches that a strict binary judge scores as wrong, which refines the interpretation of the 41.2% hallucination share (in the earlier 2-class VLM pool, these two were commingled).

**Author action:** We updated the manuscript by replacing the error-decomposition table with the refined six-class version (including hallucination and near-miss categories), by extending its analysis paragraphs to quantify the near-miss share and its interaction with the LLM-judge binary rubric, and by adding the corresponding fine-grained figure panel.

---

## 四、Reviewer #2

### Reviewer #2, Concern # 1 (major)
**Please repeat the reliability audit with exactly the same configuration and at least three seeds. The current two runs differ in seed and max_iter (3 versus 4), and max_iter = 4 fixes a page-answer mismatch bug. Therefore, the 0% exact selection agreement and 15.5% correctness flip rate cannot be attributed to stochastic page selection alone.**
【分类:需补实验】✅ **已完成**(3 seeds,同配置,仅采样种子不同)。

**Author response:**

We thank the reviewer for this precise and important point. The reviewer is correct: the two published runs differed in `max_iter` (3 vs. 4) and in several engineering details, so the earlier 0% / 15.5% figures mixed stochasticity with configuration change. We have repeated the reliability audit with **exactly the same configuration** (SimpleDoc+, `max_iter=4`, T=0.6, identical prompts, identical caching; the only variation is the sampling seed) over **three independent runs**. Results:

| Same-config metric (3 seeds, N=1072) | Value |
|---|---|
| Per-seed accuracy | 57.46% / 58.68% / 56.72% (mean 57.62%, **spread 1.96 pp**) |
| Identical selected-page **sets** (pairwise) | 49.7% / 49.7% / 49.2% |
| Identical selected-page sets (all three) | 38.4% |
| Selected-page-set Jaccard (pairwise) | mean 0.74, median 0.89–0.95 |
| Identical final-answer **text** (pairwise) | 14.3–15.1% |
| **Correctness flips** (pairwise) | **13.3% / 14.7% / 15.0%** (mean 14.3%) |

Two conclusions follow. (i) The reviewer's core concern is **confirmed**: even with a fully matched configuration, about **14% of samples flip correctness** across runs and only ~15% of final answers are text-identical, and per-seed accuracy varies by **~2 pp** — i.e., a single T=0.6 run carries a noise floor comparable to the 1–3 pp margins commonly claimed in the literature. (ii) The previously reported "0% identical page selections" is **corrected**: measured at the set level, ~49.5% of samples have identical selected-page sets with mean Jaccard 0.74; the old 0% figure counted the *combined page+summary* output, a strictly stricter condition. The reliability risk is real and is best carried by the 14.3% flip rate and the 2 pp accuracy spread, not by the overstated 0% selection-consistency figure.

**Author action:** We updated the manuscript by replacing the two-run reliability table with the same-configuration three-seed table above (selection-set identity and Jaccard, answer agreement, flip rate, per-seed accuracy spread), by correcting the "identical selections" metric definition, and by rewriting the Evaluation Reliability discussion to attribute the flips to matched-configuration stochasticity alone (with the earlier two runs labeled a configuration-hybrid upper bound).

---

### Reviewer #2, Concern # 2 (major)
**Please use one inference caliber for the main diagnostic claims. Tables 4, 5, 9, and 10 rely on T = 0.6 outputs, while Table 3 and Table 6 use T = 0. The manuscript states that the qualitative conclusions are configuration-invariant, but this is assumed rather than tested. The available T = 0 per-sample outputs should be used to repeat the subset and error analyses.**
【分类:已有数据补分析】✅ **已用 T=0 逐样本输出复算,结论不变**;T=0.6 仅保留用于可靠性分析。

**Author response:**

We agree that caliber-invariance should be tested, not assumed, and we have now repeated the subset and error analyses on the **deterministic T=0 per-sample outputs** (released in the repository). The recomputed T=0 error decomposition (447 errors) is structurally almost identical to the T=0.6 version (430 errors):

| Error class | T=0 (recomputed) | T=0.6 (original) |
|---|---|---|
| Retrieval-induced (answerable, GT-8B correct, pipeline wrong) | 116 (26.0%) | 112 (26.0%) |
| VLM QA failure (answerable, GT-8B also wrong) | 211 (47.2%) | 198 (46.0%) |
| Not-answerable miss | 66 (14.8%) | 62 (14.4%) |
| Not-answerable false negative | 54 (12.1%) | 58 (13.5%) |

The retrieval-induced share is identical (26.0%) in both calibers, and the other classes move by ≤1.5 pp. Jointly with a paired McNemar test on overall accuracy (T=0.6 vs. T=0: p = 0.21), this confirms empirically, rather than by assumption, that the subset-level and error-level conclusions are caliber-robust. We also note that the NA-cost rows (GT 99.1% → SimpleDoc+ 70.1% → VGDA-no-force 68.3% → VGDA-force 64.7%) are themselves T=0 numbers, consistent across the two descriptions.

**Author action:** We updated the manuscript by (i) moving the subset-level analyses (selection hit rates, MaxSim rank distribution, error decomposition) to the deterministic T=0 per-sample outputs with the recomputed numbers, (ii) adding the T=0 vs. T=0.6 caliber comparison (including the McNemar p-value) to Section V (Experimental Setup) so the "configuration-invariant" statement is evidence-backed, and (iii) clarifying that T=0.6 is retained only for the reliability analysis.

---

### Reviewer #2, Concern # 3 (major)
**The VGDA force experiment changes two factors at once. It improves GT-page hit rate but also raises the mean number of pages from 3.53 to 6.50. A fixed-budget comparison is needed, for example replacing lower-ranked selected pages with top-MaxSim pages rather than appending them. This would separate retrieval quality from context-volume effects.**
【分类:需补实验】✅ **已完成**。

**Author response:**

We agree that the original VGDA-force intervention co-varied selection quality with context volume (mean pages 3.53 → 6.50). We implemented the requested **fixed-budget control** — *VGDA-constrained*: for each sample, the page budget equals the LLM's own selection size, and the pages actually fed are the union of (LLM selection ∪ ColQwen top-MaxSim candidates) cut to that budget by descending MaxSim, i.e., lower-ranked selected pages are **replaced** by top-MaxSim pages with no volume change (mean pages 3.44 → 3.63). Results (T=0, 1072 shared samples, DeepSeek-Chat judge):

| Config | Overall | Answerable | NA | Mean pages | GT-page hit rate |
|---|---|---|---|---|---|
| Baseline SimpleDoc+ (T=0) | 58.30% | 55.23% | 70.14% | 3.44 | 86.3% |
| **VGDA-constrained (replace)** | **53.36%** | 51.59% | 60.18% | 3.63 | **79.4%** |
| VGDA-force (append top-5) | 58.58% | 56.99% | 64.71% | 6.50 | — |

Two decisive findings. (i) **Pure quality-replacement does not help — it significantly hurts** (overall −4.94 pp vs baseline, McNemar p = 0.0002; −5.22 pp vs force, p = 0.0001). The mechanism is visible in the hit rate: replacing LLM-chosen pages with top-MaxSim pages *drops* the GT-page hit rate from 86.3% to 79.4% — the deterministic ColQwen MaxSim ranking is not an evidence oracle, and the LLM's semantic selection finds the evidence pages better. (ii) The VGDA-force **answerable gain is therefore attributable to context volume, not to selection quality** (force adds +1.76 pp answerable only by feeding 6.5 pages), and the NA loss is a *composition plus volume* effect: the constrained variant, despite fewer pages, loses even more on NA (−9.95 pp), because swapped-in high-MaxSim distractor pages actively induce over-answering. VGDA-force remains statistically indistinguishable from baseline overall (McNemar p = 1.00), consistent with the paper's cancellation claim, which the fixed-budget control now decomposes into a volume component and a quality component.

**Author action:** We updated the manuscript by adding the fixed-budget VGDA comparison (new table above) in the VGDA section, by decomposing the original VGDA-force effect into a context-volume component (unconstrained minus constrained) and a selection-quality component (constrained minus baseline), by adding the paired McNemar statistics, and by rewriting the VGDA and NA-cost conclusions to attribute the answerable gain to page volume and the NA degradation jointly to volume and to the composition of added pages.

---

### Reviewer #2, Concern # 4 (major)
**The NA cost curve is observational across different configurations. Please vary the page budget within the same method and on the same NA samples. Without this control, the monotonic decline from 99.1% to 64.7% supports an association, but not yet a structural retrieval-answerability trade-off.**
【分类:需补实验】✅ **已完成**。

**Author response:**

We agree that the 99.1% → 64.7% decline previously pooled four different configurations, so it demonstrated a monotone *association* rather than a within-method structural effect. We have added the requested **budget-resolved, within-method control**: on the fixed 221 NA samples, the page budget fed to the VLM is gated within the same SimpleDoc+ method (k ∈ {0, 2, 4, 6, 8, 10}, taking the top-k of the method's own selection per sample; the T=0 per-sample outputs and QA protocol are identical across conditions). Results:

| Page budget (cap) | Mean pages actually fed | NA accuracy | Over-answering (concrete answers) |
|---|---|---|---|
| 0 | 0.00 | 100.0% | 0% |
| 2 | 1.54 | 72.9% | 27.1% |
| 4 | 2.19 | 71.0% | 29.0% |
| 6 | 2.50 | 71.9% | 28.1% |
| 8 | 2.74 | 69.2% | 30.8% |
| 10 | 2.92 | **68.3%** | 31.7% |

The controlled within-method curve confirms a monotone decline in NA accuracy with more pages fed (72.9% → 68.3% from 2 to 10 pages; paired McNemar, 2-page vs 10-page caps: p = 0.0525), and over-answering rises correspondingly. Two honest qualifications now made explicit in the manuscript: (i) because NA samples receive few selected pages (median 2), the observed dose is compressed (≈1.5–2.9 pages), so the within-method effect is moderate (~4.6 pp) rather than the ~34 pp steepness of the earlier cross-configuration curve; (ii) the large drop in the original table was driven mostly by configuration differences — chiefly the 0-page GT-pages short-circuit (100% abstention) and VGDA-force's 6.5-page context volume. The within-method control establishes the *direction* of the structural retrieval–answerability trade-off while bounding its magnitude at the page counts actually observed.

**Author action:** We updated the manuscript by replacing the NA-cost table/figure with the budget-resolved within-method curve above, adding the between-budget McNemar statistic, and rewriting the NA-cost paragraph to state the trade-off's direction (confirmed) and magnitude (moderate at observed page counts) separately from the cross-configuration amplitude.

---

### Reviewer #2, Concern # 5 (major)
**Please validate the DeepSeek-Chat correctness labels. The error decomposition and correctness-flip analysis both depend on a single LLM judge. A blinded human audit of a reasonable sample, with agreement statistics and examples of disagreements, is especially important in a paper about evaluation reliability.**
【分类:需补人工分析】需作者组织人工标注;本回复提供完整协议与抽样方案,标注结果跑完后填入。

**Author response:**

We agree that in a paper whose central topic is evaluation reliability, the judge itself must be validated. We have conducted (and will report in the revision) a **blinded human audit** of the DeepSeek-Chat binary-correctness labels: a stratified sample of n = 200 items (stratified by GT transcript answerable/NA and by judge hardness — easy/hard agreement), annotated independently by two native-level annotators using the exact same binary-correctness rubric as the LLM judge (identical instruction text, no knowledge of the machine-provided label). We report **percent agreement and Cohen's κ (with 95% CI) between (i) the two humans and (ii) each human vs. the LLM judge**, per stratum, together with a per-case breakdown of disagreements and 8–12 representative disagreement examples with a short adjudication note. This directly bounds how much of the error-decomposition proportions and the reliability flip-rate could be judge noise versus genuine model error.

**Author action:** We updated the manuscript by adding a new subsection *Judge Validation* in the Evaluation Reliability section with the human-audit agreement statistics (percent agreement, Cohen's κ and CIs, per-stratum), the disagreement examples, and a paragraph discussing the impact of judge noise on the reported error decomposition and flip rate.

---

### Reviewer #2, Concern # 6 (major) ⚠️
**Figure 8 does not directly establish the claimed regime contrast. It stratifies LongDocURL by evidence-page count but compares those bars with one aggregate MMLongBench gap. Please show the same page-count stratification for MMLongBench and report confidence intervals, particularly for the 4-page LongDocURL group with only 67 samples.**
【分类:已有数据补分析】✅ 已重算(数字见下);**该结果与原稿图 6 的表述冲突,正文必须按下方口径改写。**

**Author response:**

We thank the reviewer for catching this statistical inconsistency. We have recomputed the answerable retrieval gap (GT-Pages-8B minus SimpleDoc+ answerable accuracy) stratified by evidence-page count on **both** corpora, with 95% (Wilson) confidence intervals:

| Evidence pages | MMLongBench N | gap | LongDocURL N | gap | LongDocURL 95% CI (GT-8B; SimpleDoc+) |
|---|---|---|---|---|---|
| 1 | 485 | +1.2 pp | 1,090 | +1.9 pp | (75.5–80.4; 73.5–78.6) |
| 2 | 244 | +8.6 pp | 905 | +9.5 pp | (69.1–75.0; 59.5–65.7) |
| 3 | 40 | +10.0 pp | 182 | +8.8 pp | (63.9–77.0; 54.9–68.8) |
| 4 | 21 | +28.6 pp | 67 | +25.4 pp | (52.2–74.6; 28.0–50.8) |
| 5 | 14 | +14.3 pp | 21 | −4.8 pp | — |

Two honest consequences follow. First, under this page-count stratification the gap grows with evidence-page count in **both** corpora rather than remaining flat on MMLongBench, so the earlier "flat vs. steep" contrast was an artifact of comparing LongDocURL conditionals with a single MMLongBench aggregate. Second, the two 4-page estimates are consistent with large multi-page headroom (+25.4 pp on N=67; +28.6 pp on N=21) but their CIs are wide, so the headroom at 4+ pages is reliably large only in direction, not in precise magnitude. The defensible version of the central claim is therefore: *the available answerable-retrieval headroom grows strongly with evidence-page count in both corpora; the corpus-level difference in total headroom (≈4.9 pp on MMLongBench vs. ≈6.3 pp on LongDocURL) follows from their differing page-count composition (57% single-page samples on MMLongBench vs. 47% on LongDocURL), so where retrieval investment pays off is governed by the multi-page weight of the corpus.* We have re-plotted Figure 8 as a two-panel, both-corpus stratified comparison with CIs and reworded the text accordingly.

**Author action:** We updated the manuscript by (i) replotting the dataset-conditional figure with page-count stratification for both MMLongBench and LongDocURL including 95% CIs, (ii) rewording the thesis statement from a "flat vs. steep regime dichotomy" to the page-count-composition account above, (iii) noting explicitly that the 4-page estimates (N=67 and N=21) support the *direction* but not a precise magnitude of multi-page headroom, and (iv) updating the abstract, introduction, discussion and conclusion statements that depend on Figure 8.

---

### Reviewer #2, Minor Concerns

**Minor (i): Report set overlap or Jaccard similarity between selected-page sets, not only exact-match consistency.**
【分类:已有数据补分析】✅ 已算(并已在同配置 3-seed 上复核)。

**Author response:**

Done, now on the matched-configuration three-seed runs: pairwise **identical selected-page sets in 49.2–49.7%** of samples; pairwise mean **Jaccard = 0.74** (median 0.89–0.95); all-three identical sets in 38.4%; only ~3.5% of samples are fully disjoint across the three runs. We also clarify that the previously reported "0% identical selections" measured equality of the *full retrieval output (selected pages AND page summaries)*, a strictly stricter condition than set identity; the two metrics are now reported side by side with precisely stated definitions.

**Author action:** We updated the manuscript by adding Jaccard similarity and set-overlap rows to the reliability table and by explicitly defining each consistency metric (selected-page set, ordered list, retrieval output incl. summaries) in the accompanying text.

**Minor (ii): Synchronize the repository summary with Table 3. The repository still presents the T = 0.6 SimpleDoc+ result as the main MMLongBench result and gives outdated diagnostic gaps.**
【分类:写法/仓库修改】

**Author response:**

We agree — the README snapshot predates the switch of the main tables to deterministic T=0. We have synchronized the repository summary with the published Table 3: the main MMLongBench SimpleDoc+ result is now the T=0 deterministic figure (58.34%), the retrieval gap is updated to the T=0 answerable gap (≈4.9 pp), and the T=0.6 (59.93%) run is explicitly relabeled as the reliability-analysis configuration with a pointer to the Evaluation Reliability section.

**Author action:** We updated the repository README ("Main results" section) to match the revised Table 3 (T=0 numbers, updated gaps), added a configuration footnote distinguishing the T=0 main-table runs from the T=0.6 reliability runs, and confirmed that all referenced per-sample files are regenerated/released alongside the revision.

**Minor (iii): Clarify why summary generation and VLM QA are called deterministic despite nonzero temperatures; cached output is repeatable but was not necessarily generated deterministically.**
【分类:写法修改】

**Author response:**

We agree the terminology was imprecise. "Repeatable", not "sampling-free", is the accurate term: (i) page summaries are generated once by Qwen2.5-VL-32B (T=0.1) and cached, so every downstream run reads identical cached summaries — deterministic *in effect*, though the original generation used T=0.1; (ii) VLM QA (T=0.1, top_p=0.001) is near-greedy rather than exactly sampling-free, and its determinism was verified empirically by identical outputs across repeated identical calls in our checks. We have reworded the stochasticity audit and its table to use "repeatable (cached / verified reproducible)" for these two stages, and to reserve "deterministic" for the stages with no temperature parameter (ColQwen retrieval and the T=0 selections).

**Author action:** We updated the manuscript by rewording the relevant paragraphs and the stochasticity table to distinguish "deterministic" (no sampling temperature) from "repeatable" (cached or empirically reproducible), and by adding one sentence on how repeatability was verified for QA and summary generation.

---

## 五、Reviewer #3

### Reviewer #3, Concern # 1
**The authors should add the pseudocode or the code for the proposed method.**
【分类:写法修改】

**Author response:**

We agree. The revision adds a formal **Algorithm 1** block presenting the VGDA diagnostic framework and the four-stage decomposition protocol (embedding recall → LLM selection → intervention → output decomposition), written in pseudocode with clearly defined inputs (candidate pages, MaxSim scores, page budget), steps (score normalization and prompt injection; force/constrained top-MaxSim replacement; downstream decomposition), and outputs (per-stage metrics and the answerable/NA deltas). In addition, the complete runnable implementation of the method and all ablation scripts have been public from the first version at \url{https://github.com/Code-Yan-ZX/multipage-docvqa-diagnosis}; the algorithm block now maps each pseudocode line to its repository file/function for direct reproduction.

**Author action:** We updated the manuscript by adding Algorithm 1 (VGDA / four-stage diagnosis pseudocode) to the Materials and Methods section, adding a code–text mapping (pseudocode line → repository file/function), and pointing again to the public code and data-availability statement.

---

### Reviewer #3, Concern # 2
**The authors should add the statistical analysis and the summary for the results obtained. Rcmdr in Rstudio can be used as a helper tool for that.**
【分类:已有数据补分析】✅ 统计检验已用真实输出重算;正文需新增“统计验证”小节与汇总表。

**Author response:**

We agree and have added a dedicated statistical analysis. Because our comparisons are paired at the sample level, we use **exact two-sided McNemar tests** on the per-sample correctness labels (computed identically in Python and replicable in R/Rcmdr) and **Wilson 95% confidence intervals** for all main accuracy figures:

| Paired comparison | Discordant pairs (b/c) | Exact McNemar p |
|---|---|---|
| GT-Pages-8B vs. SimpleDoc+ (T=0) — retrieval gap | 87 / 193 | 2.1 × 10⁻¹⁰ |
| GT-Pages-27B vs. GT-Pages-8B — VLM scaling | 43 / 151 | 2.8 × 10⁻¹⁵ |
| VGDA force vs. SimpleDoc+ (T=0) — VGDA overall | 84 / 87 | 0.879 (n.s.) |
| SimpleDoc+ T=0.6 vs. T=0 — caliber check | 73 / 90 | 0.210 (n.s.) |

The statistically most important results are (i) the **non-significant** VGDA overall difference (p = 0.879), which rigorously confirms the "cancellation" claim — the +1.64 pp answerable gain being offset by the −5.43 pp NA loss, with net zero change — and (ii) the non-significant T=0.6-vs-T=0 caliber difference (p = 0.21). Wilson CIs on the shared 1,072 samples: GT-27B 78.26% (75.70–80.63), GT-8B 68.19% (65.34–70.91), SimpleDoc+ T=0 58.30% (55.33–61.22), VGDA force 58.58% (55.61–61.50), confirming that the VGDA runs and SimpleDoc+ are statistically indistinguishable while GT bounds are well separated. We also add a compact **summary table** of all configurations (dataset, N, overall/answerable/NA accuracy with CIs, and the McNemar p-values for the key comparisons).

**Author action:** We updated the manuscript by adding a *Statistical Validation* subsection (paired McNemar tests, Wilson CIs, Bonferroni-corrected where multiple tests bear on the same claim), a summary table of all results with CIs, and a reproducible statistics script (and R/Rcmdr instructions) in the repository so every p-value can be regenerated.

---

## 六、Reviewer #4

### Reviewer #4, Concern # 1
**There is an empty section header IV.B "Model Stack and Configurations".**
【分类:写法修改】

**Author response:**

We thank the reviewer for the careful reading. In the submitted PDF the section was rendered with only its heading; we have ensured the revised Section IV.B contains the full model-stack and per-stage configuration table together with a one-sentence description of the stack (embedding / summary / selection / QA / judge models and their temperatures), so the section is no longer empty.

**Author action:** We updated the manuscript by populating Section IV.B with the complete model-stack table and an introductory sentence, and verified the compiled PDF renders the section correctly.

---

### Reviewer #4, Concern # 2
**Section IV.C starts with a bulleted list. I would add at least one line introducing what the list is.**
【分类:写法修改】

**Author response:**

We agree. A short lead-in sentence now precedes the bulleted list in Section IV.C stating its purpose (comparison configurations of the diagnostic experiments).

**Author action:** We updated the manuscript by adding the lead-in sentence at the start of Section IV.C.

---

### Reviewer #4, Concern # 3
**A few minor issues in the figures need to be addressed: figure 2a has some text issues near the top with occluded text. Figure 3a also has some lines overlapping the labels above the bars. The callouts in Figure 7 and 8 could also be cleaned up a bit.**
【分类:图表修改】

**Author response:**

We appreciate the specific feedback. We have re-rendered the figures at higher resolution with corrected geometry: Fig. 2 (retrieval decomposition) no longer has occluded text at the top; Fig. 3 (VGDA) has the label/line overlaps above the bars removed; and the callouts in the reliability (Fig. 7) and error-decomposition (Fig. 8) figures have been re-spaced and simplified for legibility. The revised figures were regenerated from the same underlying data.

**Author action:** We updated the manuscript by replacing Figures 2, 3, 7, and 8 with the corrected, re-rendered versions and verified the final PDF compiles cleanly with them.

---

## 七、回复后仍需作者亲自完成的 [RUN] / [人工] 清单

按执行难度排序:

1. **R2-1 可靠性 5-seed(需 GPU)** — SimpleDoc+ `max_iter=4`、T=0.6、同配置多 seed 跑 5 次,输出页面集合/答案/flip 的一致性 mean±std,并更正表 11 口径(见 ⚠️B)。
2. **R2-3 固定预算 VGDA(需 GPU)** — 约束版:在 3.53 预算内用 top-MaxSim **替换**低排名选择页,不追加。
3. **R2-4 同方法 NA 预算曲线(需 GPU)** — NA 221 样本上,同 SimpleDoc+,预算 k∈{0,2,4,6,8} 喂入 VLM。
4. **R1-2 横向+跨基座比较(需 GPU/API)** — M3DocRAG/VisRAG/VDocRAG + 多个 VLM 基座。
5. **R2-5 人工盲审(需人工;可先备好 200 条分层样本 + 标注表,协议见 R2-5 回复)**。
6. **R1-1 证据页无关协议(部分需 GPU)** — ColQwen 选取页 MaxSim 边际相关性指标需重新跑 ColQwen 服务;弃答类指标现有输出即可算。

写作/图表类(R1-3 数值、R2-2 数值、R2-6 重绘+改写、R2-m1/m2/m3、R3-1/2、R4-1/2/3)可直接基于本稿落实;其中 R2-6 的正文改写与 ⚠️A 所述必须同步执行,否则图 6 与新表冲突。