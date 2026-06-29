# MEGR (Missing-Evidence Guided Retrieval) Experiment Report

*Auto-generated comparison report — 100 samples*

## 1. Metric Comparison

| Method | Accuracy | EM | Evaluated | Correct |
|--------|----------|-----|-----------|---------|
| MEGR | 59.00% | 59.00% | 100 | 59 |
| Feedback Loop | 64.00% | 64.00% | 100 | 64 |
| SimpleDoc+ | 0.00% | 0.00% | 0 | 0 |
| SimpleDoc | 61.00% | 61.00% | 100 | 61 |

## 2. Retry Statistics

| Method | Total | Loop Triggered | Multi-Round | Retry Success | Success Rate |
|--------|-------|----------------|-------------|---------------|-------------|
| MEGR | 100 | 47 | 41 | 10 | 21.3% |
| Feedback Loop | 100 | 49 | 42 | 10 | 20.4% |

## 3. MEGR Detailed Analysis

### 3.1 MEGR Query Rewrite Examples

**Q:** Among all 12 references in this report, how many are from its own research center?
*Round 2 queries:*
- `Pew Research Center references count`
- `Pew Research Center cited sources`
- `Pew Research Center internal citations`

**Q:** Among all charts in this report, how many compare between the general public with the Latinos/Hispanics? A few small cha
*Round 2 queries:*
- `chart compares general public Latinos/Hispanics`
- `demographic comparison chart general public vs Latinos`
- `public vs Hispanic population chart`

**Q:** According to this report, from 2014 to 2015, one group has the most significant drop of percentage of households claimin
*Round 2 queries:*
- `Whites Hispanics Blacks income drop 2014-2015`
- `household income behind cost living decline 2014-2015`
- `racial group biggest income lag drop 2014-2015`

**Q:** What's the percentage of people who are democrats and voted in the last election compared to the entire population in 20
*Round 2 queries:*
- `2018 democrat voter percentage`
- `democrat voting rate 2018`
- `2018 election turnout democrats`

**Q:** What's the percentage of people who are democrats and voted in the last election compared to the entire population in 20
*Round 2 queries:*
- `2024 democrat voter percentage`
- `democrat voting rate 2024 population`
- `2024 election turnout democrats share`

*... and 36 more rewrite examples*

### 3.2 Retrieval Page Changes

**Q:** What does the map in the report shows?
- R1 pages: [17]
- R2 pages: [17, 1]

**Q:** What are the uses of Indian remote sensing satellite constellation?
- R1 pages: [5, 6, 15]
- R2 pages: [15, 6, 5, 17, 18, 12]

**Q:** How many organisations does this report introduce in detail (at least one paragraph) ?
- R1 pages: [9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
- R2 pages: [9, 10, 12, 13, 14, 15, 16, 11, 17, 18]

**Q:** As of Q3 2015, is vietnam's adoption rate of iOS 7 higher or lower than a global average rate? What is the difference in
- R1 pages: [15, 7]
- R2 pages: [7, 15, 6]

**Q:** From the paper, which temperature gives ChatGPT the highest alignment score?
- R1 pages: [7, 9, 13]
- R2 pages: [7, 9, 13, 20, 21, 6, 5, 4, 3, 2]

*... and 5 more page change examples*

## 4. MEGR Success Cases

**Doc:** `PH_2016.06.08_Economy-Final.pdf`
**Q:** According to the report, how do 5% of the Latinos see economic upward mobility for their children?
**Answer:** According to the report, 5% of Latinos see their children as being "less well off" financially than they themselves are. This is shown in the pie char
**GT:** Less well-off
**Rounds:** 1 (best: R1)

**Doc:** `PH_2016.06.08_Economy-Final.pdf`
**Q:** According to the report, which one is greater in population in the survey? Foreign born Latinos, or the Latinos interviewed by cellphone?
**Answer:** According to the document, the number of Latinos interviewed by cellphone (1,051) is greater than the number of foreign-born Latinos (795).

This conc
**GT:** Latinos interviewed by cellphone
**Rounds:** 1 (best: R1)

**Doc:** `PH_2016.06.08_Economy-Final.pdf`
**Q:** According to this report, among the Hispanics shaped by four current personal financial situation, which situation involves the highest percentage tha
**Answer:** Among Hispanics, the current personal financial situation that involves the highest percentage expecting their future financial situation to get "a lo
**GT:** Poor Financial Condition
**Rounds:** 1 (best: R1)

**Doc:** `Independents-Report.pdf`
**Q:** What's the percentage of people who are democrats and voted in the last election compared to the entire population in 2024?
**Answer:** The document does not contain the information needed to answer this question.
**GT:** Not answerable
**Rounds:** 2 (best: R1)

**Doc:** `Independents-Report.pdf`
**Q:** From this report, among Clinton, G.W.Bush, and Obama, whose support rate by the democrats increased by 5% in his last year of presidency compared to f
**Answer:** The document does not contain the information needed to answer this question.
**GT:** Not answerable
**Rounds:** 2 (best: R1)

## 5. MEGR Failure Cases

**Doc:** `PH_2016.06.08_Economy-Final.pdf`
**Q:** From this report, which subgroup among Hispanics has gained most confidence from 2008 to 2015? 
**Answer:** Based on the provided pages and the document summary, the subgroup among Hispanics that gained the most confidence from 2008 to 2015 is **Hispanics ag
**GT:** Some college or more
**Rounds:** 1 (best: R1)

**Doc:** `PH_2016.06.08_Economy-Final.pdf`
**Q:** Among all 12 references in this report, how many are from its own research center?
**Answer:** Among the 12 references listed in Appendix A, there are 5 that are from the Pew Research Center itself.

This is determined by examining the "Appendix
**GT:** 8
**Rounds:** 2 (best: R1)

**Doc:** `PH_2016.06.08_Economy-Final.pdf`
**Q:** Among all charts in this report, how many compare between the general public with the Latinos/Hispanics? A few small charts sharing the same chart tit
**Answer:** Based on the analysis of the provided pages and the document summary, there are 5 distinct charts that compare the general public with Latinos/Hispani
**GT:** 6
**Rounds:** 2 (best: R1)

**Doc:** `PH_2016.06.08_Economy-Final.pdf`
**Q:** According to this report, from 2014 to 2015, one group has the most significant drop of percentage of households claiming their income was falling beh
**Answer:** The document does not contain information about any group experiencing a significant drop in the percentage of households claiming their income was fa
**GT:** ['White', '10%']
**Rounds:** 2 (best: R1)

**Doc:** `Independents-Report.pdf`
**Q:** What's the percentage of people who are democrats and voted in the last election compared to the entire population in 2018?
**Answer:** The document does not contain the information needed to answer this question.
**GT:** 18.29%
**Rounds:** 2 (best: R1)

## 6. Summary

- **MEGR** accuracy: 59.00%
- vs Feedback Loop: 64.00% (Δ = -5.00%)
- vs SimpleDoc: 61.00% (Δ = -2.00%)
- MEGR retry success rate: 21.3%
- FB retry success rate: 20.4%

### 6.1 Hypothesis Verification

**Hypothesis:** Utilizing missing evidence information to guide retrieval (MEGR) is more effective than the original Feedback Loop.

- **Result:** MEGR (59.00%) underperforms Feedback Loop (64.00%) by 5.00 percentage points — hypothesis **NOT SUPPORTED**.
