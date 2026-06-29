# SimpleDoc Error Analysis Report

**Date:** 2026-06-11  
**Dataset:** MMLongBench (1073 samples, 221 Not-Answerable in GT)  
**Models:** Qwen3-VL-8B-Instruct (VLM) | DeepSeek-Chat (Evaluation) | ColQwen2.5-v0.2 (Embedding)  

## 1. Overview: Accuracy per Method

| Experiment | Samples | Correct | Wrong | Accuracy | vs GT Pages |
|---|---|---|---|---|---|
| GT Pages (66.08%) | 1073 | 709 | 364 | 66.08% `█████████████░░░░░░░` | --- |
| SimpleDoc+ (59.93%) | 1073 | 643 | 430 | 59.93% `███████████░░░░░░░░░` | -6.15pp |
| Feedback Loop (57.60%) | 1073 | 618 | 455 | 57.60% `███████████░░░░░░░░░` | -8.48pp |
| SimpleDoc Orig (57.04%) | 1073 | 612 | 461 | 57.04% `███████████░░░░░░░░░` | -9.04pp |

**Key metrics:**
- **Retrieval gap** (GT Pages -> SD+): 6.15pp -- questions where better retrieval could help
- **Retry boost** (SD Orig -> SD+): +2.89pp -- improvement from retry logic
- **FB delta** (SD Orig -> FB): +0.56pp -- Feedback Loop vs baseline
- **Hard questions** (GT Pages also fails): 364 (33.9%) -- likely VLM capability limits

## 1.1 Accuracy by Domain

| Domain | GT Pages | SimpleDoc+ | Feedback Loop | SimpleDoc Orig |
|---|---|---|---|---|
| Academic paper | 63.3% (126/199) | 53.8% (107/199) | 51.3% (102/199) | 51.8% (103/199) |
| Administration/Industry file | 75.3% (61/81) | 61.7% (50/81) | 60.5% (49/81) | 66.7% (54/81) |
| Brochure | 68.0% (68/100) | 52.0% (52/100) | 54.0% (54/100) | 53.0% (53/100) |
| Financial report | 57.3% (67/117) | 54.7% (64/117) | 50.4% (59/117) | 49.6% (58/117) |
| Guidebook | 64.4% (94/146) | 60.3% (88/146) | 61.6% (90/146) | 58.9% (86/146) |
| Research report / Introduction | 63.0% (184/292) | 64.0% (187/292) | 58.9% (172/292) | 57.9% (169/292) |
| Tutorial/Workshop | 79.0% (109/138) | 68.8% (95/138) | 66.7% (92/138) | 64.5% (89/138) |

## 2. Per-Method Error Category Breakdown

### 2.1 GT Pages (66.08%)
**Wrong samples:** 364 / 1073 (33.9%)
**Avg evidence pages in wrong samples:** 2.1

| Category | Count | % of Wrong | % of Total | Description |
|----------|-------|-----------|-----------|-------------|
| RETRIEVAL_FAILURE | 0 | 0.0% `░░░░░░░░░░░░░░░` | 0.0% | GT Pages got this right, so VLM CAN answer; failure is due to wrong/missing pages |
| VLM_HALLUCINATION | 251 | 69.0% `██████████░░░░░` | 23.4% | GT Pages also failed; VLM cannot answer correctly even with perfect retrieval |
| NOT_ANSWERABLE_MISS | 7 | 1.9% `░░░░░░░░░░░░░░░` | 0.7% | GT says 'Not answerable' but model gave a concrete answer (false positive) |
| NOT_ANSWERABLE_FALSE_NEG | 50 | 13.7% `██░░░░░░░░░░░░░` | 4.7% | GT has a concrete answer but model claimed 'not answerable' (false negative) |
| NEAR_MISS | 54 | 14.8% `██░░░░░░░░░░░░░` | 5.0% | Answer is semantically close but didn't match evaluation criteria exactly |
| EMPTY/ERROR | 2 | 0.5% `░░░░░░░░░░░░░░░` | 0.2% | Model returned empty response or errored during generation |

**Error distribution (text chart):**
```
  VLM_HALLUCINATION               251 ( 69.0%) ==================================
  NOT_ANSWERABLE_MISS               7 (  1.9%) =
  NOT_ANSWERABLE_FALSE_NEG         50 ( 13.7%) ======
  NEAR_MISS                        54 ( 14.8%) =======
  EMPTY/ERROR                       2 (  0.5%) =
```

### 2.2 SimpleDoc+ (59.93%)
**Wrong samples:** 430 / 1073 (40.1%)
**Avg evidence pages in wrong samples:** 2.1

| Category | Count | % of Wrong | % of Total | Description |
|----------|-------|-----------|-----------|-------------|
| RETRIEVAL_FAILURE | 88 | 20.5% `███░░░░░░░░░░░░` | 8.2% | GT Pages got this right, so VLM CAN answer; failure is due to wrong/missing pages |
| VLM_HALLUCINATION | 177 | 41.2% `██████░░░░░░░░░` | 16.5% | GT Pages also failed; VLM cannot answer correctly even with perfect retrieval |
| NOT_ANSWERABLE_MISS | 62 | 14.4% `██░░░░░░░░░░░░░` | 5.8% | GT says 'Not answerable' but model gave a concrete answer (false positive) |
| NOT_ANSWERABLE_FALSE_NEG | 43 | 10.0% `█░░░░░░░░░░░░░░` | 4.0% | GT has a concrete answer but model claimed 'not answerable' (false negative) |
| NEAR_MISS | 59 | 13.7% `██░░░░░░░░░░░░░` | 5.5% | Answer is semantically close but didn't match evaluation criteria exactly |
| EMPTY/ERROR | 1 | 0.2% `░░░░░░░░░░░░░░░` | 0.1% | Model returned empty response or errored during generation |

**Error distribution (text chart):**
```
  RETRIEVAL_FAILURE                88 ( 20.5%) ==========
  VLM_HALLUCINATION               177 ( 41.2%) ====================
  NOT_ANSWERABLE_MISS              62 ( 14.4%) =======
  NOT_ANSWERABLE_FALSE_NEG         43 ( 10.0%) =====
  NEAR_MISS                        59 ( 13.7%) ======
  EMPTY/ERROR                       1 (  0.2%) =
```

### 2.3 Feedback Loop (57.60%)
**Wrong samples:** 455 / 1073 (42.4%)
**Avg evidence pages in wrong samples:** 2.0

| Category | Count | % of Wrong | % of Total | Description |
|----------|-------|-----------|-----------|-------------|
| RETRIEVAL_FAILURE | 91 | 20.0% `███░░░░░░░░░░░░` | 8.5% | GT Pages got this right, so VLM CAN answer; failure is due to wrong/missing pages |
| VLM_HALLUCINATION | 194 | 42.6% `██████░░░░░░░░░` | 18.1% | GT Pages also failed; VLM cannot answer correctly even with perfect retrieval |
| NOT_ANSWERABLE_MISS | 59 | 13.0% `█░░░░░░░░░░░░░░` | 5.5% | GT says 'Not answerable' but model gave a concrete answer (false positive) |
| NOT_ANSWERABLE_FALSE_NEG | 19 | 4.2% `░░░░░░░░░░░░░░░` | 1.8% | GT has a concrete answer but model claimed 'not answerable' (false negative) |
| NEAR_MISS | 92 | 20.2% `███░░░░░░░░░░░░` | 8.6% | Answer is semantically close but didn't match evaluation criteria exactly |
| EMPTY/ERROR | 0 | 0.0% `░░░░░░░░░░░░░░░` | 0.0% | Model returned empty response or errored during generation |

**Error distribution (text chart):**
```
  RETRIEVAL_FAILURE                91 ( 20.0%) ==========
  VLM_HALLUCINATION               194 ( 42.6%) =====================
  NOT_ANSWERABLE_MISS              59 ( 13.0%) ======
  NOT_ANSWERABLE_FALSE_NEG         19 (  4.2%) ==
  NEAR_MISS                        92 ( 20.2%) ==========
```

### 2.4 SimpleDoc Orig (57.04%)
**Wrong samples:** 461 / 1073 (43.0%)
**Avg evidence pages in wrong samples:** 2.0

| Category | Count | % of Wrong | % of Total | Description |
|----------|-------|-----------|-----------|-------------|
| RETRIEVAL_FAILURE | 97 | 21.0% `███░░░░░░░░░░░░` | 9.0% | GT Pages got this right, so VLM CAN answer; failure is due to wrong/missing pages |
| VLM_HALLUCINATION | 185 | 40.1% `██████░░░░░░░░░` | 17.2% | GT Pages also failed; VLM cannot answer correctly even with perfect retrieval |
| NOT_ANSWERABLE_MISS | 66 | 14.3% `██░░░░░░░░░░░░░` | 6.2% | GT says 'Not answerable' but model gave a concrete answer (false positive) |
| NOT_ANSWERABLE_FALSE_NEG | 48 | 10.4% `█░░░░░░░░░░░░░░` | 4.5% | GT has a concrete answer but model claimed 'not answerable' (false negative) |
| NEAR_MISS | 65 | 14.1% `██░░░░░░░░░░░░░` | 6.1% | Answer is semantically close but didn't match evaluation criteria exactly |
| EMPTY/ERROR | 0 | 0.0% `░░░░░░░░░░░░░░░` | 0.0% | Model returned empty response or errored during generation |

**Error distribution (text chart):**
```
  RETRIEVAL_FAILURE                97 ( 21.0%) ==========
  VLM_HALLUCINATION               185 ( 40.1%) ====================
  NOT_ANSWERABLE_MISS              66 ( 14.3%) =======
  NOT_ANSWERABLE_FALSE_NEG         48 ( 10.4%) =====
  NEAR_MISS                        65 ( 14.1%) =======
```

## 2.1 'Not Answerable' (NA) Analysis

| Method | NA in GT | NA correctly identified | NA missed (gave answer) | False negatives (said NA wrongly) | NA precision |
|---|---|---|---|---|---|
| GT Pages (66.08%) | 221 | 214 (96.8%) | 7 (3.2% recall loss) | 50 | 81.1% |
| SimpleDoc+ (59.93%) | 221 | 159 (71.9%) | 62 (28.1% recall loss) | 43 | 78.7% |
| Feedback Loop (57.60%) | 222 | 163 (73.4%) | 58 (26.1% recall loss) | 19 | 89.6% |
| SimpleDoc Orig (57.04%) | 221 | 155 (70.1%) | 66 (29.9% recall loss) | 48 | 76.4% |

## 3. Cross-Experiment Comparison: Interesting Wrong Cases

The table below shows questions where methods produced different results.  
**Abbreviations:** GT=GT Pages, SD+=SimpleDoc+, FB=Feedback Loop, SDO=SimpleDoc Original.  
**Score legend:** 1=correct, 0=wrong.  

**Showing 35 diverse cases across 5 error patterns.**

| # | Pattern | GT | SD+ | FB | SDO | Question (truncated) | GT Answer (trunc.) | Ground Truth |
|---|---------|-----|-----|-----|-----|----------------------|-------------------|--------------|
| 1 | Retrieval Gap | 1 | 0 | 1 | 0 | What structures are shown as examples of prefabricated formwork? | The structures shown as examples of prefabricated formw | ['A large wall formwork system', 'A staircase formwork' |
| 2 | Retrieval Gap | 1 | 0 | 0 | 0 | How many exmaples are shown to support the importance of seeing the whole picture?   | Three examples are shown to support the importance of s | 3 |
| 3 | Retrieval Gap | 1 | 0 | 1 | 1 | Which animal did the detector ultimately recognize the person as? | The detector ultimately recognized the person as a dog. | Dog |
| 4 | Retrieval Gap | 1 | 0 | 0 | 1 | How many times does "HIT" appear in slide? | The word "HIT" appears 3 times in the slides. It appear | 3 |
| 5 | Retrieval Gap | 1 | 1 | 1 | 0 | In the "Error Analysis of Step-Back Prompting", what is the sum of the baseline wrong percentag | The sum of the baseline wrong percentages in TimeQA and | 60.4% |
| 6 | Retrieval Gap | 1 | 0 | 0 | 0 | Which colleges/schools/institutes from NTU use year 3 students as cover page student model? | The colleges/schools/institutes from NTU that use Year  | ['College of Engineering', 'Nanyang Business School', ' |
| 7 | Retrieval Gap | 1 | 0 | 1 | 0 | How many different Chinese characters are shown in slide? | Three different Chinese characters are shown in the sli | 3 |
| 8 | Retrieval Gap | 1 | 1 | 0 | 1 | How many lines are highlighted in yellow on the first page? Give me an integer. | There are 2 lines highlighted in yellow on the first pa | 2 |
| 9 | Retrieval Gap | 1 | 0 | 0 | 0 | What is the difference in total volume between the rank 1 and rank 17 top albums? | The document does not contain the information needed to | Not answerable |
| 10 | All Failed (Hard) | 0 | 0 | 0 | 0 | How many people appear on pages three and four? | There are 7 people appearing on pages three and four. T | 6 |
| 11 | All Failed (Hard) | 0 | 0 | 0 | 0 | what channel  is the majority of ADBE product sold by in FY2015? | ["What were the sales channel breakdown percentages for | a software subscription model |
| 12 | All Failed (Hard) | 0 | 0 | 0 | 0 | List all the countries/regions mentioned in the "Regulatory Compliance Information" part of thi | The countries/regions mentioned in the "Regulatory Comp | ['Canada', 'Europe', 'Korea', 'Singapore', 'Taiwan', 'C |
| 13 | All Failed (Hard) | 0 | 0 | 0 | 0 | In the year when 58% of people thought it was too early to tell if Trump was a successful presi | ["What was the percentage of people who believed that D | 49% |
| 14 | All Failed (Hard) | 0 | 0 | 0 | 0 | If I drop the green module shown in Figure 6,  what is the absolute percentage drop on 100-shot | The document does not contain the information needed to | 0.5% |
| 15 | All Failed (Hard) | 0 | 0 | 0 | 0 | When was the last serious shock recorded in the table? The answer needs to be accurate to the y | ['Find the table published by Mr. Chas. L. Cummings tha | 1884 April 5, 10 45 a.m. |
| 16 | Unique Success | 0 | 1 | 0 | 0 | In figure 3, how many distinct icons are used? | In Figure 3, there are 17 distinct icons used. This cou | 9 |
| 17 | Unique Success | 0 | 1 | 0 | 0 | In how many hours Airbus incorporated a pop-up notification acknowledging the incident? | Airbus incorporated a pop-up notification acknowledging | 3 |
| 18 | Unique Success | 0 | 1 | 0 | 0 | Among the 26 Exhibits from P-1 to P-26, which Exhibits are not mentioned in the document? The a | ["P-1","P-2","P-3","P-4","P-5","P-6","P-7","P-8","P-9", | ['P-15', 'P-16', 'P-17', 'P-18'] |
| 19 | Unique Success | 0 | 0 | 0 | 1 | According to the figure, what is the first step of cold start? | According to the figure and accompanying text, the firs | Prompt |
| 20 | Unique Success | 0 | 1 | 0 | 0 | How many colors are in the slide 14? | There are 4 colors in Slide 14. This is determined by e | 6 |
| 21 | Unique Success | 0 | 0 | 1 | 0 | How many figures are presented in the infrastructure section? | There are 6 figures presented in the infrastructure sec | 8 |
| 22 | SD+ beats FB | 0 | 1 | 0 | 1 | How many figures are there in the Appendix in the paper? Please write down the answer into int  | The document does not contain the information needed to | 10 |
| 23 | SD+ beats FB | 0 | 1 | 0 | 1 | What percentage of the party that holds the highest total percentage of good policy ideas and h | ['What percentage of Democrats and Democratic leaners r | 21% |
| 24 | SD+ beats FB | 0 | 1 | 0 | 1 | Under the pro mode to shoot, what is the function of the icon on right hand side of the icon th | ['What is the function of the icon located to the right | set white balance |
| 25 | SD+ beats FB | 0 | 1 | 0 | 1 | Which year this document was most likely published? | The document does not contain the information needed to | 2007 |
| 26 | SD+ beats FB | 0 | 1 | 0 | 1 | what is the percentage change of  return for allowance from 2016 to  2017? Round your answer to | The percentage change of return for allowance from 2016 | 60.3% |
| 27 | SD+ beats FB | 0 | 1 | 0 | 1 | WHAT IS ITC LIMITED LOGO COLOR? | The document does not contain the information needed to | Blue |
| 28 | FB beats SD+ | 0 | 0 | 1 | 1 | To built-in install for the integrated diswasher model,  how many mm should the diswasher leave | For the integrated dishwasher model, the space between  | 100 |
| 29 | FB beats SD+ | 0 | 0 | 1 | 1 | Where is the complainant from? Your answer should be formatted as "[City], [State]" | ['Find pages that mention "complainant" or "plaintiff"  | Las Vegas, Nevada |
| 30 | FB beats SD+ | 0 | 0 | 1 | 1 | Among people in STEM jobs,  what is the type of STEP major with the largest gender gap consiste | ["Find pages in the document that discuss the Pew Resea | computer science |
| 31 | FB beats SD+ | 0 | 0 | 1 | 1 | According to this slides, What is the Source of the data for the audience of Google? | ['Retrieve pages that discuss Google\'s audience data s | Not answerable |
| 32 | FB beats SD+ | 0 | 0 | 1 | 1 | Who are the non-executive and independent directors of GODFREY PHILLIPS INDIA LIMITED? Enumerat | The non-executive and independent directors of GODFREY  | ['Mr.R.A.Shah', 'Mr.Lalit Bhasin', 'Mr.Anup N.Kothari', |
| 33 | FB beats SD+ | 0 | 0 | 1 | 1 | From 2009 to 2013, as for the adviser's organic growth rate,  how many years are higher than 20 | Based on the chart, the adviser's organic growth rate w | 1 |
| 34 | FB beats SD+ | 0 | 0 | 1 | 1 | Excepted for the public holidays, when is the counter closed on Tuesday according to the provid | According to the provided operating hours, the counter  | 5:00pm |
| 35 | FB beats SD+ | 0 | 0 | 1 | 1 | what is the color of the stamp in the 6th page? | The color of the stamp (interpreted as the figure) on t | Not answerable |

## 3.1 Error Pattern Frequencies

- **Retrieval Gap**: 270 cases total (9 shown in table)
- **All Failed (Hard)**: 217 cases total (6 shown in table)
- **Unique Success**: 56 cases total (6 shown in table)
- **SD+ beats FB**: 12 cases total (6 shown in table)
- **FB beats SD+**: 8 cases total (8 shown in table)

## 4. Accuracy by Evidence Page Count

How does the number of evidence pages affect accuracy?

### GT Pages (66.08%)

| Evidence Pages | Total Samples | Correct | Accuracy |
|----------------|---------------|---------|----------|
| 0 | 228 | 213 | 93.4% `██████████████░` |
| 1 | 489 | 325 | 66.5% `█████████░░░░░░` |
| 2 | 245 | 124 | 50.6% `███████░░░░░░░░` |
| 3 | 40 | 20 | 50.0% `███████░░░░░░░░` |
| 4 | 21 | 9 | 42.9% `██████░░░░░░░░░` |
| 5 | 14 | 6 | 42.9% `██████░░░░░░░░░` |
| 6 | 12 | 4 | 33.3% `████░░░░░░░░░░░` |
| 7 | 5 | 2 | 40.0% `██████░░░░░░░░░` |
| 8 | 5 | 2 | 40.0% `██████░░░░░░░░░` |
| 9 | 2 | 0 | 0.0% `░░░░░░░░░░░░░░░` |
| 10 | 6 | 2 | 33.3% `████░░░░░░░░░░░` |
| 12 | 2 | 0 | 0.0% `░░░░░░░░░░░░░░░` |
| 13 | 2 | 0 | 0.0% `░░░░░░░░░░░░░░░` |
| 15 | 1 | 1 | 100.0% `███████████████` |

### SimpleDoc+ (59.93%)

| Evidence Pages | Total Samples | Correct | Accuracy |
|----------------|---------------|---------|----------|
| 0 | 226 | 163 | 72.1% `██████████░░░░░` |
| 1 | 489 | 333 | 68.1% `██████████░░░░░` |
| 2 | 245 | 117 | 47.8% `███████░░░░░░░░` |
| 3 | 40 | 13 | 32.5% `████░░░░░░░░░░░` |
| 4 | 21 | 6 | 28.6% `████░░░░░░░░░░░` |
| 5 | 14 | 4 | 28.6% `████░░░░░░░░░░░` |
| 6 | 12 | 2 | 16.7% `██░░░░░░░░░░░░░` |
| 7 | 5 | 1 | 20.0% `███░░░░░░░░░░░░` |
| 8 | 5 | 0 | 0.0% `░░░░░░░░░░░░░░░` |
| 9 | 2 | 1 | 50.0% `███████░░░░░░░░` |
| 10 | 6 | 1 | 16.7% `██░░░░░░░░░░░░░` |
| 12 | 2 | 0 | 0.0% `░░░░░░░░░░░░░░░` |
| 13 | 2 | 0 | 0.0% `░░░░░░░░░░░░░░░` |
| 15 | 1 | 1 | 100.0% `███████████████` |
| 21 | 1 | 0 | 0.0% `░░░░░░░░░░░░░░░` |
| 24 | 1 | 0 | 0.0% `░░░░░░░░░░░░░░░` |

### Feedback Loop (57.60%)

| Evidence Pages | Total Samples | Correct | Accuracy |
|----------------|---------------|---------|----------|
| 0 | 226 | 163 | 72.1% `██████████░░░░░` |
| 1 | 489 | 326 | 66.7% `█████████░░░░░░` |
| 2 | 245 | 99 | 40.4% `██████░░░░░░░░░` |
| 3 | 40 | 12 | 30.0% `████░░░░░░░░░░░` |
| 4 | 21 | 8 | 38.1% `█████░░░░░░░░░░` |
| 5 | 14 | 2 | 14.3% `██░░░░░░░░░░░░░` |
| 6 | 12 | 2 | 16.7% `██░░░░░░░░░░░░░` |
| 7 | 5 | 1 | 20.0% `███░░░░░░░░░░░░` |
| 8 | 5 | 1 | 20.0% `███░░░░░░░░░░░░` |
| 9 | 2 | 0 | 0.0% `░░░░░░░░░░░░░░░` |
| 10 | 6 | 1 | 16.7% `██░░░░░░░░░░░░░` |
| 12 | 2 | 1 | 50.0% `███████░░░░░░░░` |
| 13 | 2 | 1 | 50.0% `███████░░░░░░░░` |
| 15 | 1 | 1 | 100.0% `███████████████` |
| 21 | 1 | 0 | 0.0% `░░░░░░░░░░░░░░░` |
| 24 | 1 | 0 | 0.0% `░░░░░░░░░░░░░░░` |

### SimpleDoc Orig (57.04%)

| Evidence Pages | Total Samples | Correct | Accuracy |
|----------------|---------------|---------|----------|
| 0 | 226 | 157 | 69.5% `██████████░░░░░` |
| 1 | 489 | 325 | 66.5% `█████████░░░░░░` |
| 2 | 245 | 103 | 42.0% `██████░░░░░░░░░` |
| 3 | 40 | 12 | 30.0% `████░░░░░░░░░░░` |
| 4 | 21 | 6 | 28.6% `████░░░░░░░░░░░` |
| 5 | 14 | 3 | 21.4% `███░░░░░░░░░░░░` |
| 6 | 12 | 3 | 25.0% `███░░░░░░░░░░░░` |
| 7 | 5 | 0 | 0.0% `░░░░░░░░░░░░░░░` |
| 8 | 5 | 1 | 20.0% `███░░░░░░░░░░░░` |
| 9 | 2 | 1 | 50.0% `███████░░░░░░░░` |
| 10 | 6 | 0 | 0.0% `░░░░░░░░░░░░░░░` |
| 12 | 2 | 0 | 0.0% `░░░░░░░░░░░░░░░` |
| 13 | 2 | 0 | 0.0% `░░░░░░░░░░░░░░░` |
| 15 | 1 | 1 | 100.0% `███████████████` |
| 21 | 1 | 0 | 0.0% `░░░░░░░░░░░░░░░` |
| 24 | 1 | 0 | 0.0% `░░░░░░░░░░░░░░░` |

## 5. Retrieval Failure vs. VLM Hallucination: Detailed Breakdown

This section decomposes errors into two root causes:  
- **Retrieval failures**: GT Pages succeeded on this question, proving the VLM CAN answer it with correct pages. The retrieval pipeline failed to find the right pages.  
- **VLM Hallucination**: GT Pages also failed on this question. Even with perfect retrieval, the VLM cannot correctly answer. This is a VLM capability ceiling.  

### GT Pages (66.08%)

- **Potentially fixable via better retrieval:** 0 (0.0% of errors)
- **VLM capability ceiling (hard cases):** 251 (69.0% of errors)
- **Near misses (eval sensitivity):** 54
- **NA handling errors:** 57

### SimpleDoc+ (59.93%)

- **Potentially fixable via better retrieval:** 88 (20.5% of errors)
- **VLM capability ceiling (hard cases):** 177 (41.2% of errors)
- **Near misses (eval sensitivity):** 59
- **NA handling errors:** 105

### Feedback Loop (57.60%)

- **Potentially fixable via better retrieval:** 91 (20.0% of errors)
- **VLM capability ceiling (hard cases):** 194 (42.6% of errors)
- **Near misses (eval sensitivity):** 92
- **NA handling errors:** 78

### SimpleDoc Orig (57.04%)

- **Potentially fixable via better retrieval:** 97 (21.0% of errors)
- **VLM capability ceiling (hard cases):** 185 (40.1% of errors)
- **Near misses (eval sensitivity):** 65
- **NA handling errors:** 114

## 6. Key Findings and Optimization Opportunities

### 6.1 Where Errors Come From (SimpleDoc+ breakdown)

Of 430 wrong answers from SimpleDoc+:  
1. **VLM Hallucinations: 177 (41.2%)** -- The single largest category. Even with golden evidence pages, the VLM gets these wrong. These are genuinely hard cases requiring better VLM reasoning, larger context windows, or better prompting. Represents the VLM capability ceiling.  
2. **Retrieval failures: 88 (20.5%)** -- The biggest *actionable* category. The VLM CAN answer these correctly (GT Pages proves it), but the retrieval pipeline failed. Improving retrieval quality would directly convert these to correct answers.  
3. **Near misses: 59 (13.7%)** -- Answers contain correct information but fail exact-match evaluation. Could be recovered with answer normalization or fuzzy scoring.  
4. **Not-Answerable misses: 62 (14.4%)** -- Model answers questions when GT says 'Not Answerable'. Needs better uncertainty estimation.  
5. **Not-Answerable false negatives: 43 (10.0%)** -- Model says 'not answerable' when GT has an answer. Premature abstention.  

### 6.2 Retrieval Gap Analysis

- **SimpleDoc+** lost 174 questions that GT Pages answered correctly
- **Feedback Loop** lost 181 questions that GT Pages answered correctly
- **SimpleDoc Original** lost 191 questions that GT Pages answered correctly

This shows the maximum headroom available from perfect retrieval:  
- SimpleDoc+ could theoretically reach up to **66.1%** if all retrieval failures were fixed

### 6.3 Hard Question Analysis

- **364 questions** are hard: GT Pages also fails on them
- These represent the VLM capability ceiling at 66.1%
- All retrieval methods get similar counts wrong on hard questions:
  - SimpleDoc+: 256 hard questions wrong
  - Feedback Loop: 273 hard questions wrong
  - SimpleDoc Original: 269 hard questions wrong

### 6.4 Retry Logic Impact

- SD Orig wrong: 460
- **Recovered by retry logic:** 98 (21.3% recovery rate)
- Still wrong in SD+: 362

### 6.5 Feedback Loop vs SimpleDoc Analysis

- Feedback Loop uniquely correct (SD Orig AND SD+ both wrong): 46
- Feedback Loop uniquely wrong (SD Orig correct): 85
- Net advantage of FB over SD Orig: -39
- FB uses multi-round verification; its small net gain suggests verification doesn't consistently help

### 6.6 Prioritized Improvement Roadmap

| Priority | Area | Potential Gain | Approach |
|----------|------|---------------|----------|
| **P0 (Highest)** | Retrieval Quality | Up to +13.5pp | Better embedding models, hybrid retrieval (BM25 + dense), query expansion, page re-ranking |
| **P1** | VLM Reasoning | Up to +27.2pp | Chain-of-thought prompting, evidence grounding, multi-step verification, larger VLM |
| **P2** | NA Detection | +9.5pp | Explicit 'is this answerable?' pre-check, confidence scoring, abstention threshold |
| **P3** | Answer Calibration | +9.1pp | Answer normalization, fuzzy evaluation, better output formatting |

## 7. Summary

| Metric | Value |
|--------|-------|
| Best retrieval method | SimpleDoc+ at 59.93% |
| Upper bound (GT Pages) | 66.08% |
| Retrieval gap | 6.15pp |
| Hard questions (GT also fails) | 364 (33.9%) |
| Potential retrieval gain | 88 questions (20.5% of errors) |
| VLM ceiling (unfixable w/ current model) | 177 questions (41.2% of errors) |
| Retry logic impact | +2.89pp |
| FB impact vs SD Orig | +0.56pp |
| Dominant error type (GT) | VLM_HALLUCINATION (251, 69.0% of GT errors) |
| Dominant error type (SD+) | VLM_HALLUCINATION (177, 41.2% of errors) + RETRIEVAL_FAILURE (88, 20.5% of errors) |
