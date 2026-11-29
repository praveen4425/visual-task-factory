**REAL DATA: gemini-3.5-flash-lite, batched mode, 60 forms, 540 questions**

# Multimodal Document Comprehension Evaluation Report

Evaluation and benchmarking of vision AI models on synthetic bilingual (Hindi + English) benefit application forms.

## 1. Executive Summary & Model Status

**Primary Evaluated Model**: `gemini_gemini-3.5-flash-lite` *(batched: all questions of a form in one request)*

**Weighted Accuracy Formula**: `WeightedAccuracy = 1 - sum(w_i * e_i) / sum(w_i)` (`w_i = 3` for critical types, `w_i = 1` for minor types, `e_i = 1` if wrong else `0`).

| Model Name | Total Questions | Correct | Errors | Plain Accuracy | Weighted Accuracy (Critical=3x) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **gemini_gemini-3.5-flash-lite** (batched: all questions of a form in one request) | 540 | 534 | 6 | **98.89%** | **99.42%** |

### Model Integration Status

| Provider | Status | Scope / Notes |
| :--- | :--- | :--- |
| **Gemini (`gemini-3.5-flash-lite`)** | **Tested (Real)** | Evaluated on 60 forms (540 questions), batched mode |
| **OpenAI** | **Supported (Not Evaluated)** | Provider integration in `evaluate/models.py`; not evaluated in this run |
| **Anthropic** | **Supported (Not Evaluated)** | Provider integration in `evaluate/models.py`; not evaluated in this run |
| **Mock (`mock-multimodal-v1`)** | **Offline Testing Only** | Separate mock artifacts only; never mixed into real tables |

## Findings (Actual Measured Numbers Only)

> **Sample Size Caveat:** These findings come from **60 forms (540 questions)** evaluated with one model (`gemini-3.5-flash-lite`). Because 60 forms is a small sample (15 forms per degradation level), single-question errors noticeably affect percentages.

- **Scan Level 0 vs. Level 3:** Level 0 (clean) scored **98.52%** plain / **99.42%** weighted (133/135), while Level 3 (heavy scan damage) scored **99.26%** plain / **99.71%** weighted (134/135) — a delta of **+0.74 pp** plain (+0.29 pp weighted).
- **Strongest Question Types:** `checkbox`, `income`, `category`, `date`, `consistency`, `income_band`, `checkbox_count` achieved **100.00%** accuracy.
- **Weakest Question Type:** `field_location` scored **91.67%** (55/60).
- **Plain vs. Weighted Gap:** Weighted accuracy (**99.42%**) differs from plain accuracy (**98.89%**) by **+0.53 pp** because critical items (`3x`) achieved **99.76%** (419/420) vs. **95.83%** on minor items (`1x`).
- **Blind-Check Flags (60/60 forms covered):** Overall blind accuracy **14.4%** vs. vision **98.9%** (visual lift **+84.5%**). Flagged types: None (0 question types flagged as SHORTCUT RISKY or MODERATE).

## 2. Benchmark Validity & Language Prior Check (No-Image Run)

Comparing vision-enabled model accuracy against blind / no-image questioning (forms covered: **60/60**) and random guessing baseline:

- **Overall Blind Accuracy (No Image)**: 14.4%
- **Overall Vision Accuracy**: 98.9%
- **Overall Visual Lift ($\Delta$)**: +84.5%
- **Overall Benchmark Status**: **VALID**

| Question Type | Random Baseline | Blind / No-Image Acc | Vision Acc | Visual Lift ($\Delta$) | Validity Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Signature** | 50.0% | 23.3% | 98.3% | +75.0% | `VALID` |
| **Consistency** | 50.0% | 31.7% | 100.0% | +68.3% | `VALID` |
| **Category** | 25.0% | 21.7% | 100.0% | +78.3% | `VALID` |
| **Income Band** | 33.3% | 28.3% | 100.0% | +71.7% | `VALID` |
| **Field Location** | 16.7% | 11.7% | 91.7% | +80.0% | `VALID` |
| **Checkbox Count** | 20.0% | 6.7% | 100.0% | +93.3% | `VALID` |
| **Checkbox** | 6.2% | 6.7% | 100.0% | +93.3% | `VALID` |
| **Income** | 8.3% | 0.0% | 100.0% | +100.0% | `VALID` |
| **Date** | 0.4% | 0.0% | 100.0% | +100.0% | `VALID` |


## 3. Breakdown by Phone Scan Degradation Level

| Degradation Level | Description | Questions | Correct | Plain Accuracy | Weighted Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Level 0** | Clean original document | 135 | 133 | 98.52% | 99.42% |
| **Level 1** | Slight blur + small rotation | 135 | 134 | 99.26% | 99.71% |
| **Level 2** | Uneven shadow + medium blur + JPEG compression | 135 | 133 | 98.52% | 98.84% |
| **Level 3** | Low light + fold line + sensor noise + heavy compression | 135 | 134 | 99.26% | 99.71% |


## 4. Breakdown by Form Layout Style

| Layout ID | Layout Style | Questions | Correct | Plain Accuracy | Weighted Accuracy |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | Boxed Grid Form (Classical structured blocks) | 180 | 177 | 98.33% | 99.35% |
| **2** | Tabular Ledger Form (Formal ledger register) | 180 | 179 | 99.44% | 99.78% |
| **3** | Modern Two-Column Card Form (Split panels & cards) | 180 | 178 | 98.89% | 99.13% |


## 5. Breakdown by Question Type (9 Types)

| Question Type | Nature / Reasoning | Severity | Total Questions | Correct | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Checkbox** | Ticked checkbox identification | Critical (3x) | 60 | 60 | **100.00%** |
| **Income** | Numeric annual income extraction | Critical (3x) | 60 | 60 | **100.00%** |
| **Signature** | Applicant signature presence detection | Critical (3x) | 60 | 59 | **98.33%** |
| **Category** | Social category classification | Minor (1x) | 60 | 60 | **100.00%** |
| **Date** | Application date extraction | Critical (3x) | 60 | 60 | **100.00%** |
| **Consistency** | Applicant vs Account holder matching | Critical (3x) | 60 | 60 | **100.00%** |
| **Income Band** | Income threshold bracket reasoning | Critical (3x) | 60 | 60 | **100.00%** |
| **Checkbox Count** | Count of ticked verification boxes | Critical (3x) | 60 | 60 | **100.00%** |
| **Field Location** | Nearest field directly below Applicant Name | Minor (1x) | 60 | 55 | **91.67%** |


## 6. Breakdown by Error Severity

| Severity Level | Weight | Total Items | Correct | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **Critical** | 3x weight | 420 | 419 | **99.76%** |
| **Minor** | 1x weight | 120 | 115 | **95.83%** |


## 7. Error Gallery (Costliest Errors, up to 8)

| # | Sample ID | Image File | Question | Severity | Expected | Model Answer |
| :---: | :---: | :--- | :--- | :---: | :--- | :--- |
| 1 | 3 | `sample_003.png` | Is the applicant signature present on the form? | critical (3x) | `No` | `yes` |
| 2 | 1 | `sample_001.png` | Which field label appears directly below the Applicant Name field on the form? | minor (1x) | `Date of Application` | `Application Date / आवेदन तिथि:` |
| 3 | 10 | `sample_010.png` | Which field label appears directly below the Applicant Name field on the form? | minor (1x) | `Date of Application` | `Application Date / आवेदन तिथि:` |
| 4 | 12 | `sample_012.png` | Which field label appears directly below the Applicant Name field on the form? | minor (1x) | `Bank Name` | `Designated Bank / अधिकृत बैंक` |
| 5 | 23 | `sample_023.png` | Which field label appears directly below the Applicant Name field on the form? | minor (1x) | `Bank Name` | `Designated Bank / बैंक का नाम` |
| 6 | 25 | `sample_025.png` | Which field label appears directly below the Applicant Name field on the form? | minor (1x) | `Date of Application` | `Application Date` |

---

Report automatically generated by `evaluate/report.py`.
