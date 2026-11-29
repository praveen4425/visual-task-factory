# Visual Task Factory

Synthetic bilingual (**Hindi + English**) benefit application form benchmark for evaluating multimodal AI models under realistic phone-scan degradations, with **100% code-computed ground truth** and **severity-weighted scoring**.

---

## Overview

If a multimodal assistant misreads one income digit, date, or ticked verification checkbox on a government scholarship or welfare form, an applicant's submission can be rejected. Standard OCR or clean-document benchmarks often hide these failures behind clean PDFs or unweighted scores.

**Visual Task Factory** addresses this through an end-to-end deterministic pipeline:
1. **Generate** seeded fictional bilingual (Hindi + English) application forms across **3 distinct form layouts** with seed-shuffled field ordering and exact bounding boxes (`generator/`).
2. **Degrade** images across **4 reproducible phone-scan levels** (`Level 0` clean through `Level 3` low light, paper fold crease, sensor noise, and heavy JPEG compression).
3. **Compute** **9 question types** and exact ground-truth answers purely in Python code from form data and bounding-box geometry (never using an AI to generate ground truth).
4. **Evaluate & Validate** vision models (`--batch`, `--thinking minimal`), run a **blind no-image shortcut check**, run **ground-truth mutation checks**, and produce markdown + chart reports (`evaluate/`).

---

## Quick Start

### 1. Run with Docker

> **Docker Status:** Docker: tested via GitHub Actions workflow on Linux (`.github/workflows/docker.yml`), not tested on local Docker Desktop.

Build the image:
```bash
docker build -t visual-task-factory .
```

Run the default offline demo pipeline (`12` forms, mock provider) and write outputs to `./out`:
```powershell
# Windows (PowerShell / CMD)
docker run --rm -v "%cd%\out:/app/out" visual-task-factory
```
```bash
# Linux / macOS
docker run --rm -v "$(pwd)/out:/app/out" visual-task-factory
```

Run with a real Gemini API key passed **only** as an environment variable (never stored inside images or files):
```bash
docker run --rm -e GEMINI_API_KEY="YOUR_KEY" -v "$(pwd)/out:/app/out" visual-task-factory \
  python main.py --n 12 --evaluate --provider gemini --model gemini-3.5-flash-lite
```

### 2. Run Locally (Without Docker)

Requires Python 3.10+.
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate

pip install -r requirements.txt
python main.py --n 12 --evaluate --provider mock
```

---

## All CLI Commands

| Task | Command |
| :--- | :--- |
| **Generate forms + run mock evaluation + report** | `python main.py --n 12 --evaluate --provider mock` |
| **Scale generation to 500+ forms** | `python main.py --n 500 --out samples` |
| **Generate + evaluate + blind shortcut check** | `python main.py --n 12 --evaluate --shortcut-check --provider mock` |
| **Diagnose Gemini single-request latency** | `python evaluate/speed_test.py --thinking minimal` |
| **Run batched Gemini evaluation** (`9` Qs/image in 1 call) | `python evaluate/run_models.py --provider gemini --model gemini-3.5-flash-lite --samples samples.json --limit 60 --batch --thinking minimal --delay 2 --out results` |
| **Score raw model responses** | `python evaluate/score.py --raw results/gemini_gemini-3.5-flash-lite_raw.json` |
| **Run blind (no-image) shortcut check** | `python evaluate/shortcut_check.py --provider gemini --model gemini-3.5-flash-lite --samples samples.json --limit 60 --batch --thinking minimal --out results` |
| **Run scorer mutation check** | `python evaluate/mutation_check.py --samples samples.json --out results` |
| **Regenerate `report.md` and chart** | `python evaluate/report.py --out results` |
| **Run unit & normalizer tests** | `python test_normalizers.py` |

> Batch mode (`--batch --thinking minimal`) caches per image (`provider + model + image + "batch"`) only on valid parsed responses and stops cleanly on HTTP `429` so interrupted runs can resume with zero duplicate API calls.

---

## Real Results Summary

> **REAL DATA: `gemini-3.5-flash-lite`, batched mode (all 9 questions of a form in one request), `--thinking minimal`, 60 forms, 540 questions**

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Plain Accuracy** | **98.89%** (`534 / 540`) | `6` total errors across `60` forms |
| **Weighted Accuracy** | **99.42%** | `WeightedAccuracy = 1 - sum(w_i * e_i) / sum(w_i)` (`3x` critical, `1x` minor) |
| **Critical Accuracy (`3x`)** | **99.76%** (`419 / 420`) | `1` critical error (`signature` false positive on `sample_003.png`) |
| **Minor Accuracy (`1x`)** | **95.83%** (`115 / 120`) | `5` minor errors (all `field_location` label variants) |
| **Level 0 (Clean) vs Level 3 (Heavy Scan)** | **98.52%** vs **99.26%** (plain) | Weighted: **99.42%** vs **99.71%** (`133/135` vs `134/135`) |
| **Strongest Question Types** | **100.00%** (`60/60`) | `checkbox`, `income`, `category`, `date`, `consistency`, `income_band`, `checkbox_count` |
| **Weakest Question Type** | **91.67%** (`55/60`) | `field_location` (`Application Date` vs `Date of Application`, `Designated Bank` vs `Bank Name`) |
| **Blind / No-Image Shortcut Check** | **VALID** (`60/60` forms) | `14.4%` blind vs `98.9%` vision (**+84.5%** visual lift, `0` types flagged) |
| **Mutation Check (`samples.json`, 120 forms)** | **Passed** (`100%` caught) | `4` critical mutations `-13.04 pp` weighted drop vs `-4.35 pp` minor drop |

### Model Provider Status

- **Gemini (`gemini-3.5-flash-lite`)**: **Tested (Real)** on `60` forms (`540` questions), batched mode.
- **OpenAI & Anthropic**: **Supported (Not Evaluated)** — provider integrations exist in `evaluate/models.py`, not run in this evaluation.
- **Mock (`mock-multimodal-v1`)**: **Offline Testing Only** — stored separately (`results/mock_report.md`, `results/mock_mock-multimodal-v1_*`) and never mixed into real result tables.

---

## Folder Structure

```text
visual-task-factory/
├── main.py                              # End-to-end CLI entrypoint
├── requirements.txt                     # Pinned Python dependencies
├── Dockerfile                           # python:3.11-slim container definition
├── .dockerignore
├── .github/workflows/docker.yml         # Linux Docker CI check on push to main
├── TECHNICAL_EXPLANATION.md             # Architecture, validity, and design decisions
├── test_normalizers.py                  # Unit tests (normalizers, scorer, batch, mutation)
├── samples.json                         # Generated 120-sample metadata manifest
├── assets/
│   └── fonts/                           # Bundled Noto Sans & Noto Sans Devanagari (OFL.txt)
├── generator/
│   ├── data.py                          # Seeded fictional applicant data & field ordering
│   ├── render.py                        # 3 bilingual form layouts via HarfBuzz/FreeType + Pillow
│   ├── degrade.py                       # 4 levels of synthetic phone-scan degradation
│   └── questions.py                     # 9 deterministic code-computed QA pairs per form
├── evaluate/
│   ├── models.py                        # Unified provider API (Gemini, OpenAI, Anthropic, Mock)
│   ├── run_models.py                    # Single & batched runner with caching and 429 handling
│   ├── score.py                         # Answer normalizers and severity-weighted scorer
│   ├── shortcut_check.py                # Blind (no-image) shortcut & language-prior check
│   ├── mutation_check.py                # Scorer sensitivity & ground-truth mutation verification
│   ├── speed_test.py                    # Per-model Gemini single-request latency probe
│   └── report.py                        # Generates results/report.md and degradation chart
└── results/
    ├── report.md                        # Real Gemini evaluation report
    ├── accuracy_by_degradation.png      # Real degradation & breakdown chart
    ├── mutation_check.md                # Ground-truth mutation verification report
    ├── shortcut_validity.json           # Real 60-form blind shortcut check metrics
    ├── gemini_gemini-3.5-flash-lite_raw.json
    ├── gemini_gemini-3.5-flash-lite_meta.json
    ├── gemini_gemini-3.5-flash-lite_scores.json
    ├── mock_report.md                   # Isolated mock baseline report
    ├── mock_mock-multimodal-v1_raw.json
    └── mock_mock-multimodal-v1_scores.json
```

---

## Limitations & Declared AI Tools

- **Small sample size & single model:** Real evaluation covers **60 forms (540 questions)** on **one model (`gemini-3.5-flash-lite`)**; with `15` forms per degradation level, single-question variance strongly shifts level percentages. Re-running generation with `--n 500` scales dataset size immediately when API quota permits.
- **Synthetic scans:** Images model phone-capture artifacts programmatically (`blur`, `rotation`, `shadow`, `fold line`, `JPEG compression`, `noise`) rather than physical camera captures; real smartphone scans should be added as an external validation set before production deployment.
- **Bilingual label ambiguity in `field_location`:** All 5 minor `field_location` misses reflected real alternate bilingual labels printed in specific layouts (`Date of Application` vs `Application Date`, `Bank Name` vs `Designated Bank`).
- **Declared AI tools:** Code generation and refactoring assistance used Google **Antigravity** and **Gemini**; all benchmark ground truth is deterministic Python code (no LLM-generated labels).
