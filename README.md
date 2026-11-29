# Visual Task Factory - Synthetic Benefit Form & Evaluation Pipeline

A reusable synthetic data, evaluation, and benchmark validity pipeline that:
1. Generates bilingual (Hindi + English) benefit and scholarship application form images with HarfBuzz script-shaping.
2. Degrades them across 4 severity levels (0 to 3) to simulate real mobile phone camera scans.
3. Produces ground-truth questions and answers derived strictly from code logic (never from an AI model), spanning 9 perceptual and multimodal reasoning tasks.
4. Evaluates multimodal vision models (Mock, Gemini, OpenAI, Anthropic) against ground truth.
5. Scores answers with robust domain normalizers, reporting plain accuracy and severity-weighted accuracy (critical errors weighted 3x).
6. **Day 3 Shortcut & Validity Verification**: Runs blind / no-image questioning against theoretical random baselines to prove visual grounding lift ($\Delta = \text{Accuracy}_{\text{Vision}} - \text{Accuracy}_{\text{Blind}}$).
7. Generates markdown reports (`results/report.md`) and high-resolution grouped bar charts (`results/accuracy_by_degradation.png`).

---

## Folder Structure

```text
D:\visual-task-factory\
├── assets\
│   └── fonts\
│       ├── NotoSansDevanagari-VF.ttf     (OFL License: Devanagari + Latin)
│       ├── NotoSansDevanagari-Bold.ttf   (OFL License)
│       ├── NotoSansDevanagari-Regular.ttf(OFL License)
│       ├── NotoSans-Bold.ttf             (OFL License)
│       ├── NotoSans-Regular.ttf          (OFL License)
│       └── OFL.txt                       (Open Font License text)
├── generator\
│   ├── __init__.py
│   ├── data.py         (Fictional applicant & banking data; ~40% differing account holder)
│   ├── degrade.py      (4-level phone scan degradation module)
│   ├── questions.py    (9 QA types derived deterministically from data dict)
│   └── render.py       (Pillow + FreeType/HarfBuzz bilingual form renderer; 3 layouts)
├── evaluate\
│   ├── __init__.py
│   ├── models.py       (Common model interface: mock, gemini, openai, anthropic; no-image support)
│   ├── run_models.py   (Evaluation runner with caching & retry backoff)
│   ├── score.py        (Normalizers for 9 QA types, plain & severity-weighted scoring)
│   ├── shortcut_check.py (Blind no-image run, random baselines, visual lift validity table)
│   └── report.py       (Markdown report & 9-type Matplotlib degradation chart)
├── samples\            (Generated document images, bbox JSONs, and manifest)
├── results\            (Evaluation raw outputs, cache, scores, validity JSON, report, chart)
├── test_normalizers.py (Unit test suite for normalizers, order permutations, and weighted math)
├── main.py             (CLI entry point for generation, evaluation & shortcut checks)
├── requirements.txt    (Pinned dependencies: Pillow, numpy, uharfbuzz, freetype-py, matplotlib)
├── samples.json        (Master manifest: 120 samples, 1,080 questions)
├── .gitignore          (Excludes venv/, results/cache/, .env, __pycache__/)
└── README.md
```

---

## Requirements & Setup (Windows)

### Prerequisites
- Python 3.10+ (tested on Python 3.11 64-bit)
- Windows PowerShell

### 1. Create and Activate Virtual Environment
```powershell
cd D:\visual-task-factory
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Run Unit Tests
```powershell
python test_normalizers.py
```

---

## Full Command Sequence

### Step 1: Generate Synthetic Document Dataset
Generate 120 synthetic samples (cycles through all 3 layouts and 4 degradation levels, creating 1,080 questions):

```powershell
python main.py --n 120 --out samples
```

### Step 2: Run Multimodal Model Evaluation
Run the mock provider (or real providers if API keys are configured):

```powershell
# Offline Mock Evaluation (80% accuracy baseline)
python evaluate/run_models.py --provider mock --samples samples.json --out results

# Real Multimodal Providers (e.g. Gemini, OpenAI, Anthropic):
# Set environment key (e.g. $env:GEMINI_API_KEY="your-key")
# Single-question mode (9 calls per form):
# python evaluate/run_models.py --provider gemini --model gemini-3.5-flash --samples samples.json --limit 10 --out results

# Batched mode (recommended for free-tier quota — 1 request per form returning JSON):
python evaluate/run_models.py --provider gemini --model gemini-3.5-flash --samples samples.json --limit 10 --batch --delay 8 --out results
```

### Step 3: Score Model Outputs
Normalize answers and compute plain and severity-weighted accuracy:

```powershell
python evaluate/score.py --raw results/mock_mock-multimodal-v1_raw.json
```

### Step 4: Run Benchmark Shortcut & Validity Check
Evaluate language priors and visual necessity using blind / no-image querying:

```powershell
python evaluate/shortcut_check.py --provider mock --samples samples.json --out results
```

### Step 5: Generate Reports & Accuracy Charts
Generate the markdown report and visualization chart:

```powershell
python evaluate/report.py --out results
```

### All-in-One Pipeline Command:
Run generation (120 samples), evaluation, shortcut verification, scoring, and reporting in one command:

```powershell
python main.py --n 120 --evaluate --shortcut-check --provider mock
```

---

## Run with Docker

> Docker: tested on GitHub Actions (Linux) via `.github/workflows/docker.yml` (not tested on local Docker Desktop).

Build the container image from the repository root (`D:\visual-task-factory`):

```powershell
docker build -t visual-task-factory .
```

Run the full default pipeline (`--n 12 --evaluate --provider mock`) and save generated forms, scores, charts, and `report.md` into `out\` on your host:

```powershell
mkdir out
docker run --rm -v "%cd%\out:/app/out" visual-task-factory
```

### Run with a Real API Key (Environment Variable Only)
Pass your key at runtime via `-e GEMINI_API_KEY` (never write keys into `Dockerfile`, `.env` inside the image, or source files):

```powershell
# PowerShell: set key in current session only, then forward it into the container
$env:GEMINI_API_KEY = "<your-api-key>"
docker run --rm -e GEMINI_API_KEY -v "%cd%\out:/app/out" visual-task-factory python main.py --n 12 --evaluate --provider gemini --model gemini-3.5-flash
```

---

## Question Types & Visual Reasoning Tasks

The benchmark evaluates 9 distinct question types across two difficulty tiers:

| Question Type | Tier / Severity | Task Description | Format Expectation |
| :--- | :---: | :--- | :--- |
| **checkbox** | Critical (3x) | Identify which document verification box is ticked | English label text or `None` |
| **income** | Critical (3x) | Extract numeric annual income | Digits only (e.g. `180000`) |
| **signature** | Critical (3x) | Detect presence of handwriting in signature box | `yes` or `no` |
| **category** | Minor (1x) | Classify social category | `General`, `OBC`, `SC`, `ST` |
| **date** | Critical (3x) | Extract application submission date | `YYYY-MM-DD` |
| **consistency** | Critical (3x) | Cross-field reasoning: does applicant name match bank account holder name? | `yes` or `no` |
| **income_band** | Critical (3x) | Multimodal bracket calculation based on stated income | `Below 1 Lakh`, `1 to 2.5 Lakh`, `Above 2.5 Lakh` |
| **checkbox_count** | Critical (3x) | Count total number of ticked boxes across document | Single digit (`0`, `1`, `2`, `3`, `4`) |
| **field_location** | Minor (1x) | Spatial perception: location of applicant signature box | `bottom-left`, `bottom-center`, `bottom-right` |

---

## Benchmark Validity & Shortcut Verification

A reliable multimodal benchmark must prove that models cannot cheat or exploit language priors without viewing the document. `evaluate/shortcut_check.py` establishes:

1. **Theoretical Random Baseline**: Mathematical chance baseline per question type (e.g. 50% for binary questions, 25% for 4 categories, 6.25% for checkbox subsets).
2. **Blind (No-Image) Run**: Sends the identical question and format instructions to the model with `no_image=True` and `image_path=None`.
3. **Visual Lift ($\Delta$)**:
   $$\Delta = \text{Accuracy}_{\text{Vision}} - \text{Accuracy}_{\text{Blind}}$$
4. **Validity Classification**:
   - $\Delta \ge 25\%$: **`VALID`** (Visual input is strictly necessary to answer).
   - $10\% \le \Delta < 25\%$: **`MODERATE`** (Minor language prior present).
   - $\Delta < 10\%$: **`SHORTCUT RISKY`** (Language prior dominant; task does not test vision).

---

## Security & API Key Guidelines
- API keys are read from environment variables (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`) or Windows user registry.
- API keys are **never** logged, printed, or saved into git repositories.
- `evaluate/models.py` transmits the key via HTTP headers (`x-goog-api-key`) rather than URL query parameters to avoid URL leakage in error traces.
- `.gitignore` automatically excludes `venv/`, `results/cache/`, `.env`, and `__pycache__/`.
