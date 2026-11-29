# Technical Explanation: Visual Task Factory

## 1. Problem Framing & Why Synthetic Data

Document AI failures on government scholarship, pension, and welfare benefit forms rarely show up uniformly. Misreading one digit of **Annual Income**, flipping an **Applicant Signature** check, or misreading a **Ticked Verification Checkbox** can cause outright rejection, whereas misreading a minor field label has lower operational cost.

### Why Synthetic Data Instead of Scraping or Crowd-Labeling Real Forms
1. **Zero PII & Zero Labeler Errors:** Real citizen benefit applications contain sensitive personal data (names, income, category, bank details). Generating seeded fictional applicants avoids privacy risk while keeping `100%` exact code-computed ground truth (`generator/questions.py`) without human annotator mistakes or LLM-as-a-judge errors.
2. **Controlled Variable Isolation:** Real scanned datasets conflate layout changes, ink fading, shadows, creases, and wording shifts. Synthetic generation separates **3 distinct form layouts** (`layout_1`, `layout_2`, `layout_3`), seed-shuffled vertical field order, and **4 deterministic phone-scan degradation levels** (`Level 0`–`Level 3`) so degradation sensitivity and spatial reasoning can be measured cleanly.
3. **Extensibility:** Real smartphone photographs of blank/fictional printed forms can be added later as an external validation set using the exact same `samples.json` schema and `evaluate/score.py` pipeline.

---

## 2. Design Decisions & Reused Components

### Bilingual Text Rendering Without Ligature Corruption
- **Problem:** Standard `PIL.ImageDraw.text()` without HarfBuzz shaping breaks Devanagari conjuncts (`मात्रा` / half-consonant ligatures) in Hindi strings.
- **Solution & Reused Libraries:** `generator/render.py` uses **`uharfbuzz`** + **`freetype-py`** (`NotoSans-Regular/Bold.ttf` and `NotoSansDevanagari-Regular/Bold/VF.ttf`, bundled locally under `assets/fonts/` with SIL Open Font License `OFL.txt`) to shape and rasterize Hindi and English runs accurately inside **`Pillow`** images.
- **Linux/Docker Portability:** All font paths use `pathlib` with exact filename casing matching `assets/fonts/`, ensuring identical rendering on Windows and Linux containers (`python:3.11-slim`, tested in GitHub Actions via `.github/workflows/docker.yml`).

### Reused Standard Components
- **Imaging & Numerical Ops:** `Pillow==12.3.0`, `numpy==2.4.6` (`generator/degrade.py`, `generator/render.py`)
- **Bilingual Shaping:** `uharfbuzz==0.57.0`, `freetype-py==2.5.1`
- **Charting:** `matplotlib==3.11.1` with headless `MPLBACKEND=Agg` (`evaluate/report.py`)
- **HTTP Clients:** Standard-library `urllib.request` / `urllib.error` in `evaluate/models.py` (no heavyweight SDK dependencies required for Gemini, OpenAI, or Anthropic).

---

## 3. Variation Strategy (Layouts, Shuffling, Scan Levels, QA Types)

- **3 Visual Layouts:**
  - `layout_1`: Boxed Grid Form
  - `layout_2`: Tabular Ledger Form
  - `layout_3`: Modern Two-Column Card Form
- **Seed-Shuffled Field Order:** Inside `generator/data.py` and `generator/render.py`, field placement varies per seed across layouts, so models cannot memorize fixed form positions.
- **4 Phone-Scan Degradation Levels (`generator/degrade.py`):**
  - `Level 0`: Clean original form
  - `Level 1`: Slight Gaussian blur + small rotation tilt
  - `Level 2`: Uneven corner shadow gradient + medium blur + JPEG compression
  - `Level 3`: Low brightness/contrast + horizontal paper fold crease + sensor noise + heavy JPEG compression
- **9 Deterministic Question Types (`generator/questions.py`):**
  - **Critical (`w = 3`)** (7 types): `checkbox`, `income`, `signature`, `date`, `consistency` (Applicant Name == Account Holder Name), `income_band` (`Below 1 Lakh`, `1 to 2.5 Lakh`, `Above 2.5 Lakh`), `checkbox_count`
  - **Minor (`w = 1`)** (2 types): `category` (`General`, `OBC`, `SC`, `ST`), `field_location` (computed directly from rendered `bboxes`: the horizontally overlapping field with minimum `y1 > applicant_name.y2`)

---

## 4. Model Integration, Batch Mode & Thinking Control

### Why Batched Mode (`--batch`) + `--thinking minimal`
Free-tier Gemini API quotas impose strict daily request caps (e.g. ~20 requests/day on stricter tiers or tight RPM/RPD limits) and high latency when default reasoning/thinking budgets are enabled:
- **Diagnostic (`evaluate/speed_test.py`):** Probed single cheap image requests before running evaluations to identify fast working models (`gemini-3.5-flash-lite`) and avoid 240s timeouts seen on heavier thinking configurations.
- **Batched Inference (`--batch`):** `evaluate/run_models.py` sends **all 9 questions for one image in a single structured JSON prompt** (`{question_type: short_answer}`), reducing API calls by **9x** (`60` requests instead of `540` requests). Missing or malformed keys expand to `UNANSWERED`, are never cached as correct, and score wrong in `score.py`.
- **Thinking Reduction (`--thinking minimal`):** Sets `thinkingConfig: {"thinkingLevel": "minimal"}` (or `{"thinkingBudget": 0}` on Gemini 2.5 models) to minimize unnecessary latency on direct form-extraction tasks.
- **Reliability Controls (`evaluate/models.py` & `evaluate/run_models.py`):**
  - Read timeouts: `90s` for single-question requests (`SINGLE_READ_TIMEOUT`), `240s` for batched JSON requests (`BATCH_READ_TIMEOUT`), plus `maxOutputTokens = 1024` in batch mode.
  - Per-image cache keys (`provider + model + image + "batch"`) only persist valid non-empty JSON responses; failed/empty/timed-out responses are never cached.
  - HTTP `429` stops cleanly immediately (reporting completed forms) rather than wasting quota/minutes retrying, allowing exact resume from cache; transient `503`/timeout/SSL errors use exponential backoff (`5s, 15s, 45s, 90s`).
  - API keys are masked in error logs and never persisted to files, cache, or git.

---

## 5. Evaluation Formula & Validity Verification

### Severity-Weighted Accuracy Formula (`evaluate/score.py`)
$$\text{WeightedAccuracy} = 1 - \frac{\sum_i w_i \cdot e_i}{\sum_i w_i}$$
where $w_i = 3$ for critical fields (`checkbox`, `income`, `signature`, `date`, `consistency`, `income_band`, `checkbox_count`), $w_i = 1$ for minor fields (`category`, `field_location`), and $e_i \in \{0, 1\}$ indicates whether normalized model prediction differs from normalized ground truth.

Normalization (`evaluate/score.py`) prevents formatting penalties unrelated to comprehension (e.g., stripping currency symbols/commas from income `1,80,000` -> `180000`, canonicalizing date formats to `YYYY-MM-DD`, yes/no aliases, case/bracket normalization for income bands and checkbox sets).

### Validity Checks
1. **Blind / No-Image Shortcut Check (`evaluate/shortcut_check.py`):** Queries the same model on the same `60` forms **without images** (`--batch --thinking minimal`) and compares blind accuracy against vision accuracy and random-guessing baselines:
   - Real `gemini-3.5-flash-lite` (`60/60` forms): **14.4% blind accuracy** vs **98.9% vision accuracy** (**+84.5% visual lift**), `0/9` question types flagged -> **`VALID`**.
2. **Ground-Truth Mutation Verification (`evaluate/mutation_check.py`):** Evaluates `evaluate/score.py` on perfect ground truth plus 5 broken answer sets across all `120` forms in `samples.json` (`1,080` questions):
   - Perfect baseline scores **100.00%** plain / **100.00%** weighted (`0` errors).
   - Every mutated set catches **120/120** injected errors (`88.89%` plain).
   - Every critical (`3x`) mutation (`income`, `signature`, `date`, `checkbox`) lowers weighted accuracy by **-13.04 pp** (`86.96%`), strictly exceeding the `-4.35 pp` (`95.65%`) drop of the minor (`1x`) `category` mutation.

---

## 6. Observed Results & Known Limitations

- **Real Measured Results (`gemini-3.5-flash-lite`, 60 forms / 540 questions, batched):**
  - **98.89%** plain (`534/540`), **99.42%** weighted.
  - Only **1 critical error** (`sample_003.png`, Level 2: `signature` false positive `yes` when ground truth was `No`).
  - Remaining **5 minor errors** were `field_location` label-variant mismatches where specific form layouts render `"Application Date"` or `"Designated Bank"` instead of canonical `"Date of Application"` / `"Bank Name"`.
- **Assumptions & Limitations:**
  - **Small Sample Size (`60` forms):** `15` forms per degradation level gives small statistical power (`1` error shifts a level by `~0.74%`). Level 3 (`99.26%`) slightly outscoring Level 0 (`98.52%`) reflects sample variance at `n=60` rather than heavy damage improving OCR. Scaling via `python main.py --n 500` resolves small-N variance once quota allows.
  - **Single Real Model Tested:** OpenAI (`gpt-4o-mini`) and Anthropic (`claude-3-5-sonnet-20241022`) integrations exist in `evaluate/models.py` but have not been evaluated in a live run; `mock-multimodal-v1` is strictly for offline testing and isolated in `results/mock_report.md`.
  - **Synthetic vs Real Camera Capture:** Synthetic distortions test specific failure hypotheses reproducibly, while real smartphone photos (perspective keystone distortion, out-of-focus motion blur, complex backgrounds) remain future external validation.
