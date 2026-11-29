"""
Unit tests for evaluate/score.py normalizers and weighted accuracy calculation.
Tests all 9 question types including the updated field_location (now bbox-derived field labels).
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluate.score import (
    normalize_income,
    normalize_date,
    normalize_signature,
    normalize_category,
    normalize_checkboxes,
    normalize_income_band,
    normalize_checkbox_count,
    normalize_field_location,
    is_answer_correct,
    compute_scores,
)
from generator.questions import compute_field_below_applicant


def test_normalizers():
    print("=== 1. Testing Normalizers on Tricky Cases (Original 5 Types) ===")
    test_cases = [
        # (function, input, expected_output, description)
        (normalize_income, "Rs. 1,25,000", "125000", "Income with Rs. and commas"),
        (normalize_income, "₹125000", "125000", "Income with Rupee symbol and no commas"),
        (normalize_income, "₹ 1,80,000.00", "180000", "Income with .00 decimals and spaces"),
        (normalize_income, " 2,40,000 /- ", "240000", "Income with trailing slash-hyphen"),
        (normalize_income, "INR 350000", "350000", "Income with INR prefix"),

        (normalize_date, "12/03/2026", "2026-03-12", "DD/MM/YYYY date format"),
        (normalize_date, "2026-03-12", "2026-03-12", "ISO YYYY-MM-DD date format"),
        (normalize_date, "12-03-2026", "2026-03-12", "DD-MM-YYYY date format"),
        (normalize_date, "March 12, 2026", "2026-03-12", "Month DD, YYYY text date"),
        (normalize_date, "12 Mar 2026", "2026-03-12", "DD Mon YYYY text date"),

        (normalize_signature, "Yes", "yes", "Capitalized Yes"),
        (normalize_signature, "YES.", "yes", "Uppercase YES with trailing period"),
        (normalize_signature, "present", "yes", "Word present"),
        (normalize_signature, "No", "no", "Capitalized No"),
        (normalize_signature, "no.", "no", "Lowercase no with period"),
        (normalize_signature, "absent", "no", "Word absent"),

        (normalize_category, "General", "GENERAL", "Capitalized General"),
        (normalize_category, "obc", "OBC", "Lowercase obc"),
        (normalize_category, "SC.", "SC", "Uppercase SC with period"),
        (normalize_category, "ST", "ST", "Exact ST"),

        (
            normalize_checkboxes,
            "Income Affidavit Enclosed, Bonafide Student Certificate",
            {"income affidavit enclosed", "bonafide student certificate"},
            "Multi-ticked comma separated",
        ),
        (
            normalize_checkboxes,
            "Bonafide Student Certificate; Previous Year Marksheet",
            {"bonafide student certificate", "previous year marksheet"},
            "Semicolon separated",
        ),
        (normalize_checkboxes, "None", set(), "None string to empty set"),
        (normalize_checkboxes, "none.", set(), "none with period to empty set"),
    ]

    for idx, (func, inp, expected, desc) in enumerate(test_cases, 1):
        actual = func(inp)
        assert actual == expected, f"Failed case {idx} ({desc}): expected {expected}, got {actual}"
        print(f"  [PASS] Case {idx:02d}: {desc} -> {actual}")

    print("\n=== 2. Testing Normalizers for Multimodal Reasoning Types ===")
    reasoning_cases = [
        # Income band
        (normalize_income_band, "Below 1 Lakh", "below 1 lakh", "Income band Below 1 Lakh"),
        (normalize_income_band, "< 1 Lakh", "below 1 lakh", "Income band with < symbol"),
        (normalize_income_band, "1 to 2.5 Lakh", "1 to 2.5 lakh", "Income band 1 to 2.5 Lakh"),
        (normalize_income_band, "1-2.5 Lakh", "1 to 2.5 lakh", "Income band with hyphen"),
        (normalize_income_band, "Above 2.5 Lakh", "above 2.5 lakh", "Income band Above 2.5 Lakh"),
        (normalize_income_band, "> 2.5 Lakh.", "above 2.5 lakh", "Income band with > and period"),

        # Checkbox count
        (normalize_checkbox_count, "2", "2", "Digit 2"),
        (normalize_checkbox_count, "two", "2", "Word 'two'"),
        (normalize_checkbox_count, "0", "0", "Digit 0"),
        (normalize_checkbox_count, "zero", "0", "Word 'zero'"),
        (normalize_checkbox_count, "none", "0", "Word 'none'"),
        (normalize_checkbox_count, "3 checkboxes", "3", "Digit with label 'checkboxes'"),

        # Field location: now returns canonical field label (not spatial term)
        (normalize_field_location, "Father's Name", "father's name", "Exact Father's Name"),
        (normalize_field_location, "fathers name.", "father's name", "fathers name without apostrophe and period"),
        (normalize_field_location, "Father Name", "father's name", "father name variant"),
        (normalize_field_location, "Category", "category", "Exact Category"),
        (normalize_field_location, "Date of Application", "date of application", "Date of Application"),
        (normalize_field_location, "Annual income.", "annual income", "Annual income with period"),
        (normalize_field_location, "Bank Name", "bank name", "Bank Name"),
        (normalize_field_location, "Account Holder Name", "account holder name", "Account Holder Name"),
        (normalize_field_location, "Account Holder.", "account holder name", "Account Holder (short form)"),

        # Consistency (uses normalize_signature)
        (normalize_signature, "Yes", "yes", "Consistency identical: Yes"),
        (normalize_signature, "No", "no", "Consistency differing: No"),
    ]

    for idx, (func, inp, expected, desc) in enumerate(reasoning_cases, 1):
        actual = func(inp)
        assert actual == expected, f"Failed reasoning case {idx} ({desc}): expected '{expected}', got '{actual}'"
        print(f"  [PASS] Reasoning Case {idx:02d}: {desc} -> {actual}")

    print("\n=== 3. Testing compute_field_below_applicant from bbox geometry ===")
    # Layout 1: applicant_name in right column, father_name directly below
    l1_bboxes = {
        "applicant_name": [410, 209, 535, 232],
        "father_name":    [410, 257, 525, 280],
        "category":       [410, 305, 487, 328],
        "date_of_application": [410, 353, 520, 376],
        "annual_income":  [410, 469, 508, 492],
        "bank_name":      [410, 515, 671, 538],
        "account_holder_name": [410, 561, 535, 584],
        "signature_box":  [680, 800, 920, 900],
    }
    result_l1 = compute_field_below_applicant(l1_bboxes)
    assert result_l1 == "Father's Name", f"Layout 1 expected 'Father's Name', got '{result_l1}'"
    print(f"  [PASS] Layout 1 bbox -> '{result_l1}' (expected Father's Name)")

    # Layout with Category shuffled to directly below applicant_name
    shuffled_bboxes = {
        "applicant_name": [410, 209, 535, 232],
        "category":       [410, 257, 487, 280],  # Category directly below
        "father_name":    [410, 305, 525, 328],
        "annual_income":  [410, 353, 508, 376],
        "signature_box":  [680, 800, 920, 900],
    }
    result_shuffled = compute_field_below_applicant(shuffled_bboxes)
    assert result_shuffled == "Category", f"Expected 'Category', got '{result_shuffled}'"
    print(f"  [PASS] Shuffled bbox -> '{result_shuffled}' (expected Category)")

    # Layout 3: applicant_name in left column (narrow), father_name below in same column
    l3_bboxes = {
        "applicant_name": [55, 237, 187, 258],
        "annual_income":  [525, 237, 606, 260],  # right column, same row - no horizontal overlap
        "father_name":    [55, 302, 182, 325],    # below, horizontally overlapping
        "bank_name":      [525, 307, 702, 330],
        "category":       [55, 367, 95, 390],
        "account_holder_name": [525, 377, 656, 400],
        "date_of_application": [55, 432, 159, 455],
        "signature_box":  [70, 590, 310, 680],
    }
    result_l3 = compute_field_below_applicant(l3_bboxes)
    assert result_l3 == "Father's Name", f"Layout 3 expected 'Father's Name', got '{result_l3}'"
    print(f"  [PASS] Layout 3 bbox -> '{result_l3}' (expected Father's Name)")

    # Edge case: no applicant_name box
    no_app_bboxes = {"father_name": [410, 257, 525, 280]}
    result_fallback = compute_field_below_applicant(no_app_bboxes)
    assert result_fallback == "Father's Name", f"Fallback expected 'Father's Name', got '{result_fallback}'"
    print(f"  [PASS] Fallback (no applicant_name) -> '{result_fallback}'")

    # Edge case: nothing below applicant_name
    nothing_below = {"applicant_name": [410, 500, 535, 523]}  # very low on page
    result_nothing = compute_field_below_applicant(nothing_below)
    assert result_nothing == "Father's Name", f"Nothing-below expected 'Father's Name', got '{result_nothing}'"
    print(f"  [PASS] Nothing below applicant_name -> '{result_nothing}' (fallback)")

    print("\n=== 4. Testing is_answer_correct (field_location uses label matching) ===")
    fl_cases = [
        ("Father's Name", "Father's Name", "field_location", True),
        ("Father's Name", "fathers name.", "field_location", True),
        ("Father's Name", "father name", "field_location", True),
        ("Category", "Category", "field_location", True),
        ("Category", "category.", "field_location", True),
        ("Date of Application", "date of application", "field_location", True),
        ("Father's Name", "Category", "field_location", False),  # wrong field
        # Other types still work:
        ("Bonafide Student Certificate, Income Affidavit Enclosed", "income affidavit enclosed, bonafide student certificate", "checkbox", True),
        ("1 to 2.5 Lakh", "1 - 2.5 Lakh", "income_band", True),
        ("2", "two", "checkbox_count", True),
        ("yes", "Yes.", "consistency", True),
        ("180000", "₹ 1,80,000", "income", True),
        ("2026-03-12", "12/03/2026", "date", True),
        ("OBC", "obc", "category", True),
    ]
    for exp, pred, qt, expected_match in fl_cases:
        correct, n_exp, n_pred = is_answer_correct(exp, pred, qt)
        assert correct == expected_match, f"Failed is_answer_correct({qt}): '{exp}' vs '{pred}' expected {expected_match}, got {correct}"
        print(f"  [PASS] is_answer_correct({qt}): '{exp}' vs '{pred}' -> {correct}")

    print("\n=== 5. Unit-testing Hand-Calculated Weighted Accuracy ===")
    # 9 items, same as before but field_location now uses label answer
    # 1. income (crit=3): correct -> +3
    # 2. date (crit=3): wrong -> +0
    # 3. signature (crit=3): correct -> +3
    # 4. category (minor=1): correct -> +1
    # 5. checkbox (crit=3): wrong -> +0
    # 6. consistency (crit=3): correct -> +3
    # 7. income_band (crit=3): correct -> +3
    # 8. checkbox_count (crit=3): correct -> +3
    # 9. field_location (minor=1): correct -> +1
    # Total: 9 items, 7 correct, plain=7/9=0.7778
    # Weight: 3+3+3+1+3+3+3+3+1=23, ws=3+0+3+1+0+3+3+3+1=17, wt_acc=17/23=0.7391

    tiny_data = [
        {"sample_id": 1, "seed": 1, "layout_id": 1, "degradation_level": 0, "image_path": "a.png", "question": "Income?", "expected_answer": "₹ 1,80,000", "model_answer": "180000", "type": "income", "severity": "critical"},
        {"sample_id": 1, "seed": 1, "layout_id": 1, "degradation_level": 0, "image_path": "a.png", "question": "Date?", "expected_answer": "12/03/2026", "model_answer": "2025-01-01", "type": "date", "severity": "critical"},
        {"sample_id": 1, "seed": 1, "layout_id": 1, "degradation_level": 0, "image_path": "a.png", "question": "Signature?", "expected_answer": "Yes", "model_answer": "yes.", "type": "signature", "severity": "critical"},
        {"sample_id": 1, "seed": 1, "layout_id": 1, "degradation_level": 0, "image_path": "a.png", "question": "Category?", "expected_answer": "OBC", "model_answer": "obc", "type": "category", "severity": "minor"},
        {"sample_id": 1, "seed": 1, "layout_id": 1, "degradation_level": 0, "image_path": "a.png", "question": "Checkbox?", "expected_answer": "Bonafide Student Certificate", "model_answer": "None", "type": "checkbox", "severity": "critical"},
        {"sample_id": 1, "seed": 1, "layout_id": 1, "degradation_level": 0, "image_path": "a.png", "question": "Consistency?", "expected_answer": "yes", "model_answer": "yes", "type": "consistency", "severity": "critical"},
        {"sample_id": 1, "seed": 1, "layout_id": 1, "degradation_level": 0, "image_path": "a.png", "question": "Income Band?", "expected_answer": "1 to 2.5 Lakh", "model_answer": "1 to 2.5 Lakh", "type": "income_band", "severity": "critical"},
        {"sample_id": 1, "seed": 1, "layout_id": 1, "degradation_level": 0, "image_path": "a.png", "question": "Checkbox Count?", "expected_answer": "1", "model_answer": "1", "type": "checkbox_count", "severity": "critical"},
        {"sample_id": 1, "seed": 1, "layout_id": 1, "degradation_level": 0, "image_path": "a.png", "question": "Field Location?", "expected_answer": "Father's Name", "model_answer": "Father's Name", "type": "field_location", "severity": "minor"},
    ]

    tiny_scores = compute_scores(tiny_data)
    s = tiny_scores["summary"]
    print(f"  Plain accuracy:    got {s['plain_accuracy']} (expected 0.7778)")
    print(f"  Weighted accuracy: got {s['weighted_accuracy']} (expected 0.7391)")
    assert s["plain_accuracy"] == 0.7778, f"Expected 0.7778, got {s['plain_accuracy']}"
    assert s["weighted_accuracy"] == 0.7391, f"Expected 0.7391, got {s['weighted_accuracy']}"
    print("  [PASS] 9-type hand-calculated weighted accuracy matches!\n")


def test_retry_cache_and_http400():
    import io
    import json
    import tempfile
    import urllib.error
    import urllib.request
    from unittest.mock import patch

    from evaluate.models import GeminiModelProvider
    from evaluate.run_models import (
        TRANSIENT_BACKOFFS,
        _is_transient_error,
        _is_valid_response,
        run_evaluation,
    )

    print("=== 6. Testing Retry Backoff, Cache Guard, --delay, and HTTP 400 Fallback ===")

    # 6a. Backoff constants & transient error detector
    assert TRANSIENT_BACKOFFS == [5, 15, 45, 90], f"Unexpected backoffs: {TRANSIENT_BACKOFFS}"
    assert _is_transient_error(TimeoutError("timed out"))
    assert _is_transient_error(RuntimeError("HTTP 503: Service Unavailable"))
    assert _is_transient_error(RuntimeError("HTTP 502: Bad Gateway"))
    assert _is_transient_error(RuntimeError("URLError: <urlopen error timed out>"))
    assert not _is_transient_error(RuntimeError("HTTP 400: Bad Request"))
    print("  [PASS] Backoff schedule [5, 15, 45, 90] and transient error detection")

    # 6b. _is_valid_response guard (never cache failed or empty)
    assert not _is_valid_response(None)
    assert not _is_valid_response("")
    assert not _is_valid_response("   \n  ")
    assert not _is_valid_response("ERROR: HTTP 503")
    assert _is_valid_response("General")
    print("  [PASS] _is_valid_response rejects None/empty/whitespace/ERROR")

    # 6c. 503/timeout backoff schedule & never caching empty/failed responses
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        img_file = tmp_path / "form.png"
        img_file.write_bytes(b"fake-png")
        samples_file = tmp_path / "samples.json"
        samples_file.write_text(
            json.dumps([{
                "id": 1,
                "seed": 1000,
                "layout_id": 1,
                "degradation_level": 0,
                "image_path": str(img_file),
                "questions": [{
                    "question": "What category is selected?",
                    "answer": "General",
                    "type": "category",
                    "severity": "minor",
                }],
            }]),
            encoding="utf-8",
        )
        out_dir = tmp_path / "out"

        class FlakyProvider:
            def __init__(self):
                self.calls = 0

            def ask(self, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("HTTP 503: Unavailable")
                if self.calls == 2:
                    raise RuntimeError("HTTP 502: Bad Gateway")
                if self.calls == 3:
                    raise TimeoutError("timed out")
                if self.calls == 4:
                    return "   "  # empty -> treated as failure, not cached
                raise RuntimeError("HTTP 503: Still down")

        sleeps = []
        with patch("evaluate.run_models.get_provider", return_value=FlakyProvider()), \
             patch("evaluate.run_models.time.sleep", side_effect=lambda s: sleeps.append(s)):
            raw_p = run_evaluation(
                provider_name="gemini",
                model_name="gemini-test",
                samples_path=str(samples_file),
                out_dir=str(out_dir),
                delay=2.0,
            )

        # Calls 1..3 failed with 503/502/timeout -> backoffs 5, 15, 45; call 4 returned empty -> else branch backoff 0.5; call 5 failed
        assert sleeps[:3] == [5, 15, 45], f"Expected [5, 15, 45] first 3 sleeps, got {sleeps}"
        cache_files = list((out_dir / "cache").glob("*.json"))
        assert len(cache_files) == 0, f"Expected 0 cached files on failure/empty, got {len(cache_files)}"
        raw_data = json.loads(raw_p.read_text(encoding="utf-8"))
        assert len(raw_data) == 1 and str(raw_data[0]["model_answer"]).startswith("ERROR:")
        print(f"  [PASS] 503/502/timeout backoff {sleeps[:3]} and 0 cache writes on empty/error")

        # Test all 4 transient backoffs [5, 15, 45, 90] end-to-end when all 5 attempts timeout/503
        class Always503Provider:
            def ask(self, **kwargs):
                raise RuntimeError("HTTP 503: Unavailable")

        sleeps2 = []
        with patch("evaluate.run_models.get_provider", return_value=Always503Provider()), \
             patch("evaluate.run_models.time.sleep", side_effect=lambda s: sleeps2.append(s)):
            run_evaluation(
                provider_name="gemini",
                model_name="gemini-test",
                samples_path=str(samples_file),
                out_dir=str(out_dir),
                delay=2.0,
            )
        assert sleeps2[:4] == [5, 15, 45, 90], f"Expected [5, 15, 45, 90], got {sleeps2}"
        print(f"  [PASS] Full transient backoff sequence observed: {sleeps2[:4]}")

    # 6d. HTTP 400 fallback in GeminiModelProvider: logs keys (never API key) & retries once with minimal payload
    sent_payloads = []
    captured_timeouts = []
    call_idx = 0

    class FakeResp:
        def __init__(self, body_dict):
            self._body = json.dumps(body_dict).encode("utf-8")

        def read(self):
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=None):
        nonlocal call_idx
        call_idx += 1
        captured_timeouts.append(timeout)
        sent_payloads.append(json.loads(req.data.decode("utf-8")))
        if call_idx == 1:
            raise urllib.error.HTTPError(
                req.full_url, 400, "Bad Request", None, io.BytesIO(b'{"error":"invalid field"}')
            )
        return FakeResp({"candidates": [{"content": {"parts": [{"text": "General"}]}}]})

    with tempfile.TemporaryDirectory() as tmp, \
         patch.dict("os.environ", {"GEMINI_API_KEY": "DUMMY_SECRET_KEY_12345"}), \
         patch("urllib.request.urlopen", side_effect=fake_urlopen):
        img_file = Path(tmp) / "img.png"
        img_file.write_bytes(b"fake-png-bytes")
        prov = GeminiModelProvider(model_name="gemini-test")
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            ans = prov.ask(str(img_file), "What category?", question_type="category")
        printed = buf.getvalue()

    assert ans == "General", f"Expected 'General', got {ans}"
    assert captured_timeouts == [90, 90], f"Expected 90s timeout on both calls, got {captured_timeouts}"
    assert len(sent_payloads) == 2, f"Expected 2 attempts (initial + 1 minimal retry), got {len(sent_payloads)}"
    assert "generationConfig" in sent_payloads[0]
    assert list(sent_payloads[1].keys()) == ["contents"], f"Minimal payload must only have 'contents', got {sent_payloads[1].keys()}"
    assert len(sent_payloads[1]["contents"][0]["parts"]) == 2  # text + inlineData image
    assert "DUMMY_SECRET_KEY_12345" not in printed
    assert "generationConfig" in printed and "contents" in printed
    print("  [PASS] HTTP 400 printed key names only (no API key) and retried once with minimal payload & 90s timeout")

    # 6e. CLI --delay default is 2.0
    import evaluate.run_models as rm
    with patch("sys.argv", ["run_models.py"]), \
         patch("evaluate.run_models.run_evaluation") as mock_run:
        rm.main()
        assert mock_run.call_args.kwargs.get("delay") == 2.0
    print("  [PASS] CLI --delay defaults to 2.0s\n")


def test_batch_mode():
    import json
    import tempfile
    from unittest.mock import patch

    from evaluate.models import UNANSWERED_VALUE, expand_batch_answers, parse_batch_json
    from evaluate.report import generate_markdown_report
    from evaluate.run_models import run_evaluation
    from evaluate.score import compute_scores, is_answer_correct
    from evaluate.shortcut_check import run_blind_evaluation

    print("=== 7. Testing Batch Mode (JSON Parsing, Missing Key, Malformed JSON, 429 Stop, Blind Batch) ===")

    # 7a. Code-fenced JSON parsing & missing key -> UNANSWERED scored wrong (even vs expected "None")
    fenced = '```json\n{"income": "180000", "signature": true}\n```'
    parsed = parse_batch_json(fenced)
    assert parsed == {"income": "180000", "signature": True}
    assert parse_batch_json("not json at all") is None
    assert parse_batch_json("{}") is None
    assert parse_batch_json("") is None

    qs = [
        {"question": "Income?", "answer": "₹ 1,80,000", "type": "income", "severity": "critical"},
        {"question": "Signature?", "answer": "Yes", "type": "signature", "severity": "critical"},
        {"question": "Checkbox?", "answer": "None", "type": "checkbox", "severity": "critical"},
    ]
    expanded = expand_batch_answers(parsed, qs)
    assert expanded["income"] == "180000"
    assert expanded["signature"] == "yes"
    assert expanded["checkbox"] == UNANSWERED_VALUE
    cb_ok, _, _ = is_answer_correct("None", expanded["checkbox"], "checkbox")
    assert not cb_ok, "Missing checkbox key must score wrong even when expected is 'None'"
    print("  [PASS] Code-fenced JSON parsing, boolean conversion, and missing-key UNANSWERED guard")

    # 7b. Fake model returning fenced JSON with missing key (sample 1) + malformed JSON (sample 2)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        img1 = tmp_path / "s1.png"
        img2 = tmp_path / "s2.png"
        img1.write_bytes(b"png1")
        img2.write_bytes(b"png2")

        samples_file = tmp_path / "samples.json"
        samples_file.write_text(
            json.dumps([
                {
                    "id": 1,
                    "seed": 1001,
                    "layout_id": 1,
                    "degradation_level": 0,
                    "image_path": str(img1),
                    "questions": [
                        {"question": "Income?", "answer": "₹ 1,20,000", "type": "income", "severity": "critical"},
                        {"question": "Date?", "answer": "12/03/2026", "type": "date", "severity": "critical"},
                        {"question": "Category?", "answer": "OBC", "type": "category", "severity": "minor"},
                    ],
                },
                {
                    "id": 2,
                    "seed": 1002,
                    "layout_id": 2,
                    "degradation_level": 1,
                    "image_path": str(img2),
                    "questions": [
                        {"question": "Income?", "answer": "₹ 90,000", "type": "income", "severity": "critical"},
                        {"question": "Category?", "answer": "SC", "type": "category", "severity": "minor"},
                    ],
                },
            ]),
            encoding="utf-8",
        )
        out_dir = tmp_path / "res"

        class FakeBatchProvider:
            def __init__(self):
                self.calls = 0

            def ask_batch(self, image_path, questions, seed=None, no_image=False, question_seeds=None):
                self.calls += 1
                if str(image_path).endswith("s1.png"):
                    # Valid JSON with missing 'date' key
                    return '```json\n{"income": "120000", "category": "OBC"}\n```'
                # Malformed JSON on sample 2 -> must NOT be cached
                return '{"income": "90000", malformed'

        fake = FakeBatchProvider()
        with patch("evaluate.run_models.get_provider", return_value=fake), \
             patch("evaluate.run_models.time.sleep"):
            raw_p = run_evaluation(
                provider_name="gemini",
                model_name="gemini-fake-batch",
                samples_path=str(samples_file),
                out_dir=str(out_dir),
                batch=True,
                delay=0.0,
            )

        assert fake.calls == 2, f"Expected 2 image batch calls, got {fake.calls}"
        cache_files = list((out_dir / "cache").glob("*.json"))
        assert len(cache_files) == 1, f"Only sample 1 should be cached (malformed JSON not cached), got {len(cache_files)}"

        raw_rows = json.loads(raw_p.read_text(encoding="utf-8"))
        assert len(raw_rows) == 5
        s1_date = next(r for r in raw_rows if r["sample_id"] == 1 and r["type"] == "date")
        assert s1_date["model_answer"] == UNANSWERED_VALUE
        s2_inc = next(r for r in raw_rows if r["sample_id"] == 2 and r["type"] == "income")
        assert str(s2_inc["model_answer"]).startswith("ERROR:")

        scores = compute_scores(raw_rows)
        # Sample 1: income (3) correct, category (1) correct, date (3) wrong -> 2/3 correct, weight 4/7
        # Sample 2: income (3) wrong, category (1) wrong
        assert scores["summary"]["total_correct"] == 2
        assert scores["summary"]["total_errors"] == 3
        print("  [PASS] Fake batch provider: missing key scored wrong, malformed JSON uncached & scored wrong")

        # Re-run: sample 1 served from cache (0 calls for s1), only s2 retried
        fake.calls = 0
        with patch("evaluate.run_models.get_provider", return_value=fake), \
             patch("evaluate.run_models.time.sleep"):
            run_evaluation(
                provider_name="gemini",
                model_name="gemini-fake-batch",
                samples_path=str(samples_file),
                out_dir=str(out_dir),
                batch=True,
                delay=0.0,
            )
        assert fake.calls == 1, f"Sample 1 should hit cache and only uncached s2 called, got {fake.calls}"
        print("  [PASS] Re-run reused image batch cache (only uncached sample called)")

        # 7c. 429 stops immediately (no retries/sleeps), prints completed count
        class RateLimitProvider:
            def __init__(self):
                self.calls = 0

            def ask_batch(self, **kwargs):
                self.calls += 1
                raise RuntimeError("HTTP 429: Too Many Requests")

        rl_sleeps = []
        rl_prov = RateLimitProvider()
        with patch("evaluate.run_models.get_provider", return_value=rl_prov), \
             patch("evaluate.run_models.time.sleep", side_effect=lambda s: rl_sleeps.append(s)):
            run_evaluation(
                provider_name="gemini",
                model_name="gemini-rl-test",
                samples_path=str(samples_file),
                out_dir=str(out_dir),
                batch=True,
                delay=2.0,
            )
        assert rl_prov.calls == 1 and rl_sleeps == [], f"429 must stop immediately without sleeping; calls={rl_prov.calls}, sleeps={rl_sleeps}"
        print("  [PASS] HTTP 429 stops cleanly on first hit with 0 backoff sleep")

        # 7d. Blind batch mode in shortcut_check.py sends no image
        class BlindBatchFake:
            def __init__(self):
                self.calls = 0

            def ask_batch(self, image_path, questions, seed=None, no_image=False, question_seeds=None):
                self.calls += 1
                assert image_path is None and no_image is True
                return '{"income": "120000", "category": "OBC"}'

        blind_prov = BlindBatchFake()
        with patch("evaluate.shortcut_check.get_provider", return_value=blind_prov), \
             patch("evaluate.shortcut_check.time.sleep"):
            blind_res, cov, req = run_blind_evaluation(
                provider_name="gemini",
                model_name="gemini-blind-batch",
                samples_path=str(samples_file),
                limit=1,
                out_dir=str(out_dir),
                batch=True,
                delay=0.0,
            )
        assert blind_prov.calls == 1 and len(blind_res) == 3 and cov == 1 and req == 1
        print("  [PASS] shortcut_check blind batch mode sends no_image=True and expands answers")

        # 7e. Report displays "batched: all questions of a form in one request" for real batched results
        report_file = out_dir / "report.md"
        generate_markdown_report([("gemini_gemini-fake-batch", scores)], report_file)
        rep_txt = report_file.read_text(encoding="utf-8")
        assert "batched: all questions of a form in one request" in rep_txt
        print("  [PASS] report.md includes 'batched: all questions of a form in one request' for real batched run")

        # 7g. Mutation check verifies perfect=100%, every mutation caught, critical drops > minor drop
        from evaluate.mutation_check import run_mutation_checks
        mut_samples_file = tmp_path / "mut_samples.json"
        mut_samples_file.write_text(
            json.dumps(
                [
                    {
                        "id": 1,
                        "seed": 1000,
                        "layout_id": 1,
                        "degradation_level": 0,
                        "image_path": str(img1),
                        "questions": [
                            {"type": "income", "question": "Annual income?", "answer": "180000", "severity": "critical"},
                            {"type": "signature", "question": "Signature present?", "answer": "Yes", "severity": "critical"},
                            {"type": "date", "question": "Application date?", "answer": "2026-08-14", "severity": "critical"},
                            {"type": "checkbox", "question": "Ticked checkboxes?", "answer": "Bonafide Student Certificate", "severity": "critical"},
                            {"type": "category", "question": "Category?", "answer": "OBC", "severity": "minor"},
                        ],
                    }
                ]
            ),
            encoding="utf-8",
        )
        mut_res, mut_md = run_mutation_checks(samples_path=str(mut_samples_file), out_dir=str(out_dir))
        assert mut_md.exists() and mut_res[0]["plain_accuracy"] == 1.0 and mut_res[0]["weighted_accuracy"] == 1.0
        assert all(r["caught"] == 1 for r in mut_res[1:])
        print("  [PASS] mutation_check catches all mutations and weights critical > minor")

        # 7f. Batch timeout is 240s while single timeout remains 90s; elapsed seconds printed & timeout not cached
        import io
        import urllib.request
        from evaluate.models import BATCH_READ_TIMEOUT, SINGLE_READ_TIMEOUT, GeminiModelProvider

        assert SINGLE_READ_TIMEOUT == 90, f"Single timeout must stay 90, got {SINGLE_READ_TIMEOUT}"
        assert BATCH_READ_TIMEOUT == 240, f"Batch timeout must be 240, got {BATCH_READ_TIMEOUT}"

        seen_timeouts = []

        class FakeResp2:
            def __init__(self, payload_dict):
                self._b = json.dumps(payload_dict).encode("utf-8")

            def read(self):
                return self._b

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def capture_urlopen(req, timeout=None):
            seen_timeouts.append(timeout)
            return FakeResp2({"candidates": [{"content": {"parts": [{"text": '{"category": "OBC"}'}]}}]})

        with patch.dict("os.environ", {"GEMINI_API_KEY": "DUMMY_SECRET_KEY_12345"}), \
             patch("urllib.request.urlopen", side_effect=capture_urlopen):
            g_prov = GeminiModelProvider(model_name="gemini-test")
            g_prov.ask(str(img1), "What category?", question_type="category")
            g_prov.ask_batch(str(img1), qs)

        assert seen_timeouts == [90, 240], f"Expected [90, 240] timeouts for single vs batch, got {seen_timeouts}"

        # Timed-out batch run prints elapsed time, backs off [5, 15, 45, 90], and writes 0 cache files
        timeout_dir = tmp_path / "timeout_res"

        class TimeoutBatchProv:
            def ask_batch(self, **kwargs):
                raise TimeoutError("timed out")

        t_sleeps = []
        buf = io.StringIO()
        with patch("evaluate.run_models.get_provider", return_value=TimeoutBatchProv()), \
             patch("evaluate.run_models.time.sleep", side_effect=lambda s: t_sleeps.append(s)), \
             patch("sys.stdout", buf):
            run_evaluation(
                provider_name="gemini",
                model_name="gemini-timeout-test",
                samples_path=str(samples_file),
                limit=1,
                out_dir=str(timeout_dir),
                batch=True,
                delay=0.0,
            )
        out_txt = buf.getvalue()
        assert t_sleeps == [5, 15, 45, 90], f"Expected [5, 15, 45, 90], got {t_sleeps}"
        assert "elapsed:" in out_txt, "Batch elapsed seconds must be printed"
        assert len(list((timeout_dir / "cache").glob("*.json"))) == 0, "Timed-out batch must never be cached"
        print("  [PASS] Batch timeout=240s (single=90s unchanged), elapsed printed, backoff [5,15,45,90], timeout uncached\n")

    print("ALL UNIT TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    test_normalizers()
    test_retry_cache_and_http400()
    test_batch_mode()
