"""
Scoring and evaluation module for multimodal document models.
Normalizes model answers against ground-truth and produces plain & severity-weighted accuracies,
breakdowns across degradation levels, layouts, and question types, and detailed error logs.
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def normalize_income(val: Any) -> str:
    """Normalize income strings: strip currency symbols, commas, decimals, and whitespace."""
    if val is None:
        return ""
    s = str(val).strip()
    # Remove decimal .00
    s = re.sub(r"\.00$", "", s)
    # Extract only consecutive digits
    digits = re.findall(r"\d+", s)
    if digits:
        # Join digits (e.g. ['1', '80', '000'] -> '180000')
        return "".join(digits)
    return ""


def normalize_date(val: Any) -> str:
    """Normalize date strings into ISO format YYYY-MM-DD."""
    if val is None:
        return ""
    s = str(val).strip()

    # Match YYYY-MM-DD or YYYY/MM/DD
    m = re.search(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", s)
    if m:
        y, mth, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return f"{y:04d}-{mth:02d}-{d:02d}"

    # Match DD-MM-YYYY or DD/MM/YYYY
    m = re.search(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})", s)
    if m:
        d, mth, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return f"{y:04d}-{mth:02d}-{d:02d}"

    # Try strptime with common text formats
    formats = [
        "%d %B %Y", "%d %b %Y", "%B %d, %Y", "%b %d, %Y",
        "%B %d %Y", "%b %d %Y", "%d/%m/%y", "%d-%m-%y"
    ]
    for fmt in formats:
        try:
            dt = datetime.strptime(s, fmt)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            pass

    return s.strip().lower()


def normalize_signature(val: Any) -> str:
    """Normalize signature response into 'yes' or 'no'."""
    if val is None:
        return "no"
    s = str(val).strip().lower().rstrip(".,;!")
    if s in ["yes", "y", "true", "present", "signed"]:
        return "yes"
    if s in ["no", "n", "false", "absent", "not present", "none", "unsigned"]:
        return "no"
    if "yes" in s or "present" in s or "signed" in s:
        return "yes"
    return "no"


def normalize_category(val: Any) -> str:
    """Normalize social category to uppercase exact token: GENERAL, OBC, SC, ST."""
    if val is None:
        return ""
    s = str(val).strip().upper().rstrip(".,;!")
    for cat in ["GENERAL", "OBC", "SC", "ST"]:
        if cat in s:
            return cat
    return s


def normalize_checkboxes(val: Any) -> Set[str]:
    """
    Normalize checkbox answers as a SET of normalized label strings.
    Handles 'None', multiple comma-separated items, and casing.
    """
    if val is None:
        return set()
    s = str(val).strip()
    if not s or s.lower() in ["none", "none.", "n/a", "no", "nil", "empty"]:
        return set()

    # Split by comma or semicolon or newline
    items = re.split(r"[,;\n]+", s)
    res = set()
    for item in items:
        cleaned = item.strip().lower().rstrip(".,;!")
        if cleaned and cleaned not in ["none", "and"]:
            # Simplify spaces
            cleaned = " ".join(cleaned.split())
            res.add(cleaned)
    return res


def normalize_income_band(val: Any) -> str:
    """Normalize income bracket to standard representation."""
    if val is None:
        return ""
    s = str(val).strip().lower().rstrip(".,;!")
    if "below" in s or "<" in s or "less" in s:
        return "below 1 lakh"
    if "above" in s or ">" in s or "more" in s or "greater" in s:
        return "above 2.5 lakh"
    if "1" in s and "2.5" in s:
        return "1 to 2.5 lakh"
    return s


def normalize_checkbox_count(val: Any) -> str:
    """Normalize checkbox count to a single digit string (0-4)."""
    if val is None:
        return "0"
    s = str(val).strip().lower().rstrip(".,;!")
    word_map = {
        "zero": "0", "none": "0", "nil": "0",
        "one": "1", "two": "2", "three": "3", "four": "4"
    }
    if s in word_map:
        return word_map[s]
    digits = re.findall(r"\d+", s)
    if digits:
        return str(int(digits[0]))
    return s


def normalize_field_location(val: Any) -> str:
    """
    Normalize field-below-applicant-name answer.
    Now answers are field labels (e.g. "Father's Name", "Category"),
    so we normalize to canonical lowercase stripped form for matching.
    """
    if val is None:
        return ""
    s = str(val).strip().lower().rstrip(".,;!")
    # Canonical mappings for common responses
    aliases = {
        "father's name": "father's name",
        "fathers name": "father's name",
        "father name": "father's name",
        "category": "category",
        "date of application": "date of application",
        "annual income": "annual income",
        "bank name": "bank name",
        "account holder name": "account holder name",
        "account holder": "account holder name",
        "applicant name": "applicant name",
    }
    for alias, canonical in aliases.items():
        if alias in s:
            return canonical
    return s


def normalize_answer(answer: Any, q_type: str) -> Any:
    """Normalize an answer based on question type."""
    t = q_type.lower()
    if t == "income":
        return normalize_income(answer)
    elif t == "date":
        return normalize_date(answer)
    elif t in ["signature", "consistency"]:
        return normalize_signature(answer)
    elif t == "category":
        return normalize_category(answer)
    elif t == "checkbox":
        return normalize_checkboxes(answer)
    elif t == "income_band":
        return normalize_income_band(answer)
    elif t == "checkbox_count":
        return normalize_checkbox_count(answer)
    elif t == "field_location":
        return normalize_field_location(answer)
    return str(answer).strip().lower()


def is_answer_correct(expected: Any, model_answer: Any, q_type: str) -> Tuple[bool, Any, Any]:
    """
    Compare expected and model answer after normalization.
    Returns (is_correct, norm_expected, norm_pred).
    """
    norm_exp = normalize_answer(expected, q_type)
    norm_pred = normalize_answer(model_answer, q_type)

    if q_type.lower() == "checkbox":
        # Set comparison: handle minor string variants
        # e.g. "bonafide student certificate attached" vs "bonafide student certificate"
        exp_set = norm_exp
        pred_set = norm_pred
        if exp_set == pred_set:
            return True, sorted(list(exp_set)), sorted(list(pred_set))

        # Check for fuzzy subset / substring matching across items
        if len(exp_set) == len(pred_set):
            matched_all = True
            for e_item in exp_set:
                found = any(e_item in p_item or p_item in e_item for p_item in pred_set)
                if not found:
                    matched_all = False
                    break
            if matched_all:
                return True, sorted(list(exp_set)), sorted(list(pred_set))

        return False, sorted(list(exp_set)), sorted(list(pred_set))

    is_correct = (norm_exp == norm_pred)
    return is_correct, norm_exp, norm_pred


def compute_scores(raw_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute comprehensive accuracy statistics, breakdowns, and error logs.
    Severity weighting: critical = 3x, minor = 1x.
    """
    total_items = len(raw_data)
    total_score = 0
    total_weighted_score = 0.0
    total_weight = 0.0

    by_degradation: Dict[int, Dict[str, float]] = {
        lvl: {"total": 0, "correct": 0, "weighted_score": 0.0, "total_weight": 0.0}
        for lvl in [0, 1, 2, 3]
    }
    by_layout: Dict[int, Dict[str, float]] = {
        lid: {"total": 0, "correct": 0, "weighted_score": 0.0, "total_weight": 0.0}
        for lid in [1, 2, 3]
    }
    by_type: Dict[str, Dict[str, float]] = {}
    by_severity: Dict[str, Dict[str, float]] = {
        "critical": {"total": 0, "correct": 0},
        "minor": {"total": 0, "correct": 0},
    }

    # Matrix: breakdown of accuracy by (question_type, degradation_level)
    type_degradation_matrix: Dict[str, Dict[int, Dict[str, int]]] = {}

    errors_list: List[Dict[str, Any]] = []

    for item in raw_data:
        q_type = item["type"]
        severity = item["severity"].lower()
        weight = 3.0 if severity == "critical" else 1.0
        degradation = int(item["degradation_level"])
        layout_id = int(item["layout_id"])

        correct, norm_exp, norm_pred = is_answer_correct(
            expected=item["expected_answer"],
            model_answer=item["model_answer"],
            q_type=q_type,
        )

        score = 1 if correct else 0
        total_score += score
        total_weighted_score += score * weight
        total_weight += weight

        # Degradation breakdown
        if degradation in by_degradation:
            by_degradation[degradation]["total"] += 1
            by_degradation[degradation]["correct"] += score
            by_degradation[degradation]["weighted_score"] += score * weight
            by_degradation[degradation]["total_weight"] += weight

        # Layout breakdown
        if layout_id in by_layout:
            by_layout[layout_id]["total"] += 1
            by_layout[layout_id]["correct"] += score
            by_layout[layout_id]["weighted_score"] += score * weight
            by_layout[layout_id]["total_weight"] += weight

        # Type breakdown
        if q_type not in by_type:
            by_type[q_type] = {"total": 0, "correct": 0, "weighted_score": 0.0, "total_weight": 0.0}
        by_type[q_type]["total"] += 1
        by_type[q_type]["correct"] += score
        by_type[q_type]["weighted_score"] += score * weight
        by_type[q_type]["total_weight"] += weight

        # Matrix: question_type x degradation_level
        if q_type not in type_degradation_matrix:
            type_degradation_matrix[q_type] = {
                lvl: {"total": 0, "correct": 0} for lvl in [0, 1, 2, 3]
            }
        type_degradation_matrix[q_type][degradation]["total"] += 1
        type_degradation_matrix[q_type][degradation]["correct"] += score

        # Severity breakdown
        if severity in by_severity:
            by_severity[severity]["total"] += 1
            by_severity[severity]["correct"] += score

        # Error log
        if not correct:
            errors_list.append({
                "sample_id": item.get("sample_id"),
                "image_path": item.get("image_path"),
                "layout_id": layout_id,
                "degradation_level": degradation,
                "question": item.get("question"),
                "type": q_type,
                "severity": severity,
                "expected": item.get("expected_answer"),
                "got": item.get("model_answer"),
                "norm_expected": norm_exp,
                "norm_got": norm_pred,
            })

    plain_accuracy = (total_score / total_items) if total_items > 0 else 0.0
    weighted_accuracy = (total_weighted_score / total_weight) if total_weight > 0 else 0.0

    # Format percentages in breakdown dictionaries
    degradation_summary = {}
    for lvl, d in by_degradation.items():
        tot = d["total"]
        cor = d["correct"]
        acc = (cor / tot) if tot > 0 else 0.0
        w_acc = (d["weighted_score"] / d["total_weight"]) if d["total_weight"] > 0 else 0.0
        degradation_summary[f"level_{lvl}"] = {
            "level": lvl,
            "total": tot,
            "correct": int(cor),
            "plain_accuracy": round(acc, 4),
            "weighted_accuracy": round(w_acc, 4),
        }

    layout_summary = {}
    for lid, d in by_layout.items():
        tot = d["total"]
        cor = d["correct"]
        acc = (cor / tot) if tot > 0 else 0.0
        w_acc = (d["weighted_score"] / d["total_weight"]) if d["total_weight"] > 0 else 0.0
        layout_summary[f"layout_{lid}"] = {
            "layout_id": lid,
            "total": tot,
            "correct": int(cor),
            "plain_accuracy": round(acc, 4),
            "weighted_accuracy": round(w_acc, 4),
        }

    type_summary = {}
    for qt, d in by_type.items():
        tot = d["total"]
        cor = d["correct"]
        acc = (cor / tot) if tot > 0 else 0.0
        type_summary[qt] = {
            "type": qt,
            "total": tot,
            "correct": int(cor),
            "accuracy": round(acc, 4),
        }

    severity_summary = {}
    for sev, d in by_severity.items():
        tot = d["total"]
        cor = d["correct"]
        acc = (cor / tot) if tot > 0 else 0.0
        severity_summary[sev] = {
            "severity": sev,
            "total": tot,
            "correct": int(cor),
            "accuracy": round(acc, 4),
        }

    matrix_summary = {}
    for qt, lvls in type_degradation_matrix.items():
        matrix_summary[qt] = {}
        for lvl, counts in lvls.items():
            tot = counts["total"]
            cor = counts["correct"]
            acc = (cor / tot) if tot > 0 else 0.0
            matrix_summary[qt][str(lvl)] = {
                "total": tot,
                "correct": cor,
                "accuracy": round(acc, 4),
            }

    return {
        "summary": {
            "total_questions": total_items,
            "total_correct": total_score,
            "plain_accuracy": round(plain_accuracy, 4),
            "weighted_accuracy": round(weighted_accuracy, 4),
            "total_errors": len(errors_list),
        },
        "by_degradation": degradation_summary,
        "by_layout": layout_summary,
        "by_type": type_summary,
        "by_severity": severity_summary,
        "type_by_degradation_matrix": matrix_summary,
        "errors": errors_list,
    }


def score_file(raw_file_path: str, out_file_path: Optional[str] = None) -> Path:
    """Score a raw evaluation JSON file and save scores JSON."""
    raw_p = Path(raw_file_path)
    if not raw_p.is_absolute():
        raw_p = PROJECT_ROOT / raw_p

    if not raw_p.exists():
        raise FileNotFoundError(f"Raw answers file not found at {raw_p}")

    with open(raw_p, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    print(f"Scoring {len(raw_data)} answers from: {raw_p.resolve()}")
    scores = compute_scores(raw_data)

    if out_file_path is None:
        # e.g. results/mock_mock-multimodal-v1_raw.json -> results/mock_mock-multimodal-v1_scores.json
        name = raw_p.stem
        if name.endswith("_raw"):
            name = name[:-4]
        out_p = raw_p.parent / f"{name}_scores.json"
    else:
        out_p = Path(out_file_path)
        if not out_p.is_absolute():
            out_p = PROJECT_ROOT / out_p

    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2, ensure_ascii=False)

    summary = scores["summary"]
    print(f"\n--- Evaluation Results ---")
    print(f"  Plain Accuracy:    {summary['plain_accuracy']*100:.2f}% ({summary['total_correct']}/{summary['total_questions']})")
    print(f"  Weighted Accuracy: {summary['weighted_accuracy']*100:.2f}% (Critical=3x, Minor=1x)")
    print(f"  Total Errors:      {summary['total_errors']}")
    print(f"  Scores Saved:      {out_p.resolve()}\n")

    return out_p


def main():
    parser = argparse.ArgumentParser(description="Score multimodal model answers against ground-truth")
    parser.add_argument("--raw", type=str, required=True, help="Path to raw answers JSON file")
    parser.add_argument("--out", type=str, default=None, help="Output path for scores JSON")
    args = parser.parse_args()

    score_file(args.raw, args.out)


if __name__ == "__main__":
    main()
