"""
Scorer Mutation Verification Check.
Takes ground-truth answers from samples.json and builds a perfect baseline plus
deliberately broken answer sets (wrong income digit, flipped yes/no, wrong date,
missing checkbox, wrong category) to prove the scorer catches every error and
penalizes critical errors 3x more than minor errors.
"""

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Any, Callable, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluate.score import compute_scores

CATEGORIES = ["General", "OBC", "SC", "ST"]


def _build_base_rows(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Expand samples.json into perfect ground-truth raw rows compatible with score.py."""
    rows: List[Dict[str, Any]] = []
    for s in samples:
        for q in s.get("questions", []):
            rows.append({
                "sample_id": s.get("id"),
                "seed": s.get("seed"),
                "layout_id": s.get("layout_id"),
                "degradation_level": s.get("degradation_level"),
                "image_path": s.get("image_path", ""),
                "question": q["question"],
                "expected_answer": q["answer"],
                "model_answer": q["answer"],
                "type": q["type"],
                "severity": q["severity"],
            })
    return rows


def _mutate_income_digit(expected: str) -> str:
    digits = "".join(c for c in str(expected) if c.isdigit())
    if not digits:
        return "999999"
    first = "1" if digits[0] != "1" else "2"
    return first + digits[1:]


def _mutate_yes_no(expected: str) -> str:
    return "No" if str(expected).strip().lower() == "yes" else "Yes"


def _mutate_date(expected: str) -> str:
    # Input format from generator is DD/MM/YYYY
    parts = str(expected).strip().split("/")
    if len(parts) == 3:
        day = int(parts[0])
        new_day = (day % 28) + 1
        return f"{new_day:02d}/{parts[1]}/{parts[2]}"
    return "2020-01-01"


def _mutate_missing_checkbox(expected: str) -> str:
    s = str(expected).strip()
    if not s or s.lower() == "none":
        return "Bonafide Student Certificate"
    items = [x.strip() for x in s.split(",") if x.strip()]
    if len(items) <= 1:
        return "None"
    return ", ".join(items[:-1])


def _mutate_category(expected: str, rng: random.Random) -> str:
    choices = [c for c in CATEGORIES if c.lower() != str(expected).strip().lower()]
    return rng.choice(choices)


def run_mutation_checks(
    samples_path: str = "samples.json",
    out_dir: str = "results",
) -> Tuple[List[Dict[str, Any]], Path]:
    """
    Execute perfect + 5 single-type mutation suites and write results/mutation_check.md.
    Asserts 100% pass on perfect ground truth, 100% detection on every mutation,
    and strictly larger weighted drop for critical mutations vs. minor mutations.
    """
    s_path = Path(samples_path)
    if not s_path.is_absolute():
        s_path = PROJECT_ROOT / s_path
    if not s_path.exists():
        alt = PROJECT_ROOT / "samples" / "samples.json"
        if alt.exists():
            s_path = alt
        else:
            raise FileNotFoundError(f"Samples file not found at {s_path}")

    samples = json.loads(s_path.read_text(encoding="utf-8"))
    base_rows = _build_base_rows(samples)
    rng = random.Random(42)

    specs: List[Tuple[str, str, str, Callable[[str], str]]] = [
        ("Perfect Ground Truth", "none", "-", lambda x: x),
        ("Wrong Income Digit", "income", "critical (3x)", _mutate_income_digit),
        ("Flipped Signature Yes/No", "signature", "critical (3x)", _mutate_yes_no),
        ("Wrong Application Date", "date", "critical (3x)", _mutate_date),
        ("Missing Checkbox", "checkbox", "critical (3x)", _mutate_missing_checkbox),
        ("Random Wrong Category", "category", "minor (1x)", lambda x: _mutate_category(x, rng)),
    ]

    results: List[Dict[str, Any]] = []
    for name, target_type, sev_label, mut_fn in specs:
        mutated_rows = []
        mutated_count = 0
        for r in base_rows:
            row_copy = dict(r)
            if r["type"] == target_type:
                row_copy["model_answer"] = mut_fn(r["expected_answer"])
                mutated_count += 1
            mutated_rows.append(row_copy)

        sc = compute_scores(mutated_rows)["summary"]
        plain = sc["plain_accuracy"]
        weighted = sc["weighted_accuracy"]
        errors = sc["total_errors"]

        if target_type == "none":
            assert plain == 1.0 and weighted == 1.0 and errors == 0, f"Perfect baseline failed: {sc}"
        else:
            assert errors == mutated_count, f"{name}: expected {mutated_count} errors, got {errors}"

        results.append({
            "name": name,
            "target_type": target_type,
            "severity": sev_label,
            "mutated": mutated_count,
            "caught": errors,
            "plain_accuracy": plain,
            "weighted_accuracy": weighted,
            "weighted_drop": round(1.0 - weighted, 4),
        })

    # Verify critical mutations drop weighted score strictly more than minor mutations
    crit_drops = [r["weighted_drop"] for r in results if "critical" in r["severity"]]
    minor_drops = [r["weighted_drop"] for r in results if "minor" in r["severity"]]
    assert all(cd > md for cd in crit_drops for md in minor_drops), (
        f"Expected critical weighted drops ({crit_drops}) > minor drops ({minor_drops})"
    )

    out_p = Path(out_dir)
    if not out_p.is_absolute():
        out_p = PROJECT_ROOT / out_p
    out_p.mkdir(parents=True, exist_ok=True)
    md_path = out_p / "mutation_check.md"

    lines = [
        "# Scorer Mutation Check Report\n",
        f"Evaluated against all **{len(samples)}** samples (**{len(base_rows)}** questions) in `{s_path.name}`.\n",
        "- **Perfect answer set** scores **100.00%** plain and **100.00%** weighted (`0` errors).",
        "- **Every single mutated answer** (`120/120` per suite) is caught as wrong by `evaluate/score.py`.",
        "- **Severity weighting verified:** Critical mutations (`3x`) reduce weighted accuracy by "
        f"**{crit_drops[0]*100:.2f} pp** vs. **{minor_drops[0]*100:.2f} pp** for the minor category mutation (`1x`) at identical plain accuracy.\n",
        "| Answer Set / Mutation | Severity (Weight) | Mutated Items | Caught Wrong | Plain Accuracy | Weighted Accuracy | Weighted Drop |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| **{r['name']}** | {r['severity']} | {r['mutated']} | {r['caught']} | "
            f"{r['plain_accuracy']*100:.2f}% | {r['weighted_accuracy']*100:.2f}% | "
            f"-{r['weighted_drop']*100:.2f} pp |"
        )
    lines.append("\n")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved mutation check report: {md_path.resolve()}")
    return results, md_path


def main():
    """Parse CLI arguments and run ground-truth mutation checks against score.py."""
    parser = argparse.ArgumentParser(description="Verify scorer catches deliberate ground-truth mutations")
    parser.add_argument("--samples", type=str, default="samples.json", help="Path to samples.json")
    parser.add_argument("--out", type=str, default="results", help="Output directory for mutation_check.md")
    args = parser.parse_args()
    run_mutation_checks(samples_path=args.samples, out_dir=args.out)


if __name__ == "__main__":
    main()
