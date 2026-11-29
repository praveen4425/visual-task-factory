"""
Report Generator for Multimodal Form Evaluation.
Generates:
1. results/report.md: Comprehensive markdown report with summary, breakdowns, benchmark validity table, and error examples.
2. results/accuracy_by_degradation.png: High-resolution Matplotlib bar chart across all 9 question types and degradation levels 0-3.
"""

import argparse
import glob
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def generate_accuracy_chart(scores_data: Dict[str, Any], chart_out_path: Path, model_name: str = ""):
    """
    Generate high-resolution bar chart: one bar group per question type across degradation levels 0-3.
    Supports all 9 question types with clean spacing and readable typography.
    """
    matrix = scores_data.get("type_by_degradation_matrix", {})
    if not matrix:
        print("[Warning] No type_by_degradation_matrix found in scores. Skipping chart.")
        return

    q_types = sorted(list(matrix.keys()))
    degradation_levels = [0, 1, 2, 3]
    level_labels = ["Level 0 (Clean)", "Level 1 (Slight)", "Level 2 (Medium)", "Level 3 (Heavy)"]
    colors = ["#1e40af", "#0284c7", "#f59e0b", "#dc2626"]

    # Prepare data arrays: (num_levels, num_types)
    data = []
    for lvl in degradation_levels:
        row = []
        for qt in q_types:
            acc = matrix[qt].get(str(lvl), {}).get("accuracy", 0.0)
            row.append(acc * 100.0)
        data.append(row)

    x = np.arange(len(q_types))
    width = 0.18

    fig, ax = plt.subplots(figsize=(14, 6.5), dpi=220)

    for i, (lvl_data, label, color) in enumerate(zip(data, level_labels, colors)):
        offset = (i - 1.5) * width
        rects = ax.bar(x + offset, lvl_data, width, label=label, color=color, edgecolor="black", linewidth=0.5)
        for rect in rects:
            height = rect.get_height()
            if height > 0:
                ax.annotate(
                    f"{height:.0f}%",
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    fontweight="bold",
                )

    title_suffix = f" - Model: {model_name}" if model_name else ""
    ax.set_title(f"Visual Document QA Accuracy by Question Type across Degradation Levels{title_suffix}", fontsize=13, fontweight="bold", pad=14)
    ax.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Question Type", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    formatted_labels = [qt.replace("_", " ").title() for qt in q_types]
    ax.set_xticklabels(formatted_labels, fontsize=9.5, fontweight="bold", rotation=15, ha="right")
    ax.set_ylim(0, 125)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", frameon=True, fontsize=9.5)

    plt.tight_layout()
    chart_out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(chart_out_path)
    plt.close()
    print(f"Saved accuracy chart: {chart_out_path.resolve()}")


def _is_model_batched(model_key: str, out_dir: Path) -> bool:
    """Detect whether a model evaluation was executed in batched mode via _meta.json."""
    meta_file = out_dir / f"{model_key}_meta.json"
    if meta_file.exists():
        try:
            with open(meta_file, "r", encoding="utf-8") as mf:
                return bool(json.load(mf).get("batched", False))
        except Exception:
            return False
    return False


def generate_markdown_report(
    models_scores: List[Tuple[str, Dict[str, Any]]],
    report_out_path: Path,
    validity_data: Optional[Dict[str, Any]] = None,
):
    """
    Generate markdown report from real evaluation scores (never mixing mock into main tables),
    including weighted formula, model status table, data-only Findings, shortcut validity,
    and costliest error gallery.
    """
    report_out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []

    primary_name, primary_score = models_scores[0]
    is_mock = "mock" in primary_name.lower()
    primary_batched = _is_model_batched(primary_name, report_out_path.parent)
    total_q = primary_score["summary"]["total_questions"]
    num_forms = total_q // 9 if total_q % 9 == 0 else total_q
    clean_model = primary_name.split("_", 1)[1] if "_" in primary_name else primary_name

    if not is_mock:
        mode_str = "batched mode" if primary_batched else "single-question mode"
        lines.append(f"**REAL DATA: {clean_model}, {mode_str}, {num_forms} forms, {total_q} questions**\n")
    else:
        lines.append("> [!NOTE]")
        lines.append("> **MOCK DATA - not real findings**: Evaluated using the deterministic mock model provider for pipeline validation without external API calls.\n")

    lines.append("# Multimodal Document Comprehension Evaluation Report\n")
    lines.append("Evaluation and benchmarking of vision AI models on synthetic bilingual (Hindi + English) benefit application forms.\n")

    # 1. Summary Comparison & Model Status
    lines.append("## 1. Executive Summary & Model Status\n")
    primary_tag = " *(batched: all questions of a form in one request)*" if ((not is_mock) and primary_batched) else ""
    lines.append(f"**Primary Evaluated Model**: `{primary_name}`{primary_tag}\n")
    lines.append(
        "**Weighted Accuracy Formula**: "
        "`WeightedAccuracy = 1 - sum(w_i * e_i) / sum(w_i)` "
        "(`w_i = 3` for critical types, `w_i = 1` for minor types, `e_i = 1` if wrong else `0`).\n"
    )
    lines.append("| Model Name | Total Questions | Correct | Errors | Plain Accuracy | Weighted Accuracy (Critical=3x) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")

    for model_name, s in models_scores:
        sum_data = s["summary"]
        tot = sum_data["total_questions"]
        cor = sum_data["total_correct"]
        err = sum_data["total_errors"]
        p_acc = sum_data["plain_accuracy"] * 100.0
        w_acc = sum_data["weighted_accuracy"] * 100.0
        is_real = "mock" not in model_name.lower()
        batched_note = " (batched: all questions of a form in one request)" if (is_real and _is_model_batched(model_name, report_out_path.parent)) else ""
        lines.append(f"| **{model_name}**{batched_note} | {tot} | {cor} | {err} | **{p_acc:.2f}%** | **{w_acc:.2f}%** |")
    lines.append("")

    if not is_mock:
        lines.append("### Model Integration Status\n")
        lines.append("| Provider | Status | Scope / Notes |")
        lines.append("| :--- | :--- | :--- |")
        lines.append(f"| **Gemini (`{clean_model}`)** | **Tested (Real)** | Evaluated on {num_forms} forms ({total_q} questions), {mode_str} |")
        lines.append("| **OpenAI** | **Supported (Not Evaluated)** | Provider integration in `evaluate/models.py`; not evaluated in this run |")
        lines.append("| **Anthropic** | **Supported (Not Evaluated)** | Provider integration in `evaluate/models.py`; not evaluated in this run |")
        lines.append("| **Mock (`mock-multimodal-v1`)** | **Offline Testing Only** | Separate mock artifacts only; never mixed into real tables |")
        lines.append("")

        # Actual-numbers-only Findings section
        by_deg = primary_score.get("by_degradation", {})
        l0 = by_deg.get("level_0", {})
        l3 = by_deg.get("level_3", {})
        l0_p, l3_p = l0.get("plain_accuracy", 0.0) * 100.0, l3.get("plain_accuracy", 0.0) * 100.0
        l0_w, l3_w = l0.get("weighted_accuracy", 0.0) * 100.0, l3.get("weighted_accuracy", 0.0) * 100.0

        by_type = primary_score.get("by_type", {})
        sorted_types = sorted(by_type.items(), key=lambda kv: kv[1].get("accuracy", 0.0))
        weakest_qt, weakest_info = sorted_types[0]
        strongest_acc = max(v.get("accuracy", 0.0) for v in by_type.values())
        strongest_qts = [k for k, v in by_type.items() if v.get("accuracy", 0.0) == strongest_acc]

        plain_pct = primary_score["summary"]["plain_accuracy"] * 100.0
        weighted_pct = primary_score["summary"]["weighted_accuracy"] * 100.0
        gap_pp = weighted_pct - plain_pct

        lines.append("## Findings (Actual Measured Numbers Only)\n")
        lines.append(
            f"> **Sample Size Caveat:** These findings come from **{num_forms} forms ({total_q} questions)** "
            f"evaluated with one model (`{clean_model}`). Because {num_forms} forms is a small sample "
            f"({num_forms // 4} forms per degradation level), single-question errors noticeably affect percentages.\n"
        )
        lines.append(
            f"- **Scan Level 0 vs. Level 3:** Level 0 (clean) scored **{l0_p:.2f}%** plain / **{l0_w:.2f}%** weighted "
            f"({l0.get('correct', 0)}/{l0.get('total', 0)}), while Level 3 (heavy scan damage) scored "
            f"**{l3_p:.2f}%** plain / **{l3_w:.2f}%** weighted ({l3.get('correct', 0)}/{l3.get('total', 0)}) — "
            f"a delta of **{l3_p - l0_p:+.2f} pp** plain ({l3_w - l0_w:+.2f} pp weighted)."
        )
        lines.append(
            f"- **Strongest Question Types:** {', '.join(f'`{q}`' for q in strongest_qts)} achieved "
            f"**{strongest_acc*100:.2f}%** accuracy."
        )
        lines.append(
            f"- **Weakest Question Type:** `{weakest_qt}` scored **{weakest_info.get('accuracy', 0.0)*100:.2f}%** "
            f"({weakest_info.get('correct', 0)}/{weakest_info.get('total', 0)})."
        )
        lines.append(
            f"- **Plain vs. Weighted Gap:** Weighted accuracy (**{weighted_pct:.2f}%**) differs from plain accuracy "
            f"(**{plain_pct:.2f}%**) by **{gap_pp:+.2f} pp** because critical items (`3x`) achieved "
            f"**{primary_score.get('by_severity', {}).get('critical', {}).get('accuracy', 0.0)*100:.2f}%** "
            f"({primary_score.get('by_severity', {}).get('critical', {}).get('correct', 0)}/"
            f"{primary_score.get('by_severity', {}).get('critical', {}).get('total', 0)}) vs. "
            f"**{primary_score.get('by_severity', {}).get('minor', {}).get('accuracy', 0.0)*100:.2f}%** on minor items (`1x`)."
        )
        if validity_data:
            cov = validity_data.get("samples_covered", num_forms)
            req = validity_data.get("samples_requested", num_forms)
            flagged = [
                f"`{t['type']}` ({t['validity']})"
                for t in validity_data.get("summary_table", [])
                if t.get("validity") != "VALID"
            ]
            flag_str = ", ".join(flagged) if flagged else "None (0 question types flagged as SHORTCUT RISKY or MODERATE)"
            lines.append(
                f"- **Blind-Check Flags ({cov}/{req} forms covered):** Overall blind accuracy **{validity_data['overall']['blind_accuracy']*100:.1f}%** "
                f"vs. vision **{validity_data['overall']['vision_accuracy']*100:.1f}%** "
                f"(visual lift **+{validity_data['overall']['visual_lift']*100:.1f}%**). Flagged types: {flag_str}."
            )
        lines.append("")

    # 2. Benchmark Validity & Shortcut Check Table
    if validity_data:
        lines.append("## 2. Benchmark Validity & Language Prior Check (No-Image Run)\n")
        cov = validity_data.get("samples_covered", "-")
        req = validity_data.get("samples_requested", "-")
        lines.append(
            f"Comparing vision-enabled model accuracy against blind / no-image questioning "
            f"(forms covered: **{cov}/{req}**) and random guessing baseline:\n"
        )
        lines.append(f"- **Overall Blind Accuracy (No Image)**: {validity_data['overall']['blind_accuracy']*100:.1f}%")
        lines.append(f"- **Overall Vision Accuracy**: {validity_data['overall']['vision_accuracy']*100:.1f}%")
        lines.append(f"- **Overall Visual Lift ($\\Delta$)**: +{validity_data['overall']['visual_lift']*100:.1f}%")
        lines.append(f"- **Overall Benchmark Status**: **{validity_data['overall']['overall_validity']}**\n")

        lines.append("| Question Type | Random Baseline | Blind / No-Image Acc | Vision Acc | Visual Lift ($\\Delta$) | Validity Verdict |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :--- |")

        for item in validity_data.get("summary_table", []):
            qt = item["type"].replace("_", " ").title()
            rb = f"{item['random_baseline']*100:.1f}%"
            blind = f"{item['blind_accuracy']*100:.1f}%"
            vis = f"{item['vision_accuracy']*100:.1f}%"
            lift_val = item["visual_lift"] * 100.0
            lift = f"{'+' if lift_val >= 0 else ''}{lift_val:.1f}%"
            verd = item["validity"]
            lines.append(f"| **{qt}** | {rb} | {blind} | {vis} | {lift} | `{verd}` |")
        lines.append("\n")

    # 3. Degradation Breakdown
    lines.append("## 3. Breakdown by Phone Scan Degradation Level\n")
    lines.append("| Degradation Level | Description | Questions | Correct | Plain Accuracy | Weighted Accuracy |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")

    deg_descs = {
        0: "Clean original document",
        1: "Slight blur + small rotation",
        2: "Uneven shadow + medium blur + JPEG compression",
        3: "Low light + fold line + sensor noise + heavy compression",
    }
    for lvl in range(4):
        key = f"level_{lvl}"
        deg_info = primary_score.get("by_degradation", {}).get(key, {})
        tot = deg_info.get("total", 0)
        cor = deg_info.get("correct", 0)
        p_acc = deg_info.get("plain_accuracy", 0.0) * 100.0
        w_acc = deg_info.get("weighted_accuracy", 0.0) * 100.0
        desc = deg_descs.get(lvl, "")
        lines.append(f"| **Level {lvl}** | {desc} | {tot} | {cor} | {p_acc:.2f}% | {w_acc:.2f}% |")
    lines.append("\n")

    # 4. Layout Breakdown
    lines.append("## 4. Breakdown by Form Layout Style\n")
    lines.append("| Layout ID | Layout Style | Questions | Correct | Plain Accuracy | Weighted Accuracy |")
    lines.append("| :---: | :--- | :---: | :---: | :---: | :---: |")

    layout_names = {
        1: "Boxed Grid Form (Classical structured blocks)",
        2: "Tabular Ledger Form (Formal ledger register)",
        3: "Modern Two-Column Card Form (Split panels & cards)",
    }
    for lid in [1, 2, 3]:
        key = f"layout_{lid}"
        lay_info = primary_score.get("by_layout", {}).get(key, {})
        tot = lay_info.get("total", 0)
        cor = lay_info.get("correct", 0)
        p_acc = lay_info.get("plain_accuracy", 0.0) * 100.0
        w_acc = lay_info.get("weighted_accuracy", 0.0) * 100.0
        lname = layout_names.get(lid, f"Layout {lid}")
        lines.append(f"| **{lid}** | {lname} | {tot} | {cor} | {p_acc:.2f}% | {w_acc:.2f}% |")
    lines.append("\n")

    # 5. Question Type Breakdown (All 9 types)
    lines.append("## 5. Breakdown by Question Type (9 Types)\n")
    lines.append("| Question Type | Nature / Reasoning | Severity | Total Questions | Correct | Accuracy |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")

    critical_types = {"income", "date", "checkbox", "signature", "consistency", "income_band", "checkbox_count"}
    type_descriptions = {
        "checkbox": "Ticked checkbox identification",
        "income": "Numeric annual income extraction",
        "signature": "Applicant signature presence detection",
        "category": "Social category classification",
        "date": "Application date extraction",
        "consistency": "Applicant vs Account holder matching",
        "income_band": "Income threshold bracket reasoning",
        "checkbox_count": "Count of ticked verification boxes",
        "field_location": "Nearest field directly below Applicant Name",
    }

    for qt, qinfo in primary_score.get("by_type", {}).items():
        tot = qinfo.get("total", 0)
        cor = qinfo.get("correct", 0)
        acc = qinfo.get("accuracy", 0.0) * 100.0
        sev = "Critical (3x)" if qt in critical_types else "Minor (1x)"
        nature = type_descriptions.get(qt, "Visual reasoning")
        formatted_qt = qt.replace("_", " ").title()
        lines.append(f"| **{formatted_qt}** | {nature} | {sev} | {tot} | {cor} | **{acc:.2f}%** |")
    lines.append("\n")

    # 6. Severity Breakdown
    lines.append("## 6. Breakdown by Error Severity\n")
    lines.append("| Severity Level | Weight | Total Items | Correct | Accuracy |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for sev in ["critical", "minor"]:
        sinfo = primary_score.get("by_severity", {}).get(sev, {})
        tot = sinfo.get("total", 0)
        cor = sinfo.get("correct", 0)
        acc = sinfo.get("accuracy", 0.0) * 100.0
        w_str = "3x weight" if sev == "critical" else "1x weight"
        lines.append(f"| **{sev.capitalize()}** | {w_str} | {tot} | {cor} | **{acc:.2f}%** |")
    lines.append("\n")

    # 7. Error Gallery (8 costliest errors: critical 3x first, then minor 1x)
    lines.append("## 7. Error Gallery (Costliest Errors, up to 8)\n")
    errors = primary_score.get("errors", [])
    if errors:
        cost_sorted = sorted(
            errors,
            key=lambda e: (0 if str(e.get("severity", "")).lower() == "critical" else 1, e.get("sample_id", 0)),
        )[:8]
        lines.append("| # | Sample ID | Image File | Question | Severity | Expected | Model Answer |")
        lines.append("| :---: | :---: | :--- | :--- | :---: | :--- | :--- |")
        for i, err in enumerate(cost_sorted, start=1):
            sid = err.get("sample_id", "-")
            img_name = Path(str(err.get("image_path", ""))).name or "-"
            q_txt = str(err.get("question", "-"))
            sev = "critical (3x)" if str(err.get("severity", "")).lower() == "critical" else "minor (1x)"
            exp = str(err.get("expected", ""))
            got = str(err.get("got", ""))
            lines.append(f"| {i} | {sid} | `{img_name}` | {q_txt} | {sev} | `{exp}` | `{got}` |")
    else:
        lines.append("No errors recorded (100% accuracy)!\n")

    lines.append("\n---\n")
    lines.append("Report automatically generated by `evaluate/report.py`.\n")

    with open(report_out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Saved markdown report: {report_out_path.resolve()}")


def generate_reports(
    scores_paths: Optional[List[str]] = None,
    out_dir: str = "results",
):
    """Process score files and produce report.md and accuracy_by_degradation.png."""
    out_p = Path(out_dir)
    if not out_p.is_absolute():
        out_p = PROJECT_ROOT / out_p
    out_p.mkdir(parents=True, exist_ok=True)

    files_to_load = []
    if scores_paths:
        for p in scores_paths:
            resolved = Path(p)
            if not resolved.is_absolute():
                resolved = PROJECT_ROOT / resolved
            if resolved.exists():
                files_to_load.append(resolved)
    else:
        pattern = str(out_p / "*_scores.json")
        all_found = [Path(f) for f in sorted(glob.glob(pattern))]
        real_only = [fp for fp in all_found if "mock" not in fp.name.lower()]
        # Never mix mock results into real main tables; use real scores whenever available
        files_to_load = real_only if real_only else all_found

    if not files_to_load:
        raise FileNotFoundError(f"No score files found to generate report in {out_p.resolve()}")

    models_scores = []
    for fp in files_to_load:
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)
        name = fp.stem.replace("_scores", "")
        models_scores.append((name, data))

    # Check for shortcut_validity.json (only apply to real report if provider matches real or mock if mock)
    validity_data = None
    is_primary_mock = "mock" in models_scores[0][0].lower()
    validity_file = out_p / ("mock_shortcut_validity.json" if is_primary_mock and (out_p / "mock_shortcut_validity.json").exists() else "shortcut_validity.json")
    if validity_file.exists():
        try:
            with open(validity_file, "r", encoding="utf-8") as vf:
                cand_val = json.load(vf)
            val_is_mock = "mock" in str(cand_val.get("provider", "")).lower()
            if val_is_mock == is_primary_mock:
                validity_data = cand_val
        except Exception:
            validity_data = None

    # Generate report.md (and keep mock output in mock_report.md when real scores exist)
    report_file = out_p / "report.md"
    generate_markdown_report(models_scores, report_file, validity_data=validity_data)

    # Generate accuracy chart for the primary evaluated model
    primary_name, primary_data = models_scores[0]
    chart_file = out_p / "accuracy_by_degradation.png"
    generate_accuracy_chart(primary_data, chart_file, model_name=primary_name)

    # If real report was generated and separate mock scores exist, emit mock_report.md separately
    if not is_primary_mock:
        mock_scores_files = [Path(f) for f in sorted(glob.glob(str(out_p / "mock_*_scores.json")))]
        if mock_scores_files:
            mock_models = []
            for mfp in mock_scores_files:
                with open(mfp, "r", encoding="utf-8") as mf:
                    mock_models.append((mfp.stem.replace("_scores", ""), json.load(mf)))
            mock_val = None
            mock_vf = out_p / "mock_shortcut_validity.json"
            if mock_vf.exists():
                try:
                    mock_val = json.loads(mock_vf.read_text(encoding="utf-8"))
                except Exception:
                    mock_val = None
            generate_markdown_report(mock_models, out_p / "mock_report.md", validity_data=mock_val)


def main():
    """Parse CLI arguments and generate markdown and chart reports from score JSONs."""
    parser = argparse.ArgumentParser(description="Generate evaluation report and charts")
    parser.add_argument("--scores", nargs="*", default=None, help="Path(s) to score JSON files")
    parser.add_argument("--out", type=str, default="results", help="Directory to save report and charts")
    args = parser.parse_args()

    generate_reports(scores_paths=args.scores, out_dir=args.out)


if __name__ == "__main__":
    main()
