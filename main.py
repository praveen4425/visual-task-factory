"""
Visual Task Factory - Main Generation and Evaluation Pipeline
Generates synthetic bilingual benefit form images, applies phone scan degradations,
generates deterministic QA ground truth from code, and runs model evaluations.
"""

import argparse
import json
from pathlib import Path
import sys

# Ensure root directory is on path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from generator.data import make_form_data
from generator.degrade import degrade
from generator.questions import generate_questions
from generator.render import render_form
from evaluate.run_models import run_evaluation
from evaluate.score import score_file
from evaluate.report import generate_reports
from evaluate.shortcut_check import run_shortcut_pipeline


def run_pipeline(n: int, out_dir: Path) -> Path:
    """
    Run pipeline to generate n samples with diverse layouts and degradation levels.
    Saves degraded images and field bounding box JSONs into out_dir.
    Writes samples.json metadata manifest.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_manifest = []

    print(f"Generating {n} synthetic samples in: {out_dir.resolve()}")

    for i in range(n):
        # Deterministic parameters
        seed = 1000 + i
        layout_id = (i % 3) + 1
        degradation_level = i % 4

        # 1. Generate fictional data
        data = make_form_data(seed, layout_id=layout_id)
        data["layout_id"] = layout_id

        # 2. Render base form layout
        img_filename = f"sample_{i+1:03d}.png"
        img_path = out_dir / img_filename
        clean_img, bboxes = render_form(data, layout_id=layout_id, out_path=str(img_path), seed=seed)

        # 3. Apply phone scan degradation
        degraded_img = degrade(clean_img, level=degradation_level, seed=seed)
        degraded_img.save(img_path)

        # 4. Generate deterministic questions from data dict + bbox geometry
        questions = generate_questions(data, bboxes=bboxes)

        sample_record = {
            "id": i + 1,
            "seed": seed,
            "image_path": str(img_path.resolve()),
            "bbox_path": str(img_path.with_suffix(".json").resolve()),
            "layout_id": layout_id,
            "degradation_level": degradation_level,
            "data": data,
            "questions": questions,
        }
        samples_manifest.append(sample_record)

        if (i + 1) % 10 == 0 or (i + 1) == n or n <= 15:
            print(
                f"  [{i+1:03d}/{n:03d}] Seed {seed:4d} | Layout {layout_id} | "
                f"Degradation L{degradation_level} -> {img_filename}"
            )

    # Save samples.json in out_dir
    manifest_path = out_dir / "samples.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(samples_manifest, f, indent=2, ensure_ascii=False)
    print(f"Saved manifest: {manifest_path.resolve()}")

    # Also save at project root if out_dir != project root
    root_manifest = ROOT_DIR / "samples.json"
    if root_manifest != manifest_path:
        with open(root_manifest, "w", encoding="utf-8") as f:
            json.dump(samples_manifest, f, indent=2, ensure_ascii=False)
        print(f"Saved manifest copy at root: {root_manifest.resolve()}")

    return manifest_path


def run_full_pipeline(
    n: int,
    samples_dir: Path,
    do_evaluate: bool = False,
    do_shortcut_check: bool = False,
    provider: str = "mock",
    model: str = None,
    limit: int = None,
    results_dir: Path = None,
):
    """Orchestrates generation followed by evaluation and shortcut check if requested."""
    # 1. Generate synthetic samples
    manifest_path = run_pipeline(n=n, out_dir=samples_dir)

    # 2. Optionally run evaluation
    if do_evaluate or do_shortcut_check:
        res_dir = results_dir or (ROOT_DIR / "results")
        print("\n" + "=" * 60)
        print("RUNNING MULTIMODAL EVALUATION PIPELINE")
        print("=" * 60)
        raw_file = run_evaluation(
            provider_name=provider,
            model_name=model,
            samples_path=str(manifest_path),
            limit=limit,
            out_dir=str(res_dir),
        )

        if raw_file and raw_file.exists():
            scores_file = score_file(str(raw_file))
            if do_shortcut_check:
                print("\n" + "=" * 60)
                print("RUNNING BENCHMARK SHORTCUT / VALIDITY CHECK")
                print("=" * 60)
                run_shortcut_pipeline(
                    provider=provider,
                    model=model,
                    samples_path=str(manifest_path),
                    limit=limit,
                    out_dir=str(res_dir),
                )
            generate_reports(scores_paths=[str(scores_file)], out_dir=str(res_dir))
        else:
            print("Evaluation was skipped or generated no output.")


def main():
    """Parse CLI arguments and run the form generation and evaluation pipeline."""
    parser = argparse.ArgumentParser(description="Visual Task Factory - Synthetic Document Pipeline & Evaluation")
    parser.add_argument("--n", type=int, default=12, help="Number of samples to generate (default: 12)")
    parser.add_argument("--out", type=str, default="samples", help="Output directory path (default: samples)")
    parser.add_argument("--evaluate", action="store_true", help="Run evaluation after generation")
    parser.add_argument("--shortcut-check", action="store_true", help="Run blind / no-image shortcut check")
    parser.add_argument("--provider", type=str, default="mock", choices=["mock", "gemini", "openai", "anthropic"], help="Model provider for evaluation")
    parser.add_argument("--model", type=str, default=None, help="Model name for evaluation")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples evaluated")
    parser.add_argument("--results", type=str, default="results", help="Directory to save evaluation results")
    args = parser.parse_args()

    docker_mount = Path("/app/out")
    if args.out == "samples" and args.results == "results" and docker_mount.is_dir():
        out_path = docker_mount / "samples"
        results_path = docker_mount / "results"
    else:
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = ROOT_DIR / out_path

        results_path = Path(args.results)
        if not results_path.is_absolute():
            results_path = ROOT_DIR / results_path

    run_full_pipeline(
        n=args.n,
        samples_dir=out_path,
        do_evaluate=args.evaluate,
        do_shortcut_check=args.shortcut_check,
        provider=args.provider,
        model=args.model,
        limit=args.limit,
        results_dir=results_path,
    )


if __name__ == "__main__":
    main()
