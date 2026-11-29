"""
Benchmark Shortcut and Language Prior Check.
Evaluates whether multimodal models can solve questions without visual input (blind / no-image run),
compares against theoretical random baselines, and determines benchmark validity via visual lift.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluate.models import (
    DEFAULT_MODELS,
    expand_batch_answers,
    get_provider,
    parse_batch_json,
)
from evaluate.run_models import RateLimitStop, _execute_with_retry, _is_valid_response
from evaluate.score import is_answer_correct

# Theoretical random guessing baselines for the 9 question types
THEORETICAL_BASELINES = {
    "signature": 0.5000,       # 2 choices (yes/no)
    "consistency": 0.5000,     # 2 choices (yes/no)
    "category": 0.2500,        # 4 choices (General, OBC, SC, ST)
    "income_band": 0.3333,     # 3 brackets (<1L, 1-2.5L, >2.5L)
    "field_location": 0.1667,  # 6 field labels (Father's Name, Category, Date, Income, Bank, Account Holder)
    "checkbox_count": 0.2000,  # 5 possible counts (0 to 4)
    "checkbox": 0.0625,        # 2^4 = 16 possible combinations
    "income": 0.0833,          # 1 / 12 discrete income categories
    "date": 0.0035,            # Open calendar date (~1 / 28x12)
}


def _get_blind_cache_key(
    provider: str,
    model: str,
    question: str = "",
    batch: bool = False,
    seed_tag: str = "",
) -> str:
    """Generate SHA256 cache key specifically for no-image / blind queries."""
    if batch:
        raw = f"blind|{provider.lower()}|{model.lower()}|{seed_tag}|batch"
    else:
        raw = f"blind|{provider.lower()}|{model.lower()}|{question.strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def run_blind_evaluation(
    provider_name: str = "mock",
    model_name: Optional[str] = None,
    samples_path: str = "samples.json",
    limit: Optional[int] = None,
    out_dir: str = "results",
    max_retries: int = 5,
    batch: bool = False,
    delay: float = 2.0,
    thinking: Optional[str] = "minimal",
) -> Tuple[List[Dict[str, Any]], int, int]:
    """
    Run questions in no-image mode (zero visual input provided).
    Strictly verifies that no image data is passed to the provider.
    Supports --batch (one no-image JSON request per sample).
    Returns (blind_results, samples_covered, samples_requested).
    """
    out_path = Path(out_dir)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    out_path.mkdir(parents=True, exist_ok=True)

    cache_dir = out_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    s_path = Path(samples_path)
    if not s_path.is_absolute():
        s_path = PROJECT_ROOT / s_path
    if not s_path.exists():
        alt_path = PROJECT_ROOT / "samples" / "samples.json"
        if alt_path.exists():
            s_path = alt_path
        else:
            raise FileNotFoundError(f"Samples file not found at {s_path}")

    with open(s_path, "r", encoding="utf-8") as f:
        samples = json.load(f)

    if limit is not None and limit > 0:
        samples = samples[:limit]

    actual_model = model_name or DEFAULT_MODELS.get(provider_name.lower(), "default-model")
    provider = get_provider(provider_name, actual_model, thinking=thinking)

    print(f"Running Blind / No-Image Evaluation:")
    print(f"  Provider: {provider_name}")
    print(f"  Model:    {actual_model}")
    print(f"  Samples:  {len(samples)}")
    print(f"  Mode:     Blind (no_image=True, image_path=None, batch={batch})\n")

    blind_results: List[Dict[str, Any]] = []
    q_counter = 0
    inter_call_delay = 0.01 if provider_name.lower() == "mock" else max(0.0, float(delay))
    completed_samples = 0

    for s_idx, sample in enumerate(samples):
        seed = sample.get("seed", 1000 + s_idx)
        questions = sample.get("questions", [])

        if batch:
            q_sig = hashlib.sha256(
                json.dumps([q["question"] for q in questions], ensure_ascii=False).encode("utf-8")
            ).hexdigest()[:16]
            seed_tag = f"{q_sig}|{seed}" if provider_name.lower() == "mock" else q_sig
            cache_key = _get_blind_cache_key(provider_name, actual_model, batch=True, seed_tag=seed_tag)
            cache_file = cache_dir / f"{cache_key}.json"

            parsed_dict = None
            batch_raw_resp = None
            if cache_file.exists():
                try:
                    with open(cache_file, "r", encoding="utf-8") as cf:
                        entry = json.load(cf)
                        candidate = entry.get("response")
                    if _is_valid_response(candidate):
                        parsed_candidate = parse_batch_json(candidate)
                        if parsed_candidate is not None:
                            batch_raw_resp = str(candidate).strip()
                            parsed_dict = parsed_candidate
                except Exception:
                    parsed_dict = None

            if parsed_dict is None:
                q_seeds = [seed + q_counter + idx + 1 for idx in range(len(questions))]
                try:
                    batch_raw_resp, ok = _execute_with_retry(
                        call_fn=lambda: provider.ask_batch(
                            image_path=None,
                            questions=questions,
                            seed=seed,
                            no_image=True,
                            question_seeds=q_seeds,
                        ),
                        max_retries=max_retries,
                        initial_delay=0.5,
                        label=f"blind_sample_{sample.get('id', s_idx + 1):03d} batch",
                    )
                except RateLimitStop:
                    print(
                        f"\n[Rate-limit 429] Blind run stopping cleanly. "
                        f"Samples completed: {completed_samples}/{len(samples)}. Resume later from cache.\n"
                    )
                    break

                if ok:
                    parsed_dict = parse_batch_json(batch_raw_resp)
                    if parsed_dict is not None:
                        try:
                            cache_entry = {
                                "provider": provider_name,
                                "model": actual_model,
                                "no_image": True,
                                "batch": True,
                                "response": batch_raw_resp,
                                "timestamp": time.time(),
                            }
                            with open(cache_file, "w", encoding="utf-8") as cf:
                                json.dump(cache_entry, cf, indent=2, ensure_ascii=False)
                        except Exception:
                            pass

                if inter_call_delay > 0:
                    time.sleep(inter_call_delay)

            expanded = expand_batch_answers(parsed_dict, questions)
            for q_item in questions:
                q_counter += 1
                qt = q_item["type"]
                if parsed_dict is not None:
                    ans = expanded[qt]
                elif str(batch_raw_resp).startswith("ERROR:"):
                    ans = str(batch_raw_resp)
                else:
                    ans = "ERROR: Malformed JSON batch response"

                correct, _, _ = is_answer_correct(q_item["answer"], ans, qt)
                blind_results.append({
                    "sample_id": sample.get("id", s_idx + 1),
                    "question": q_item["question"],
                    "type": qt,
                    "severity": q_item["severity"],
                    "expected": q_item["answer"],
                    "model_answer": ans,
                    "correct": correct,
                })
            completed_samples += 1
            continue

        sample_had_429 = False
        for q_item in questions:
            q_counter += 1
            question = q_item["question"]
            expected = q_item["answer"]
            q_type = q_item["type"]
            severity = q_item["severity"]

            cache_key = _get_blind_cache_key(provider_name, actual_model, question=question, batch=False)
            cache_file = cache_dir / f"{cache_key}.json"

            model_response = None
            if cache_file.exists():
                try:
                    with open(cache_file, "r", encoding="utf-8") as cf:
                        entry = json.load(cf)
                        candidate = entry.get("response")
                    if _is_valid_response(candidate):
                        model_response = str(candidate).strip()
                except Exception:
                    model_response = None

            if model_response is None:
                try:
                    model_response, _ = _execute_with_retry(
                        call_fn=lambda: provider.ask(
                            image_path=None,
                            question=question,
                            question_type=q_type,
                            expected_answer=expected,
                            seed=seed + q_counter,
                            no_image=True,
                        ),
                        max_retries=max_retries,
                        initial_delay=0.5,
                        label=f"blind:{question}",
                    )
                except RateLimitStop:
                    sample_had_429 = True
                    print(
                        f"\n[Rate-limit 429] Blind run stopping cleanly. "
                        f"Samples completed: {completed_samples}/{len(samples)}. Resume later from cache.\n"
                    )
                    break

                # Cache valid blind response only (never failed or empty)
                if _is_valid_response(model_response):
                    try:
                        cache_entry = {
                            "provider": provider_name,
                            "model": actual_model,
                            "no_image": True,
                            "question": question,
                            "response": model_response,
                            "timestamp": time.time(),
                        }
                        with open(cache_file, "w", encoding="utf-8") as cf:
                            json.dump(cache_entry, cf, indent=2, ensure_ascii=False)
                    except Exception:
                        pass

                if inter_call_delay > 0:
                    time.sleep(inter_call_delay)

            correct, norm_exp, norm_pred = is_answer_correct(expected, model_response, q_type)
            blind_results.append({
                "sample_id": sample.get("id", s_idx + 1),
                "question": question,
                "type": q_type,
                "severity": severity,
                "expected": expected,
                "model_answer": model_response,
                "correct": correct,
            })

        if sample_had_429:
            break
        completed_samples += 1

    return blind_results, completed_samples, len(samples)


def evaluate_shortcut_validity(
    blind_results: List[Dict[str, Any]],
    vision_scores_data: Optional[Dict[str, Any]] = None,
    provider_name: str = "mock",
    model_name: str = "mock-multimodal-v1",
) -> Dict[str, Any]:
    """
    Compute blind accuracy, compare against vision accuracy, calculate visual lift,
    and determine validity status for each question type.
    """
    by_type: Dict[str, Dict[str, Any]] = {}
    all_types = list(THEORETICAL_BASELINES.keys())

    for qt in all_types:
        by_type[qt] = {
            "total": 0,
            "correct": 0,
            "blind_accuracy": 0.0,
            "random_baseline": THEORETICAL_BASELINES.get(qt, 0.0),
            "vision_accuracy": 0.0,
            "visual_lift": 0.0,
            "validity": "UNKNOWN",
        }

    # Aggregate blind results
    total_blind_items = len(blind_results)
    total_blind_correct = 0

    for item in blind_results:
        qt = item["type"]
        if qt not in by_type:
            by_type[qt] = {
                "total": 0,
                "correct": 0,
                "blind_accuracy": 0.0,
                "random_baseline": THEORETICAL_BASELINES.get(qt, 0.0),
                "vision_accuracy": 0.0,
                "visual_lift": 0.0,
                "validity": "UNKNOWN",
            }
        by_type[qt]["total"] += 1
        if item["correct"]:
            by_type[qt]["correct"] += 1
            total_blind_correct += 1

    overall_blind_acc = (total_blind_correct / total_blind_items) if total_blind_items > 0 else 0.0

    # Extract vision accuracy if available
    vision_by_type = {}
    overall_vision_acc = 0.80  # Default expected vision accuracy for mock if file missing
    if vision_scores_data and "by_type" in vision_scores_data:
        vision_by_type = vision_scores_data["by_type"]
        overall_vision_acc = vision_scores_data.get("summary", {}).get("plain_accuracy", 0.80)

    # Compute metrics per question type
    validity_summary = []
    for qt, data in by_type.items():
        tot = data["total"]
        cor = data["correct"]
        blind_acc = (cor / tot) if tot > 0 else 0.0
        data["blind_accuracy"] = round(blind_acc, 4)

        if qt in vision_by_type:
            vis_acc = vision_by_type[qt].get("accuracy", 0.80)
        else:
            vis_acc = 0.80 if provider_name.lower() == "mock" else 0.0
        data["vision_accuracy"] = round(vis_acc, 4)

        lift = data["vision_accuracy"] - data["blind_accuracy"]
        data["visual_lift"] = round(lift, 4)

        # Validity verdict rules:
        # Visual Lift >= 25% -> VALID (Visual Grounding Necessary)
        # 10% <= Visual Lift < 25% -> MODERATE (Minor Language Prior)
        # Visual Lift < 10% -> SHORTCUT RISKY (Language Prior Dominant)
        if lift >= 0.25:
            verdict = "VALID"
        elif lift >= 0.10:
            verdict = "MODERATE"
        else:
            verdict = "SHORTCUT RISKY"
        data["validity"] = verdict

        validity_summary.append({
            "type": qt,
            "random_baseline": data["random_baseline"],
            "blind_accuracy": data["blind_accuracy"],
            "vision_accuracy": data["vision_accuracy"],
            "visual_lift": data["visual_lift"],
            "validity": data["validity"],
        })

    overall_lift = overall_vision_acc - overall_blind_acc
    overall_verdict = "VALID" if overall_lift >= 0.25 else ("MODERATE" if overall_lift >= 0.10 else "SHORTCUT RISKY")

    result = {
        "provider": provider_name,
        "model": model_name,
        "overall": {
            "total_questions": total_blind_items,
            "blind_accuracy": round(overall_blind_acc, 4),
            "vision_accuracy": round(overall_vision_acc, 4),
            "visual_lift": round(overall_lift, 4),
            "overall_validity": overall_verdict,
        },
        "by_type": by_type,
        "summary_table": validity_summary,
    }
    return result


def print_validity_table(validity_data: Dict[str, Any]):
    """Print clean ASCII table of benchmark validity."""
    print("=" * 88)
    print("                 BENCHMARK SHORTCUT & VALIDITY VERIFICATION")
    print("=" * 88)
    print(f"Provider: {validity_data.get('provider')} | Model: {validity_data.get('model')}")
    print(f"Overall Blind Acc:  {validity_data['overall']['blind_accuracy']*100:.1f}%")
    print(f"Overall Vision Acc: {validity_data['overall']['vision_accuracy']*100:.1f}%")
    print(f"Overall Visual Lift: +{validity_data['overall']['visual_lift']*100:.1f}% -> Status: {validity_data['overall']['overall_validity']}")
    print("-" * 88)
    print(f"{'Question Type':<16} | {'Random Base':<12} | {'Blind Acc':<11} | {'Vision Acc':<11} | {'Visual Lift':<12} | {'Validity Verdict'}")
    print("-" * 88)

    for item in validity_data.get("summary_table", []):
        qt = item["type"]
        rb = f"{item['random_baseline']*100:.1f}%"
        blind = f"{item['blind_accuracy']*100:.1f}%"
        vision = f"{item['vision_accuracy']*100:.1f}%"
        lift = f"{'+' if item['visual_lift'] >= 0 else ''}{item['visual_lift']*100:.1f}%"
        verdict = item["validity"]
        print(f"{qt:<16} | {rb:<12} | {blind:<11} | {vision:<11} | {lift:<12} | {verdict}")
    print("=" * 88)


def run_shortcut_pipeline(
    provider: str = "mock",
    model: Optional[str] = None,
    samples_path: str = "samples.json",
    limit: Optional[int] = None,
    out_dir: str = "results",
    batch: bool = False,
    delay: float = 2.0,
    thinking: Optional[str] = "minimal",
) -> Dict[str, Any]:
    """Execute complete shortcut verification pipeline."""
    actual_model = model or DEFAULT_MODELS.get(provider.lower(), "default-model")
    safe_model = actual_model.replace("/", "_").replace(":", "_")

    out_p = Path(out_dir)
    if not out_p.is_absolute():
        out_p = PROJECT_ROOT / out_p
    out_p.mkdir(parents=True, exist_ok=True)

    # 1. Run blind evaluation
    blind_results, samples_covered, samples_requested = run_blind_evaluation(
        provider_name=provider,
        model_name=actual_model,
        samples_path=samples_path,
        limit=limit,
        out_dir=out_dir,
        batch=batch,
        delay=delay,
        thinking=thinking,
    )

    # 2. Check for existing vision scores
    vision_scores = None
    scores_path = out_p / f"{provider.lower()}_{safe_model}_scores.json"
    if scores_path.exists():
        try:
            with open(scores_path, "r", encoding="utf-8") as sf:
                vision_scores = json.load(sf)
        except Exception:
            vision_scores = None

    # 3. Compute validity metrics
    validity_data = evaluate_shortcut_validity(
        blind_results=blind_results,
        vision_scores_data=vision_scores,
        provider_name=provider,
        model_name=actual_model,
    )
    validity_data["samples_covered"] = samples_covered
    validity_data["samples_requested"] = samples_requested
    validity_data["batch"] = batch

    # 4. Save results
    out_json = out_p / "shortcut_validity.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(validity_data, f, indent=2, ensure_ascii=False)
    print(f"\nBlind forms covered: {samples_covered}/{samples_requested}")
    print(f"Saved shortcut validity data to: {out_json.resolve()}\n")

    # 5. Print table
    print_validity_table(validity_data)

    return validity_data


def main():
    """Parse CLI arguments and execute the blind (no-image) benchmark validity check."""
    parser = argparse.ArgumentParser(description="Evaluate Benchmark Shortcut and Validity (No-Image Run)")
    parser.add_argument("--provider", type=str, default="mock", help="Model provider (default: mock)")
    parser.add_argument("--model", type=str, default=None, help="Model name")
    parser.add_argument("--samples", type=str, default="samples.json", help="Path to samples manifest")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples to process")
    parser.add_argument("--out", type=str, default="results", help="Directory to save validity results")
    parser.add_argument("--batch", action="store_true", help="Send all questions per sample in a single blind JSON request")
    parser.add_argument("--delay", type=float, default=2.0, help="Delay in seconds between real API calls (default: 2.0)")
    parser.add_argument("--thinking", type=str, default="minimal", choices=["minimal", "default"], help="Gemini thinking mode (default: minimal)")
    args = parser.parse_args()

    run_shortcut_pipeline(
        provider=args.provider,
        model=args.model,
        samples_path=args.samples,
        limit=args.limit,
        out_dir=args.out,
        batch=args.batch,
        delay=args.delay,
        thinking=args.thinking,
    )


if __name__ == "__main__":
    main()
