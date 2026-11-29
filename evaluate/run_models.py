"""
Multimodal Model Evaluation Runner.
Executes questions across samples, caches responses, applies retries with backoff,
and saves raw outputs to results/<provider>_<model>_raw.json.
"""

import argparse
import hashlib
import json
from pathlib import Path
import ssl
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluate.models import (
    DEFAULT_MODELS,
    expand_batch_answers,
    get_provider,
    parse_batch_json,
)


TRANSIENT_BACKOFFS = [5, 15, 45, 90]


class RateLimitStop(Exception):
    """Raised on HTTP 429 so the runner stops cleanly without multi-minute sleeps."""


def _is_valid_response(resp: Any) -> bool:
    """Return True only when response is non-empty and not an ERROR placeholder."""
    if resp is None:
        return False
    s = str(resp).strip()
    return bool(s) and not s.startswith("ERROR:")


def _is_transient_error(exc: Exception) -> bool:
    """Detect 503, 502, SSL, and socket/read timeout errors."""
    if isinstance(exc, (TimeoutError, ssl.SSLError)):
        return True
    s = str(exc).lower()
    return any(
        tok in s
        for tok in ("503", "502", "timeout", "timed out", "ssl", "eof occurred in violation of protocol")
    )


def _get_cache_key(
    provider: str,
    model: str,
    image_path: str,
    question: str = "",
    batch: bool = False,
) -> str:
    """Generate SHA256 cache key (per question, or per image+'batch' in batch mode)."""
    normalized_path = str(Path(image_path).resolve())
    suffix = "batch" if batch else question.strip()
    raw = f"{provider.lower()}|{model.lower()}|{normalized_path}|{suffix}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _execute_with_retry(
    call_fn: Callable[[], str],
    max_retries: int,
    initial_delay: float,
    label: str,
) -> Tuple[str, bool]:
    """
    Execute a provider call with 503/502/timeout/SSL backoff, fail-fast on 400,
    and clean immediate stop on 429 (raises RateLimitStop).
    Returns (response_or_error, succeeded).
    """
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = call_fn()
            if not _is_valid_response(resp):
                raise RuntimeError("Empty or invalid response returned by model")
            return str(resp).strip(), True
        except Exception as exc:
            last_exc = exc
            exc_str = str(exc)
            if "429" in exc_str:
                raise RateLimitStop(exc_str) from None
            elif _is_transient_error(exc):
                if attempt < max_retries - 1:
                    wait_time = TRANSIENT_BACKOFFS[min(attempt, len(TRANSIENT_BACKOFFS) - 1)]
                    print(f"    [Retry {attempt+1}/{max_retries-1}] 503/502/timeout/SSL error. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    print(f"    [FAILED] {label} after {max_retries} attempts: {exc}")
                    return f"ERROR: {exc}", False
            elif "http 400" in exc_str.lower():
                print(f"    [FAILED HTTP 400] {label}: {exc}")
                return f"ERROR: {exc}", False
            else:
                if attempt < max_retries - 1:
                    wait_time = initial_delay * (2 ** attempt)
                    print(f"    [Retry {attempt+1}/{max_retries-1}] error: {exc}. Retrying in {wait_time:.1f}s...")
                    time.sleep(wait_time)
                else:
                    print(f"    [FAILED] {label} after {max_retries} attempts: {exc}")
                    return f"ERROR: {exc}", False

    return f"ERROR: {last_exc}", False


def run_evaluation(
    provider_name: str = "mock",
    model_name: Optional[str] = None,
    samples_path: str = "samples.json",
    limit: Optional[int] = None,
    out_dir: str = "results",
    max_retries: int = 5,
    initial_delay: float = 0.5,
    delay: float = 2.0,
    batch: bool = False,
    thinking: Optional[str] = "minimal",
) -> Path:
    """
    Run evaluation on samples with caching, retries, and rate limiting.
    """
    out_path = Path(out_dir)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    out_path.mkdir(parents=True, exist_ok=True)

    cache_dir = out_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Resolve samples path
    s_path = Path(samples_path)
    if not s_path.is_absolute():
        s_path = PROJECT_ROOT / s_path
    if not s_path.exists():
        # Fallback to samples/samples.json
        alt_path = PROJECT_ROOT / "samples" / "samples.json"
        if alt_path.exists():
            s_path = alt_path
        else:
            raise FileNotFoundError(f"Samples file not found at {s_path} or {alt_path}")

    with open(s_path, "r", encoding="utf-8") as f:
        samples = json.load(f)

    if limit is not None and limit > 0:
        samples = samples[:limit]

    # Initialize provider
    actual_model = model_name or DEFAULT_MODELS.get(provider_name.lower(), "default-model")
    try:
        provider = get_provider(provider_name, actual_model, thinking=thinking)
    except ValueError as val_err:
        print(f"\n[SKIP] Provider '{provider_name}' skipped: {val_err}\n")
        return Path()

    safe_model_name = actual_model.replace("/", "_").replace(":", "_")
    output_raw_file = out_path / f"{provider_name.lower()}_{safe_model_name}_raw.json"

    print(f"Starting evaluation:")
    print(f"  Provider: {provider_name}")
    print(f"  Model:    {actual_model}")
    print(f"  Mode:     {'batch (1 request per image)' if batch else 'single (1 request per question)'}")
    print(f"  Samples:  {len(samples)}")
    print(f"  Delay:    {0.01 if provider_name.lower() == 'mock' else max(0.0, float(delay))}s")
    print(f"  Cache:    {cache_dir.resolve()}")
    print(f"  Output:   {output_raw_file.resolve()}\n")

    raw_results: List[Dict[str, Any]] = []
    cache_hits = 0
    cache_misses = 0
    total_questions = sum(len(s.get("questions", [])) for s in samples)
    q_counter = 0

    consecutive_errors = 0
    inter_call_delay = 0.01 if provider_name.lower() == "mock" else max(0.0, float(delay))
    completed_images = 0
    stopped_on_429 = False

    for s_idx, sample in enumerate(samples):
        if stopped_on_429 or (consecutive_errors >= 3 and provider_name.lower() != "mock"):
            break
        sample_id = sample.get("id", s_idx + 1)
        seed = sample.get("seed", 1000 + s_idx)
        layout_id = sample.get("layout_id", 1)
        degradation_level = sample.get("degradation_level", 0)
        image_path = sample.get("image_path", "")

        # Verify image path exists
        img_p = Path(image_path)
        if not img_p.exists() and not img_p.is_absolute():
            img_p = PROJECT_ROOT / img_p
        if not img_p.exists():
            # Check relative to sample directory
            alt_img = PROJECT_ROOT / "samples" / img_p.name
            if alt_img.exists():
                img_p = alt_img

        questions = sample.get("questions", [])

        if batch:
            cache_key = _get_cache_key(provider_name, actual_model, str(img_p), batch=True)
            cache_file = cache_dir / f"{cache_key}.json"

            batch_raw_resp = None
            parsed_dict = None

            if cache_file.exists():
                try:
                    with open(cache_file, "r", encoding="utf-8") as cf:
                        cached_entry = json.load(cf)
                        candidate = cached_entry.get("response")
                    if _is_valid_response(candidate):
                        parsed_candidate = parse_batch_json(candidate)
                        if parsed_candidate is not None:
                            batch_raw_resp = str(candidate).strip()
                            parsed_dict = parsed_candidate
                            cache_hits += 1
                except Exception:
                    batch_raw_resp = None
                    parsed_dict = None

            if parsed_dict is None:
                cache_misses += 1
                q_seeds = [seed + q_counter + idx + 1 for idx in range(len(questions))]

                def _timed_batch_call() -> str:
                    t0 = time.monotonic()
                    try:
                        return provider.ask_batch(
                            image_path=str(img_p),
                            questions=questions,
                            seed=seed,
                            question_seeds=q_seeds,
                        )
                    finally:
                        elapsed = time.monotonic() - t0
                        print(f"    [Batch] sample_{sample_id:03d} elapsed: {elapsed:.2f}s")

                try:
                    batch_raw_resp, ok = _execute_with_retry(
                        call_fn=_timed_batch_call,
                        max_retries=max_retries,
                        initial_delay=initial_delay,
                        label=f"sample_{sample_id:03d} batch",
                    )
                except RateLimitStop:
                    stopped_on_429 = True
                    print(
                        f"\n[Rate-limit 429] Stopping run cleanly. "
                        f"Images completed: {completed_images}/{len(samples)}. Resume later from cache.\n"
                    )
                    break

                if ok:
                    parsed_dict = parse_batch_json(batch_raw_resp)
                    if parsed_dict is not None:
                        consecutive_errors = 0
                        try:
                            cache_entry = {
                                "provider": provider_name,
                                "model": actual_model,
                                "batch": True,
                                "image_path": str(img_p),
                                "response": batch_raw_resp,
                                "timestamp": time.time(),
                            }
                            with open(cache_file, "w", encoding="utf-8") as cf:
                                json.dump(cache_entry, cf, indent=2, ensure_ascii=False)
                        except Exception as ce:
                            print(f"    [Warning] Failed to write cache: {ce}")
                    else:
                        consecutive_errors += 1
                        print(f"    [MALFORMED JSON] sample_{sample_id:03d} batch not cached.")
                else:
                    consecutive_errors += 1

                if inter_call_delay > 0:
                    time.sleep(inter_call_delay)

            if consecutive_errors >= 3 and provider_name.lower() != "mock":
                print(
                    f"\n[ABORT] Consecutive API failures ({consecutive_errors}) detected for {provider_name}. Stopping run.\n"
                )
                break

            expanded = expand_batch_answers(parsed_dict, questions)
            for q_item in questions:
                q_counter += 1
                q_type = q_item["type"]
                if parsed_dict is not None:
                    ans = expanded[q_type]
                elif str(batch_raw_resp).startswith("ERROR:"):
                    ans = str(batch_raw_resp)
                else:
                    ans = "ERROR: Malformed JSON batch response"

                raw_results.append({
                    "sample_id": sample_id,
                    "seed": seed,
                    "layout_id": layout_id,
                    "degradation_level": degradation_level,
                    "image_path": str(img_p.resolve() if img_p.exists() else img_p),
                    "question": q_item["question"],
                    "expected_answer": q_item["answer"],
                    "model_answer": ans,
                    "type": q_type,
                    "severity": q_item["severity"],
                })
                if q_counter % 50 == 0 or q_counter == total_questions:
                    print(f"  Processed {q_counter}/{total_questions} questions (Cache hits: {cache_hits}, Misses: {cache_misses})")

            completed_images += 1
            continue

        sample_had_429 = False
        for q_item in questions:
            if consecutive_errors >= 3 and provider_name.lower() != "mock":
                break
            q_counter += 1
            question = q_item["question"]
            expected = q_item["answer"]
            q_type = q_item["type"]
            severity = q_item["severity"]

            cache_key = _get_cache_key(provider_name, actual_model, str(img_p), question=question, batch=False)
            cache_file = cache_dir / f"{cache_key}.json"

            model_response = None

            if cache_file.exists():
                try:
                    with open(cache_file, "r", encoding="utf-8") as cf:
                        cached_entry = json.load(cf)
                        candidate = cached_entry.get("response")
                    if _is_valid_response(candidate):
                        model_response = str(candidate).strip()
                        cache_hits += 1
                    else:
                        model_response = None
                except Exception:
                    model_response = None

            if model_response is None:
                cache_misses += 1
                try:
                    model_response, ok = _execute_with_retry(
                        call_fn=lambda: provider.ask(
                            image_path=str(img_p),
                            question=question,
                            question_type=q_type,
                            expected_answer=expected,
                            seed=seed + q_counter,
                        ),
                        max_retries=max_retries,
                        initial_delay=initial_delay,
                        label=question,
                    )
                except RateLimitStop:
                    stopped_on_429 = True
                    sample_had_429 = True
                    print(
                        f"\n[Rate-limit 429] Stopping run cleanly. "
                        f"Images completed: {completed_images}/{len(samples)}. Resume later from cache.\n"
                    )
                    break

                if ok:
                    consecutive_errors = 0
                else:
                    consecutive_errors += 1

                if consecutive_errors >= 3 and provider_name.lower() != "mock":
                    print(f"\n[ABORT] Consecutive API failures ({consecutive_errors}) detected for {provider_name}. Stopping run.\n")
                    break

                # Save to cache ONLY if valid, non-empty, non-error response
                if _is_valid_response(model_response):
                    try:
                        cache_entry = {
                            "provider": provider_name,
                            "model": actual_model,
                            "image_path": str(img_p),
                            "question": question,
                            "response": model_response,
                            "timestamp": time.time(),
                        }
                        with open(cache_file, "w", encoding="utf-8") as cf:
                            json.dump(cache_entry, cf, indent=2, ensure_ascii=False)
                    except Exception as ce:
                        print(f"    [Warning] Failed to write cache: {ce}")

                if inter_call_delay > 0:
                    time.sleep(inter_call_delay)

            record = {
                "sample_id": sample_id,
                "seed": seed,
                "layout_id": layout_id,
                "degradation_level": degradation_level,
                "image_path": str(img_p.resolve() if img_p.exists() else img_p),
                "question": question,
                "expected_answer": expected,
                "model_answer": model_response,
                "type": q_type,
                "severity": severity,
            }
            raw_results.append(record)

            if q_counter % 50 == 0 or q_counter == total_questions:
                print(f"  Processed {q_counter}/{total_questions} questions (Cache hits: {cache_hits}, Misses: {cache_misses})")

        if not sample_had_429 and not (consecutive_errors >= 3 and provider_name.lower() != "mock"):
            completed_images += 1

    with open(output_raw_file, "w", encoding="utf-8") as f:
        json.dump(raw_results, f, indent=2, ensure_ascii=False)

    if batch:
        meta_file = out_path / f"{provider_name.lower()}_{safe_model_name}_meta.json"
        with open(meta_file, "w", encoding="utf-8") as mf:
            json.dump(
                {
                    "provider": provider_name,
                    "model": actual_model,
                    "batched": True,
                    "completed_images": completed_images,
                    "stopped_on_429": stopped_on_429,
                },
                mf,
                indent=2,
            )

    print(f"\n{'Stopped on 429.' if stopped_on_429 else 'Completed evaluation.'}")
    print(f"  Images Done:     {completed_images}/{len(samples)}")
    print(f"  Total Questions: {len(raw_results)}")
    print(f"  Cache Hits:      {cache_hits}")
    print(f"  Cache Misses:    {cache_misses}")
    print(f"  Raw Output:      {output_raw_file.resolve()}\n")

    return output_raw_file


def main():
    """Parse CLI arguments and run multimodal model evaluation on form samples."""
    parser = argparse.ArgumentParser(description="Run Multimodal AI Models on Synthetic Form Samples")
    parser.add_argument("--provider", type=str, default="mock", choices=["mock", "gemini", "openai", "anthropic"], help="Model provider (default: mock)")
    parser.add_argument("--model", type=str, default=None, help="Model name (e.g. gemini-3.5-flash, gpt-4o-mini)")
    parser.add_argument("--samples", type=str, default="samples.json", help="Path to samples.json manifest")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples to process")
    parser.add_argument("--out", type=str, default="results", help="Directory to save output files and cache")
    parser.add_argument("--delay", type=float, default=2.0, help="Delay in seconds between real API calls (default: 2.0)")
    parser.add_argument("--batch", action="store_true", help="Send all questions for an image in a single JSON request")
    parser.add_argument("--thinking", type=str, default="minimal", choices=["minimal", "default"], help="Gemini thinking mode (default: minimal)")
    args = parser.parse_args()

    run_evaluation(
        provider_name=args.provider,
        model_name=args.model,
        samples_path=args.samples,
        limit=args.limit,
        out_dir=args.out,
        delay=args.delay,
        batch=args.batch,
        thinking=args.thinking,
    )


if __name__ == "__main__":
    main()
