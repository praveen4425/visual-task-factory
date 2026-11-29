"""
Gemini Speed & Latency Diagnostic Tool.
Sends ONE cheap single-image question per model (60s timeout, no retries, stops on first 429)
to measure actual latency and diagnose thinking/timeout behavior before running full batches.
"""

import argparse
import base64
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluate.models import _get_api_key

DEFAULT_MODELS_TO_TEST = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.7-flash",
]
CHEAP_QUESTION = "Is the applicant signature present on the form? Answer yes or no."


def _build_thinking_config(model_name: str, thinking: Optional[str]) -> Optional[Dict[str, Any]]:
    """Build generationConfig.thinkingConfig per official Gemini API docs."""
    if not thinking or thinking.lower() in ("default", "none", "auto"):
        return None
    if thinking.lower() == "minimal":
        if "gemini-2.5" in model_name.lower():
            return {"thinkingBudget": 0}
        return {"thinkingLevel": "minimal"}
    return None


def test_single_model(
    model_name: str,
    image_path: Path,
    api_key: str,
    thinking: Optional[str] = None,
    timeout: int = 60,
) -> Dict[str, Any]:
    """Send ONE request for a single model with no retries and measure elapsed seconds."""
    with open(image_path, "rb") as f:
        b64_img = base64.b64encode(f.read()).decode("utf-8")

    gen_cfg: Dict[str, Any] = {
        "temperature": 0.0,
        "maxOutputTokens": 64,
    }
    t_cfg = _build_thinking_config(model_name, thinking)
    if t_cfg is not None:
        gen_cfg["thinkingConfig"] = t_cfg

    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": CHEAP_QUESTION},
                    {"inlineData": {"mimeType": "image/png", "data": b64_img}},
                ],
            }
        ],
        "generationConfig": gen_cfg,
    }

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )

    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            data = json.loads(resp.read().decode("utf-8"))
        elapsed = time.monotonic() - t0
        cand = data.get("candidates", [{}])[0]
        parts = cand.get("content", {}).get("parts", [])
        answer = "".join(p.get("text", "") for p in parts if "text" in p).strip()
        if not answer:
            finish = cand.get("finishReason", "UNKNOWN")
            answer = f"<empty text; finishReason={finish}>"
        return {
            "model": model_name,
            "seconds": round(elapsed, 2),
            "status": str(status),
            "answer_or_error": answer,
        }
    except urllib.error.HTTPError as he:
        elapsed = time.monotonic() - t0
        err_body = ""
        try:
            err_body = he.read().decode("utf-8")
        except Exception:
            pass
        msg = f"HTTP {he.code}: {err_body}".replace(api_key, "[MASKED]").strip()
        return {
            "model": model_name,
            "seconds": round(elapsed, 2),
            "status": f"HTTP {he.code}",
            "answer_or_error": msg,
        }
    except Exception as exc:
        elapsed = time.monotonic() - t0
        msg = f"{type(exc).__name__}: {exc}".replace(api_key, "[MASKED]")
        return {
            "model": model_name,
            "seconds": round(elapsed, 2),
            "status": type(exc).__name__,
            "answer_or_error": msg,
        }


def run_speed_test(
    models: List[str],
    image_path: Path,
    thinking: Optional[str] = None,
    timeout: int = 60,
) -> List[Dict[str, Any]]:
    """Run one single-question latency probe per Gemini model and print a summary table."""
    api_key = _get_api_key("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set in environment.")
    if not image_path.exists():
        raise FileNotFoundError(f"Sample image not found at {image_path}")

    print(f"Running Gemini speed test (timeout={timeout}s, retries=0, thinking={thinking or 'default'}):")
    print(f"  Image:    {image_path}")
    print(f"  Question: {CHEAP_QUESTION}\n")

    results: List[Dict[str, Any]] = []
    for m in models:
        res = test_single_model(m, image_path, api_key, thinking=thinking, timeout=timeout)
        results.append(res)
        print(
            f"  Model: {res['model']} | Elapsed: {res['seconds']:.2f}s | "
            f"Status: {res['status']} | Output: {res['answer_or_error']}"
        )
        if "429" in res["status"]:
            print("\n[STOP] HTTP 429 received. Stopping speed test immediately.")
            break

    print("\n" + "-" * 62)
    print(f"{'Model':<26} | {'Seconds':<10} | {'Status'}")
    print("-" * 62)
    for res in results:
        print(f"{res['model']:<26} | {res['seconds']:<10.2f} | {res['status']}")
    print("-" * 62)

    working = [r for r in results if r["status"] == "200" and not r["answer_or_error"].startswith("<empty")]
    if working:
        fastest = min(working, key=lambda r: r["seconds"])
        print(f"\nFastest working model: {fastest['model']} ({fastest['seconds']:.2f}s)")
    else:
        print("\nNo working model succeeded in this test.")

    return results


def main():
    """Parse CLI arguments and run the Gemini model speed diagnostic."""
    parser = argparse.ArgumentParser(description="Diagnose Gemini latency across models (1 cheap request each)")
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS_TO_TEST,
        help="List of Gemini model names to test",
    )
    parser.add_argument(
        "--image",
        type=str,
        default="samples/sample_001.png",
        help="Path to sample image (default: samples/sample_001.png)",
    )
    parser.add_argument(
        "--thinking",
        type=str,
        default=None,
        choices=["minimal", "default"],
        help="Optional thinking setting (e.g. --thinking minimal)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Per-request timeout in seconds (default: 60)",
    )
    args = parser.parse_args()

    img_p = Path(args.image)
    if not img_p.is_absolute():
        img_p = PROJECT_ROOT / img_p

    run_speed_test(
        models=args.models,
        image_path=img_p,
        thinking=args.thinking,
        timeout=args.timeout,
    )


if __name__ == "__main__":
    main()
