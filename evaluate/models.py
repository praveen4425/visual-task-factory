"""
Multimodal AI Model Interface.
Provides a unified ask(image_path, question) interface supporting:
- mock: deterministic fake model (80% correct, 20% incorrect) for testing without API keys,
        plus blind guessing when no_image=True.
- gemini: Google Gemini API (GEMINI_API_KEY)
- openai: OpenAI API (OPENAI_API_KEY)
- anthropic: Anthropic Claude API (ANTHROPIC_API_KEY)
"""

import base64
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.request


def _get_api_key(key_name: str) -> Optional[str]:
    """Retrieve API key from process environment with Windows User registry fallback."""
    val = os.environ.get(key_name)
    if val and val.strip():
        return val.strip()
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment") as k:
                reg_val, _ = winreg.QueryValueEx(k, key_name)
                if reg_val and str(reg_val).strip():
                    return str(reg_val).strip()
        except Exception:
            pass
    return None


PROMPT_FORMAT_HINTS = {
    "income": "Output the annual income in DIGITS ONLY without any currency symbol or commas (e.g. 180000).",
    "date": "Output the application date in YYYY-MM-DD format (e.g. 2026-08-14).",
    "signature": "Output 'yes' if the applicant's signature is present inside the signature box, or 'no' if absent.",
    "category": "Output the category exactly as one of: General, OBC, SC, ST.",
    "checkbox": "Output the exact English label text of the ticked checkbox(es). If multiple, separate with commas. If none, output 'None'.",
    "consistency": "Output 'yes' if the applicant name and bank account holder name are identical, or 'no' if they differ.",
    "income_band": "Output exactly one of the following brackets: Below 1 Lakh, 1 to 2.5 Lakh, Above 2.5 Lakh.",
    "checkbox_count": "Output the number of ticked checkboxes as a single digit (e.g. 0, 1, 2, 3, 4).",
    "field_location": "Output the exact field label printed on the form that appears directly below the Applicant Name field (e.g. Father's Name, Category, Date of Application, Annual Income).",
}

DEFAULT_MODELS = {
    "mock": "mock-multimodal-v1",
    "gemini": "gemini-3.5-flash",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-sonnet-20241022",
}

ALL_CATEGORIES = ["General", "OBC", "SC", "ST"]
ALL_CHECKBOXES = [
    "Bonafide Student Certificate",
    "Income Affidavit Enclosed",
    "Previous Year Marksheet",
    "Hostel Residence Proof",
]
ALL_INCOME_BANDS = ["Below 1 Lakh", "1 to 2.5 Lakh", "Above 2.5 Lakh"]
ALL_FIELD_LOCATION_LABELS = [
    "Father's Name", "Category", "Date of Application",
    "Annual Income", "Bank Name", "Account Holder Name"
]


def _encode_image_base64(image_path: str) -> Tuple[str, str]:
    """Read image file and return base64 string and mime type."""
    p = Path(image_path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found at {image_path}")

    ext = p.suffix.lower()
    mime = "image/png" if ext == ".png" else "image/jpeg"
    with open(p, "rb") as f:
        data = base64.b64encode(f.read()).decode("utf-8")
    return data, mime


UNANSWERED_VALUE = "UNANSWERED"
SINGLE_READ_TIMEOUT = 90
BATCH_READ_TIMEOUT = 240


def build_system_and_user_prompt(question: str, question_type: str = "") -> Tuple[str, str]:
    """Construct prompt with strict formatting instructions."""
    system_prompt = (
        "You are an accurate visual document analysis assistant. "
        "Analyze the provided document and answer the question. "
        "Provide a direct, concise answer only, strictly adhering to the requested format. "
        "Do not include any explanations, greetings, quotes, or markdown formatting."
    )

    format_hint = PROMPT_FORMAT_HINTS.get(
        question_type,
        "Provide a short direct answer only."
    )
    user_prompt = f"{question}\nFormat constraint: {format_hint}"
    return system_prompt, user_prompt


def build_batch_prompt(questions: List[Dict[str, Any]]) -> Tuple[str, str]:
    """Construct a single-request batch prompt asking for a JSON object {question_type: short_answer}."""
    system_prompt = (
        "You are an accurate visual document analysis assistant. "
        "Answer ALL questions below in a single JSON object mapping each question_type key to its short answer. "
        "Return ONLY valid JSON without markdown code fences or extra commentary."
    )

    lines = [
        "Answer all questions below and output ONE JSON object with these exact keys and answer formats:"
    ]
    for idx, q_item in enumerate(questions, 1):
        qt = q_item.get("type", f"q{idx}")
        q_text = q_item.get("question", "")
        fmt = PROMPT_FORMAT_HINTS.get(qt, "Provide a short direct answer only.")
        lines.append(f'{idx}. Key "{qt}": {q_text} | Format: {fmt}')

    lines.append("\nOutput format: {\"<question_type>\": \"<short_answer>\", ...}")
    return system_prompt, "\n".join(lines)


def parse_batch_json(raw_text: Any) -> Optional[Dict[str, Any]]:
    """
    Safely parse a batch JSON response, stripping optional markdown code fences.
    Returns a lowercase-keyed non-empty dict, or None if empty/malformed/not a dict.
    """
    if raw_text is None:
        return None
    s = str(raw_text).strip()
    if not s or s.startswith("ERROR:"):
        return None

    # Strip leading/trailing markdown code fences like ```json ... ``` or ``` ... ```
    cleaned = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    parsed = None
    try:
        parsed = json.loads(cleaned)
    except Exception:
        # Fallback: extract outer JSON object if brief wrapper text is present
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
            except Exception:
                return None

    if not isinstance(parsed, dict) or len(parsed) == 0:
        return None

    return {str(k).strip().lower(): v for k, v in parsed.items()}


def expand_batch_answers(
    parsed_dict: Optional[Dict[str, Any]],
    questions: List[Dict[str, Any]],
) -> Dict[str, str]:
    """
    Expand a parsed batch JSON dict into one string answer per question_type.
    Any missing, None, or empty key is marked UNANSWERED so it is never scored correct.
    """
    expanded: Dict[str, str] = {}
    for q_item in questions:
        qt = q_item["type"]
        key = qt.strip().lower()
        if not parsed_dict or key not in parsed_dict:
            expanded[qt] = UNANSWERED_VALUE
            continue

        val = parsed_dict[key]
        if val is None:
            expanded[qt] = UNANSWERED_VALUE
        elif isinstance(val, bool):
            expanded[qt] = "yes" if val else "no"
        elif isinstance(val, list):
            joined = ", ".join(str(x).strip() for x in val if str(x).strip())
            expanded[qt] = joined if joined else UNANSWERED_VALUE
        else:
            val_str = str(val).strip()
            expanded[qt] = val_str if val_str else UNANSWERED_VALUE
    return expanded


class BaseModelProvider:
    """Abstract base provider for vision models."""

    def __init__(self, model_name: str):
        self.model_name = model_name

    def ask(
        self,
        image_path: Optional[str],
        question: str,
        question_type: str = "",
        expected_answer: Optional[str] = None,
        seed: Optional[int] = None,
        no_image: bool = False,
    ) -> str:
        raise NotImplementedError

    def ask_batch(
        self,
        image_path: Optional[str],
        questions: List[Dict[str, Any]],
        seed: Optional[int] = None,
        no_image: bool = False,
        question_seeds: Optional[List[int]] = None,
    ) -> str:
        raise NotImplementedError


class MockModelProvider(BaseModelProvider):
    """
    Mock vision model for offline testing.
    - Standard mode: returns the correct answer 80% of the time, else a plausible wrong answer.
    - Blind / No-image mode: returns a guess based on language prior/random baseline without visual evidence.
    Fully deterministic based on seed or image+question hash.
    """

    def __init__(self, model_name: str = "mock-multimodal-v1"):
        super().__init__(model_name)

    def ask(
        self,
        image_path: Optional[str],
        question: str,
        question_type: str = "",
        expected_answer: Optional[str] = None,
        seed: Optional[int] = None,
        no_image: bool = False,
    ) -> str:
        actual_no_image = no_image or (image_path is None or str(image_path).strip() == "")

        if seed is not None:
            seed_val = seed
        else:
            base_key = f"no_image:{question}" if actual_no_image else f"{image_path}:{question}"
            h = hashlib.sha256(base_key.encode("utf-8")).hexdigest()
            seed_val = int(h[:8], 16)

        rng = random.Random(seed_val)

        if actual_no_image:
            # Blind language-only guessing without image
            return self._generate_blind_guess(question_type, rng)

        # Standard vision run: 80% correct, 20% plausible wrong answer
        is_correct = rng.random() < 0.80

        if expected_answer is not None and is_correct:
            return str(expected_answer)

        return self._generate_wrong_answer(question_type, expected_answer, rng)

    def ask_batch(
        self,
        image_path: Optional[str],
        questions: List[Dict[str, Any]],
        seed: Optional[int] = None,
        no_image: bool = False,
        question_seeds: Optional[List[int]] = None,
    ) -> str:
        """Simulate a batched JSON response returning one answer per question_type."""
        out: Dict[str, str] = {}
        for idx, q_item in enumerate(questions):
            q_seed = (
                question_seeds[idx]
                if question_seeds and idx < len(question_seeds)
                else (seed + idx + 1 if seed is not None else None)
            )
            qt = q_item.get("type", "")
            out[qt] = self.ask(
                image_path=image_path,
                question=q_item.get("question", ""),
                question_type=qt,
                expected_answer=q_item.get("answer"),
                seed=q_seed,
                no_image=no_image,
            )
        return json.dumps(out, ensure_ascii=False)

    def _generate_blind_guess(self, question_type: str, rng: random.Random) -> str:
        """Simulate chance-level guessing without image input."""
        qt = question_type.lower()
        if qt in ["signature", "consistency"]:
            return rng.choice(["yes", "no"])
        elif qt == "category":
            return rng.choice(ALL_CATEGORIES)
        elif qt == "income_band":
            return rng.choice(ALL_INCOME_BANDS)
        elif qt == "field_location":
            # Now field_location answers are field labels, not spatial terms
            return rng.choice(ALL_FIELD_LOCATION_LABELS)
        elif qt == "checkbox_count":
            return str(rng.randint(0, 4))
        elif qt == "income":
            wrong_incomes = ["60000", "75000", "90000", "120000", "150000", "180000", "210000", "240000", "280000", "320000", "360000", "400000"]
            return rng.choice(wrong_incomes)
        elif qt == "checkbox":
            if rng.random() < 0.2:
                return "None"
            return rng.choice(ALL_CHECKBOXES)
        elif qt == "date":
            return f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/2026"
        return "Unknown"

    def _generate_wrong_answer(
        self, question_type: str, expected_answer: Optional[str], rng: random.Random
    ) -> str:
        expected_str = str(expected_answer) if expected_answer is not None else ""
        qt = question_type.lower()

        if qt in ["signature", "consistency"]:
            if "yes" in expected_str.lower():
                return "no"
            return "yes"

        elif qt == "category":
            candidates = [c for c in ALL_CATEGORIES if c.lower() != expected_str.lower()]
            return rng.choice(candidates) if candidates else "OBC"

        elif qt == "income_band":
            candidates = [b for b in ALL_INCOME_BANDS if b.lower() != expected_str.lower()]
            return rng.choice(candidates) if candidates else "Below 1 Lakh"

        elif qt == "checkbox_count":
            candidates = [str(i) for i in range(5) if str(i) != expected_str.strip()]
            return rng.choice(candidates) if candidates else "0"

        elif qt == "field_location":
            # Wrong answer: pick a different field label
            candidates = [loc for loc in ALL_FIELD_LOCATION_LABELS if loc.lower() != expected_str.lower()]
            return rng.choice(candidates) if candidates else "Category"

        elif qt == "income":
            wrong_incomes = ["50000", "75000", "100000", "120000", "200000", "350000", "500000"]
            digits = "".join(ch for ch in expected_str if ch.isdigit())
            candidates = [inc for inc in wrong_incomes if inc != digits]
            return rng.choice(candidates) if candidates else "100000"

        elif qt == "date":
            wrong_dates = ["2025-01-15", "2026-01-01", "2026-12-31", "2026-05-20", "2024-10-10"]
            candidates = [d for d in wrong_dates if d not in expected_str]
            return rng.choice(candidates) if candidates else "2025-01-15"

        elif qt == "checkbox":
            candidates = [cb for cb in ALL_CHECKBOXES if cb not in expected_str]
            if candidates and rng.random() < 0.7:
                return rng.choice(candidates)
            return "None" if expected_str != "None" else "Bonafide Student Certificate"

        else:
            return "Incorrect answer"


class GeminiModelProvider(BaseModelProvider):
    """Google Gemini API Provider."""

    def __init__(self, model_name: str = "gemini-3.5-flash", thinking: Optional[str] = "minimal"):
        super().__init__(model_name)
        self.thinking = thinking
        self.api_key = _get_api_key("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY environment variable is missing. "
                "Set GEMINI_API_KEY to evaluate using Gemini."
            )

    def _post_gemini(self, url: str, payload: Dict[str, Any], timeout: int = SINGLE_READ_TIMEOUT) -> Dict[str, Any]:
        """Send a POST request to Gemini generateContent with the configured read timeout."""
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _format_masked_error(self, exc: Exception) -> str:
        """Format HTTP/network exceptions while ensuring the API key is never exposed."""
        if isinstance(exc, urllib.error.HTTPError):
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8")
            except Exception:
                pass
            msg = f"HTTP {exc.code}: {exc.reason} - {err_body}"
        else:
            msg = f"{type(exc).__name__}: {exc}"
        if self.api_key:
            msg = msg.replace(self.api_key, "[MASKED]")
        return msg

    def _send_prompt(
        self,
        image_path: Optional[str],
        system_prompt: str,
        user_prompt: str,
        no_image: bool = False,
        max_tokens: int = 256,
        timeout: int = SINGLE_READ_TIMEOUT,
    ) -> str:
        parts: List[Dict[str, Any]] = [{"text": f"{system_prompt}\n\n{user_prompt}"}]

        if not no_image and image_path and str(image_path).strip():
            b64_data, mime_type = _encode_image_base64(image_path)
            parts.append({
                "inlineData": {
                    "mimeType": mime_type,
                    "data": b64_data,
                }
            })

        gen_cfg: Dict[str, Any] = {
            "temperature": 0.0,
            "maxOutputTokens": max_tokens,
        }
        if self.thinking and self.thinking.lower() == "minimal":
            if "gemini-2.5" in self.model_name.lower():
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
            else:
                gen_cfg["thinkingConfig"] = {"thinkingLevel": "minimal"}

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent"
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": parts,
                }
            ],
            "generationConfig": gen_cfg,
        }

        try:
            data = self._post_gemini(url, payload, timeout=timeout)
        except urllib.error.HTTPError as he:
            if he.code == 400:
                body_keys = list(payload.keys())
                gen_cfg = payload.get("generationConfig")
                gen_cfg_keys = list(gen_cfg.keys()) if isinstance(gen_cfg, dict) else []
                print(
                    f"    [HTTP 400] Request body keys: {body_keys} | "
                    f"generationConfig keys: {gen_cfg_keys}"
                )
                minimal_payload = {
                    "contents": [
                        {
                            "parts": parts,
                        }
                    ]
                }
                try:
                    data = self._post_gemini(url, minimal_payload, timeout=timeout)
                except Exception as exc2:
                    raise RuntimeError(self._format_masked_error(exc2)) from None
            else:
                raise RuntimeError(self._format_masked_error(he)) from None
        except Exception as exc:
            raise RuntimeError(self._format_masked_error(exc)) from None

        try:
            cand = data["candidates"][0]
            text_parts = [p.get("text", "") for p in cand.get("content", {}).get("parts", []) if "text" in p]
            answer = "".join(text_parts).strip()
        except (KeyError, IndexError) as err:
            raise RuntimeError(f"Unexpected response format from Gemini: {data}") from err

        if not answer:
            raise RuntimeError(f"Empty response from Gemini: {data}")
        return answer

    def ask(
        self,
        image_path: Optional[str],
        question: str,
        question_type: str = "",
        expected_answer: Optional[str] = None,
        seed: Optional[int] = None,
        no_image: bool = False,
    ) -> str:
        system_prompt, user_prompt = build_system_and_user_prompt(question, question_type)
        return self._send_prompt(
            image_path, system_prompt, user_prompt, no_image=no_image, max_tokens=256, timeout=SINGLE_READ_TIMEOUT
        )

    def ask_batch(
        self,
        image_path: Optional[str],
        questions: List[Dict[str, Any]],
        seed: Optional[int] = None,
        no_image: bool = False,
        question_seeds: Optional[List[int]] = None,
    ) -> str:
        system_prompt, user_prompt = build_batch_prompt(questions)
        return self._send_prompt(
            image_path, system_prompt, user_prompt, no_image=no_image, max_tokens=1024, timeout=BATCH_READ_TIMEOUT
        )


class OpenAIModelProvider(BaseModelProvider):
    """OpenAI API Provider."""

    def __init__(self, model_name: str = "gpt-4o-mini"):
        super().__init__(model_name)
        self.api_key = _get_api_key("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OPENAI_API_KEY environment variable is missing. "
                "Set OPENAI_API_KEY to evaluate using OpenAI."
            )

    def _send_prompt(
        self,
        image_path: Optional[str],
        system_prompt: str,
        user_prompt: str,
        no_image: bool = False,
        max_tokens: int = 100,
        timeout: int = SINGLE_READ_TIMEOUT,
    ) -> str:
        user_content: List[Dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        if not no_image and image_path and str(image_path).strip():
            b64_data, mime_type = _encode_image_base64(image_path)
            user_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mime_type};base64,{b64_data}"},
            })

        url = "https://api.openai.com/v1/chat/completions"
        payload = {
            "model": self.model_name,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        return data["choices"][0]["message"]["content"].strip()

    def ask(
        self,
        image_path: Optional[str],
        question: str,
        question_type: str = "",
        expected_answer: Optional[str] = None,
        seed: Optional[int] = None,
        no_image: bool = False,
    ) -> str:
        system_prompt, user_prompt = build_system_and_user_prompt(question, question_type)
        return self._send_prompt(
            image_path, system_prompt, user_prompt, no_image=no_image, max_tokens=100, timeout=SINGLE_READ_TIMEOUT
        )

    def ask_batch(
        self,
        image_path: Optional[str],
        questions: List[Dict[str, Any]],
        seed: Optional[int] = None,
        no_image: bool = False,
        question_seeds: Optional[List[int]] = None,
    ) -> str:
        system_prompt, user_prompt = build_batch_prompt(questions)
        return self._send_prompt(
            image_path, system_prompt, user_prompt, no_image=no_image, max_tokens=1024, timeout=BATCH_READ_TIMEOUT
        )


class AnthropicModelProvider(BaseModelProvider):
    """Anthropic Claude API Provider."""

    def __init__(self, model_name: str = "claude-3-5-sonnet-20241022"):
        super().__init__(model_name)
        self.api_key = _get_api_key("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY environment variable is missing. "
                "Set ANTHROPIC_API_KEY to evaluate using Anthropic."
            )

    def _send_prompt(
        self,
        image_path: Optional[str],
        system_prompt: str,
        user_prompt: str,
        no_image: bool = False,
        max_tokens: int = 100,
        timeout: int = SINGLE_READ_TIMEOUT,
    ) -> str:
        user_content: List[Dict[str, Any]] = []
        if not no_image and image_path and str(image_path).strip():
            b64_data, mime_type = _encode_image_base64(image_path)
            user_content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": mime_type,
                    "data": b64_data,
                },
            })
        user_content.append({"type": "text", "text": user_prompt})

        url = "https://api.anthropic.com/v1/messages"
        payload = {
            "model": self.model_name,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_content}],
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        return data["content"][0]["text"].strip()

    def ask(
        self,
        image_path: Optional[str],
        question: str,
        question_type: str = "",
        expected_answer: Optional[str] = None,
        seed: Optional[int] = None,
        no_image: bool = False,
    ) -> str:
        system_prompt, user_prompt = build_system_and_user_prompt(question, question_type)
        return self._send_prompt(
            image_path, system_prompt, user_prompt, no_image=no_image, max_tokens=100, timeout=SINGLE_READ_TIMEOUT
        )

    def ask_batch(
        self,
        image_path: Optional[str],
        questions: List[Dict[str, Any]],
        seed: Optional[int] = None,
        no_image: bool = False,
        question_seeds: Optional[List[int]] = None,
    ) -> str:
        system_prompt, user_prompt = build_batch_prompt(questions)
        return self._send_prompt(
            image_path, system_prompt, user_prompt, no_image=no_image, max_tokens=1024, timeout=BATCH_READ_TIMEOUT
        )


def get_provider(
    provider_name: str,
    model_name: Optional[str] = None,
    thinking: Optional[str] = "minimal",
) -> BaseModelProvider:
    """Factory to retrieve a configured model provider instance."""
    name = provider_name.strip().lower()
    selected_model = model_name or DEFAULT_MODELS.get(name, "default-model")

    if name == "mock":
        return MockModelProvider(model_name=selected_model)
    elif name == "gemini":
        return GeminiModelProvider(model_name=selected_model, thinking=thinking)
    elif name == "openai":
        return OpenAIModelProvider(model_name=selected_model)
    elif name == "anthropic":
        return AnthropicModelProvider(model_name=selected_model)
    else:
        raise ValueError(
            f"Unsupported provider: '{provider_name}'. "
            f"Supported providers: mock, gemini, openai, anthropic"
        )


def ask(
    image_path: Optional[str],
    question: str,
    provider: str = "mock",
    model: Optional[str] = None,
    question_type: str = "",
    expected_answer: Optional[str] = None,
    seed: Optional[int] = None,
    no_image: bool = False,
) -> str:
    """
    Common entry point to ask a multimodal question about an image (or blind text query).
    """
    prov = get_provider(provider, model)
    return prov.ask(
        image_path=image_path,
        question=question,
        question_type=question_type,
        expected_answer=expected_answer,
        seed=seed,
        no_image=no_image,
    )
