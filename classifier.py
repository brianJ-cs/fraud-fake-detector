"""Bridge: the website calls classify(text); this hands it to 吳則顯's Gemini classifier
(scripts/run_gemini_zero_shot.py: analyze_message), which returns docs/資料格式.md section 2.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
from run_gemini_zero_shot import DEFAULT_MODEL, GeminiError, analyze_message, get_api_key  # noqa: E402
from factcheck.llm import FALLBACK  # noqa: E402

# Gemini usually answers in 1-3 s but now and then stalls for ~55 s. Rather than wait
# out the 60 s default and fail, give up after TIMEOUT and ask again, switching to the
# backup model on each retry (the same one factcheck/llm.py falls back to).
TIMEOUT = 20
MODELS = [DEFAULT_MODEL, FALLBACK, DEFAULT_MODEL]


def classify(text: str) -> dict:
    for attempt, model in enumerate(MODELS):
        try:
            return analyze_message(text, "web", model, get_api_key(), timeout=TIMEOUT)
        except GeminiError as e:
            if not e.retryable or attempt == len(MODELS) - 1:
                raise
    raise RuntimeError("unreachable")
