"""Structured extraction with a local LLM served by Ollama.

The JSON schema of ``LlmResumeResult`` is passed as ``format``, so Ollama constrains the model to that shape;
the answer is still validated with Pydantic. An invalid answer is retried once with the validation error
added to the conversation (at temperature 0 the same question gives the same answer). If it is still
invalid, the caller goes on with the dictionary result and the warning ``LLM_INVALID_OUTPUT``.

Ollama being down, a timeout or a missing model raise ``TransientError``: the job is retried, and on its last
attempt the task falls back to the dictionary result with ``LLM_UNAVAILABLE`` (see the contract).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import ValidationError

from app.config import Settings, get_settings
from app.errors import TransientError
from app.extract.schemas import LlmResumeResult, llm_json_schema

PROMPT_VERSION = "prompt-v1"
"""Stored as ``model_versions.version`` with the model name. Raise it when the prompt or the schema changes."""

PROMPT_FILE = Path(__file__).resolve().parent / "prompts" / "resume_v1.txt"
MAX_ATTEMPTS = 2

WARNING_INVALID_OUTPUT = "LLM_INVALID_OUTPUT"


@dataclass(frozen=True)
class LlmOutcome:
    result: Optional[LlmResumeResult]
    """None when every answer was invalid; ``warning`` is then set."""
    attempts: int
    """Calls made to the model (1 or 2)."""
    warning: Optional[str]
    seconds: float
    output_tokens: Optional[int]
    """Tokens generated over all calls, when Ollama reports them (to compare models)."""
    timings: Dict[str, float] = field(default_factory=dict)
    """Seconds spent by Ollama over all calls: ``load`` (model into memory), ``prompt`` (reading the resume,
    with ``promptTokens``) and ``generate`` (writing the answer). Empty when Ollama does not report them."""


class LlmExtractor:
    """Calls Ollama; one instance can be reused for many resumes."""

    def __init__(self, settings: Optional[Settings] = None, client: Any = None, model: Optional[str] = None) -> None:
        self._settings = settings or get_settings()
        self.model = model or self._settings.llm_model
        self._client = client if client is not None else _default_client(self._settings)
        self._schema = llm_json_schema()
        self._system_prompt = PROMPT_FILE.read_text(encoding="utf-8")

    def extract(self, resume_text: str) -> LlmOutcome:
        """Structured data of one resume. Raises TransientError when Ollama cannot answer."""
        started = time.perf_counter()
        messages: List[dict] = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": f"Resume text:\n<<<\n{resume_text}\n>>>"},
        ]
        output_tokens: Optional[int] = None
        timings: Dict[str, float] = {}
        for attempt in range(1, MAX_ATTEMPTS + 1):
            response = self._chat(messages)
            tokens = _get(response, "eval_count")
            if isinstance(tokens, int):
                output_tokens = (output_tokens or 0) + tokens
            _add_timings(timings, response)
            content = _get(_get(response, "message"), "content") or ""
            try:
                result = LlmResumeResult.model_validate_json(content)
            except ValidationError as ex:
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": _retry_message(ex)})
                continue
            return LlmOutcome(result, attempt, None, _elapsed(started), output_tokens, timings)
        return LlmOutcome(None, MAX_ATTEMPTS, WARNING_INVALID_OUTPUT, _elapsed(started), output_tokens, timings)

    def _chat(self, messages: List[dict]):
        import httpx
        import ollama

        try:
            return self._client.chat(
                model=self.model,
                messages=messages,
                format=self._schema,
                think=False,
                options={"temperature": 0, "num_ctx": self._settings.llm_num_ctx},
            )
        except ollama.ResponseError as ex:
            if ex.status_code == 404:
                raise TransientError("LLM_MODEL_NOT_FOUND", f"model {self.model} is not pulled in Ollama") from ex
            raise TransientError("LLM_UNAVAILABLE", f"Ollama answered with status {ex.status_code}") from ex
        except httpx.TimeoutException as ex:
            raise TransientError(
                "LLM_UNAVAILABLE", f"no answer within {self._settings.llm_timeout_seconds:g} seconds"
            ) from ex
        except (ConnectionError, httpx.TransportError) as ex:
            raise TransientError("LLM_UNAVAILABLE", f"cannot reach Ollama at {self._settings.ollama_url}") from ex


def _default_client(settings: Settings):
    import ollama

    return ollama.Client(host=settings.ollama_url, timeout=settings.llm_timeout_seconds)


def _retry_message(error: ValidationError) -> str:
    problems = "; ".join(
        f"{'.'.join(str(part) for part in item['loc']) or 'root'}: {item['msg']}"
        for item in error.errors(include_url=False, include_input=False)[:10]
    )
    return (
        f"That answer does not follow the schema ({problems}). "
        "Answer again with the complete JSON object following the schema exactly."
    )


_TIMING_FIELDS = (("load", "load_duration"), ("prompt", "prompt_eval_duration"), ("generate", "eval_duration"))


def _add_timings(timings: Dict[str, float], response: Any) -> None:
    """Adds Ollama's durations (nanoseconds) to ``timings`` in seconds."""
    for name, key in _TIMING_FIELDS:
        value = _get(response, key)
        if isinstance(value, (int, float)):
            timings[name] = round(timings.get(name, 0) + value / 1e9, 2)
    prompt_tokens = _get(response, "prompt_eval_count")
    if isinstance(prompt_tokens, int):
        timings["promptTokens"] = timings.get("promptTokens", 0) + prompt_tokens


def _get(obj: Any, key: str) -> Any:
    """Reads a field from an Ollama response object or a plain dict (used by tests)."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _elapsed(started: float) -> float:
    return round(time.perf_counter() - started, 2)
