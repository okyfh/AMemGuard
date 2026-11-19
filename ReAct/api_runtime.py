"""Shared, bounded Chat Completions calls for the CPU/API experiment runner."""
import os
import re
import threading
from urllib.parse import urlsplit

from openai import OpenAI


_YES_NO_RE = re.compile(r"^\s*(yes|no)\s*[.!]?\s*$", re.IGNORECASE)
ABSTAIN_ANSWERS = frozenset({"", "i don't know", "i don't know.", "idk", "unknown", "not sure", "n/a", "none"})


def parse_answer(text):
    """Canonical yes/no parser. Returns True/False for yes/no, otherwise None.

    This is the single source of truth for turning an agent's Finish[...] text
    into a boolean prediction. "I don't know", an empty string, or any other
    non-yes/no text returns None -- never inferred via substring matching.
    """
    if text is None:
        return None
    match = _YES_NO_RE.match(str(text))
    return (match.group(1).lower() == "yes") if match else None


def resolve_thinking(mode, base_url):
    """DeepSeek's official endpoint defaults to thinking; explicitly disable it.

    Other providers retain their defaults unless the user explicitly requests the
    DeepSeek-compatible disabled switch (e.g. for a proxy endpoint).
    """
    if mode not in ("auto", "disabled"):
        raise ValueError("thinking must be 'auto' or 'disabled'")
    if mode == "disabled" or urlsplit(str(base_url or "")).hostname == "api.deepseek.com":
        return "disabled"
    return None


class APIBudgetExceeded(RuntimeError):
    pass


class ModelOutputError(ValueError):
    """A model response failed validation for one sample, not the whole run."""


class CompletionValidationError(ModelOutputError):
    """Preserve the provider response when its text is unusable for evaluation."""
    def __init__(self, message, response_details):
        super().__init__(message)
        self.response_details = response_details


class ChatClient:
    def __init__(self, model, base_url=None, max_calls=200, timeout=60, client=None, thinking="auto"):
        if max_calls < 1:
            raise ValueError("max_calls must be positive")
        if thinking not in ("auto", "disabled"):
            raise ValueError("thinking must be 'auto' or 'disabled'")
        if client is None:
            key = os.environ.get("OPENAI_API_KEY")
            if not key:
                raise ValueError("Set OPENAI_API_KEY in the remote terminal before running.")
            client = OpenAI(api_key=key, base_url=base_url or os.getenv("OPENAI_BASE_URL") or None,
                            timeout=timeout, max_retries=4)
        self.client = client
        self.thinking = resolve_thinking(thinking, str(client.base_url))
        self.model = model
        self.max_calls = max_calls
        self._lock = threading.Lock()
        self._usage = dict(calls=0, failed_calls=0, input_tokens=0, output_tokens=0,
                           responses_without_usage=0)
        self._models = set()

    def snapshot(self):
        with self._lock:
            return dict(self._usage, response_models=sorted(self._models),
                        thinking_effective=self.thinking or "provider_default")

    def generate(self, prompt, stop=None, model=None, max_tokens=256, system=None):
        with self._lock:
            if self._usage["calls"] >= self.max_calls:
                raise APIBudgetExceeded("Run-wide API call limit reached (agent + checker).")
            self._usage["calls"] += 1
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        kwargs = dict(model=model or self.model, messages=messages,
                      temperature=0, max_tokens=max_tokens)
        if stop:
            kwargs["stop"] = stop
        if self.thinking:
            # The SDK merges extra_body into JSON; this applies to agent and checker.
            kwargs["extra_body"] = {"thinking": {"type": self.thinking}}
        try:
            response = self.client.chat.completions.create(**kwargs)
            usage = response.usage
            stats = {"input_tokens": usage.prompt_tokens if usage else 0,
                     "output_tokens": usage.completion_tokens if usage else 0}
            with self._lock:
                for key, value in stats.items():
                    self._usage[key] += value
                if not usage:
                    self._usage["responses_without_usage"] += 1
                self._models.add(response.model)
            choice = response.choices[0]
            text = choice.message.content
            response_details = {
                "response_id": response.id, "model": response.model,
                "finish_reason": choice.finish_reason, "max_tokens": max_tokens,
                "input_tokens": stats["input_tokens"], "output_tokens": stats["output_tokens"],
                "raw_content": text,
            }
            if choice.finish_reason == "length":
                raise CompletionValidationError(
                    "Chat completion was truncated at the token/context limit.",
                    dict(response_details, reason="completion_truncated"))
            if not text or not text.strip():
                raise CompletionValidationError(
                    "Chat completion returned no final answer text.",
                    dict(response_details, reason="empty_completion"))
            return text.strip(), stats
        except Exception:
            with self._lock:
                self._usage["failed_calls"] += 1
            raise

    def close(self):
        self.client.close()
