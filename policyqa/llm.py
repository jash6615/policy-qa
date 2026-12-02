"""Tiny client for a local Ollama model (no extra dependencies, standard library only).

Configuration comes from environment variables, so no code change is needed on another machine:
  LLM_BASE_URL  e.g. http://localhost:11434   (default if unset)
  LLM_MODEL     e.g. gemma3:1b                 (required - never hardcoded)
Optional tuning: LLM_TIMEOUT (seconds, default 300), LLM_NUM_CTX (context tokens, default 8192).
"""
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


class LLMError(Exception):
    """Anything that stops us getting a usable answer from the model. The message is user-readable."""


@dataclass
class LLMConfig:
    base_url: str
    model: str
    timeout: float = 300.0
    num_ctx: int = 8192

    @classmethod
    def from_env(cls) -> "LLMConfig":
        base = os.environ.get("LLM_BASE_URL", "http://localhost:11434").strip().rstrip("/")
        if base.endswith("/v1"):               # accept the OpenAI-style address too
            base = base[:-3]
        model = os.environ.get("LLM_MODEL", "").strip()
        if not model:
            raise LLMError('LLM_MODEL is not set. In PowerShell run:  $env:LLM_MODEL = "gemma3:1b"')
        try:
            timeout = float(os.environ.get("LLM_TIMEOUT", "300"))
            num_ctx = int(os.environ.get("LLM_NUM_CTX", "8192"))
        except ValueError as e:
            raise LLMError(f"LLM_TIMEOUT / LLM_NUM_CTX must be numbers ({e})") from e
        return cls(base_url=base, model=model, timeout=timeout, num_ctx=num_ctx)


def parse_json(text: str) -> dict:
    """Parse a model reply into a dict, tolerating ```json fences and text around the object."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    candidates = [cleaned]
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        candidates.append(cleaned[start:end + 1])
    for c in candidates:
        try:
            value = json.loads(c)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise LLMError(f"Model did not return a JSON object. Reply started with: {text[:120]!r}")


class LLMClient:
    def __init__(self, config: LLMConfig, retries: int = 3, backoff: float = 2.0):
        self.config, self.retries, self.backoff = config, retries, backoff

    def _post(self, payload: dict) -> dict:
        url = f"{self.config.base_url}/api/chat"
        body = json.dumps(payload).encode("utf-8")
        last_error = "unknown error"
        for attempt in range(1, self.retries + 1):
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.config.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", errors="replace")[:300]
                if e.code == 404:
                    raise LLMError(f"Model '{self.config.model}' was not found by Ollama at "
                                   f"{self.config.base_url}. Run:  ollama pull {self.config.model}  ({detail})") from e
                if e.code < 500:
                    raise LLMError(f"Ollama rejected the request (HTTP {e.code}): {detail}") from e
                last_error = f"Ollama server error (HTTP {e.code}): {detail}"
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                reason = getattr(e, "reason", e)
                last_error = (f"Could not reach Ollama at {self.config.base_url} ({reason}). "
                              f"Is Ollama running? Is LLM_BASE_URL correct?")
            if attempt < self.retries:
                time.sleep(self.backoff * attempt)
        raise LLMError(last_error)

    def chat(self, system: str, user: str, json_mode: bool = True, max_tokens: int = 800) -> str:
        payload = {
            "model": self.config.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "options": {"temperature": 0, "num_ctx": self.config.num_ctx, "num_predict": max_tokens},
        }
        if json_mode:
            payload["format"] = "json"   # Ollama forces syntactically valid JSON output
        data = self._post(payload)
        try:
            return data["message"]["content"]
        except (KeyError, TypeError) as e:
            raise LLMError(f"Unexpected reply from Ollama: {str(data)[:200]}") from e

    def chat_json(self, system: str, user: str, max_tokens: int = 800) -> dict:
        """Ask for JSON and parse it; if the first reply is unusable, retry once with a reminder."""
        reply = self.chat(system, user, json_mode=True, max_tokens=max_tokens)
        try:
            return parse_json(reply)
        except LLMError:
            reminder = user + "\n\nReturn ONLY one valid JSON object and nothing else."
            return parse_json(self.chat(system, reminder, json_mode=True, max_tokens=max_tokens))