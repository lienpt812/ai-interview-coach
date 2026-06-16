from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"
DEFAULT_GEMINI_MODEL = "gemini-1.5-flash"


class LLMClientError(RuntimeError):
    pass


class LLMClient:
    def __init__(
        self,
        provider: str = "gemini",
        model: str | None = None,
        api_key: str | None = None,
        env_path: str | Path = ".env",
        timeout: int = 60,
    ) -> None:
        load_env_file(env_path)
        self.provider = provider.lower().strip()
        self.timeout = timeout

        if self.provider == "openai":
            self.model = model or os.getenv("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL
            self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        elif self.provider == "gemini":
            self.model = model or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
            self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        else:
            raise ValueError("provider must be 'gemini' or 'openai'.")

        if not self.api_key:
            env_name = "OPENAI_API_KEY" if self.provider == "openai" else "GEMINI_API_KEY"
            raise LLMClientError(
                f"Missing {env_name}. Put it in .env or pass api_key directly."
            )

    def __call__(self, prompt: str) -> str:
        if self.provider == "openai":
            return self._call_openai(prompt)
        return self._call_gemini(prompt)

    def _call_openai(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "input": prompt,
            "temperature": 0,
        }
        request = urllib.request.Request(
            "https://api.openai.com/v1/responses",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        data = _send_json_request(request, self.timeout)
        return _extract_openai_text(data)

    def _call_gemini(self, prompt: str) -> str:
        model = urllib.parse.quote(self.model, safe="")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:"
            f"generateContent?key={urllib.parse.quote(self.api_key or '', safe='')}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0,
                "responseMimeType": "application/json",
            },
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        data = _send_json_request(request, self.timeout)
        return _extract_gemini_text(data)


def build_llm_client(
    provider: str = "gemini",
    model: str | None = None,
    env_path: str | Path = ".env",
) -> LLMClient:
    return LLMClient(provider=provider, model=model, env_path=env_path)


def load_env_file(env_path: str | Path = ".env") -> None:
    path = Path(env_path)
    if not path.exists():
        return

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _send_json_request(request: urllib.request.Request, timeout: int) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        raise LLMClientError(f"LLM API HTTP error {exc.code}: {details}") from exc
    except urllib.error.URLError as exc:
        raise LLMClientError(f"Cannot connect to LLM API: {exc.reason}") from exc
    except json.JSONDecodeError as exc:
        raise LLMClientError("LLM API returned invalid JSON.") from exc


def _extract_openai_text(data: dict[str, Any]) -> str:
    if isinstance(data.get("output_text"), str):
        return data["output_text"]

    output = data.get("output", [])
    for item in output:
        for content in item.get("content", []):
            text = content.get("text")
            if isinstance(text, str):
                return text

    raise LLMClientError("OpenAI response did not contain text output.")


def _extract_gemini_text(data: dict[str, Any]) -> str:
    candidates = data.get("candidates", [])
    for candidate in candidates:
        content = candidate.get("content", {})
        for part in content.get("parts", []):
            text = part.get("text")
            if isinstance(text, str):
                return text

    raise LLMClientError("Gemini response did not contain text output.")
