"""Small standard-library client for the Dory2.0 vLLM OpenAI API."""
from __future__ import annotations

import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class InferenceError(RuntimeError):
    """Raised when the inference server cannot complete a request."""


class VLLMClient:
    """OpenAI-compatible client that sets Dory2.0's per-request loop budget."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        timeout: float = 1800,
        temperature: float = 1.0,
        top_p: float = 0.95,
        max_tokens: int = 4096,
    ) -> None:
        clean_url = base_url.rstrip("/")
        self.endpoint = (
            clean_url + "/chat/completions"
            if clean_url.endswith("/v1")
            else clean_url + "/v1/chat/completions"
        )
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens

    def complete(self, prompt: str, loop_count: int) -> tuple[dict, float]:
        if loop_count not in (1, 2, 3, 4):
            raise ValueError("Dory2.0 loop_count must be one of 1, 2, 3, or 4")

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            # This is the documented Dory2.0 per-request vLLM extension.
            "vllm_xargs": {"num_loops": loop_count},
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key

        request = Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise InferenceError(
                f"vLLM returned HTTP {exc.code}: {detail[:2000]}"
            ) from exc
        except URLError as exc:
            raise InferenceError(
                f"Could not reach the vLLM server at {self.endpoint}: {exc.reason}"
            ) from exc
        except (TimeoutError, OSError) as exc:
            raise InferenceError(f"Inference request failed: {exc}") from exc
        elapsed = time.perf_counter() - started

        if not isinstance(data, dict) or not data.get("choices"):
            raise InferenceError(
                "Server response did not contain a non-empty 'choices' array"
            )
        return data, elapsed
