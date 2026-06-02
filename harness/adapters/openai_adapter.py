"""OpenAI adapter.

Reads OPENAI_API_KEY from the environment. The SDK is imported lazily so
the harness still works when only one provider's SDK is installed.
"""

from __future__ import annotations

import os
import time

from .base import AdapterError, ModelAdapter, ModelResponse


class OpenAIAdapter(ModelAdapter):
    name = "openai"

    def __init__(self, model: str):
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as e:
            raise AdapterError(
                f"openai SDK not installed: {e}", transient=False
            ) from e

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise AdapterError(
                "OPENAI_API_KEY not set in environment", transient=False
            )
        self._client = OpenAI(api_key=api_key)
        self.model = model

    def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 1500,
        temperature: float = 0.0,
    ) -> ModelResponse:
        from openai import (  # type: ignore
            APIConnectionError,
            APIStatusError,
            APITimeoutError,
            RateLimitError,
        )

        started = time.monotonic()
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                max_tokens=max_tokens,
                temperature=temperature,
            )
        except (RateLimitError, APIConnectionError, APITimeoutError) as e:
            raise AdapterError(f"transient: {e}", transient=True) from e
        except APIStatusError as e:
            transient = 500 <= getattr(e, "status_code", 0) < 600
            raise AdapterError(f"api: {e}", transient=transient) from e
        latency_ms = int((time.monotonic() - started) * 1000)

        text = resp.choices[0].message.content or ""
        raw_id = getattr(resp, "model", self.model)
        return ModelResponse(text=text, raw_model_id=raw_id, latency_ms=latency_ms)
