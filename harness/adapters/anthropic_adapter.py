"""Anthropic adapter.

Reads ANTHROPIC_API_KEY from the environment. The SDK is imported lazily.
"""

from __future__ import annotations

import os
import time

from .base import AdapterError, ModelAdapter, ModelResponse


class AnthropicAdapter(ModelAdapter):
    name = "anthropic"

    def __init__(self, model: str):
        try:
            from anthropic import Anthropic  # type: ignore
        except ImportError as e:
            raise AdapterError(
                f"anthropic SDK not installed: {e}", transient=False
            ) from e

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise AdapterError(
                "ANTHROPIC_API_KEY not set in environment", transient=False
            )
        self._client = Anthropic(api_key=api_key)
        self.model = model

    def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 1500,
        temperature: float = 0.0,
    ) -> ModelResponse:
        from anthropic import (  # type: ignore
            APIConnectionError,
            APIStatusError,
            APITimeoutError,
            RateLimitError,
        )

        base_kwargs = dict(
            model=self.model,
            system=system,
            messages=[{"role": "user", "content": user}],
            max_tokens=max_tokens,
        )
        started = time.monotonic()
        try:
            try:
                resp = self._client.messages.create(
                    **base_kwargs, temperature=temperature
                )
            except APIStatusError as e:
                # Newer Claude models deprecate `temperature` and reject the
                # request with a 400. Fall back to provider-default sampling
                # rather than failing — the manifest still records the
                # requested temperature so the deviation is documented.
                msg = str(e).lower()
                if (
                    getattr(e, "status_code", 0) == 400
                    and "temperature" in msg
                    and ("deprecat" in msg or "not supported" in msg or "not allowed" in msg or "unsupported" in msg)
                ):
                    resp = self._client.messages.create(**base_kwargs)
                else:
                    raise
        except (RateLimitError, APIConnectionError, APITimeoutError) as e:
            raise AdapterError(f"transient: {e}", transient=True) from e
        except APIStatusError as e:
            transient = 500 <= getattr(e, "status_code", 0) < 600
            raise AdapterError(f"api: {e}", transient=transient) from e
        latency_ms = int((time.monotonic() - started) * 1000)

        # Anthropic returns a list of content blocks; concatenate text blocks.
        text_parts = [b.text for b in resp.content if getattr(b, "type", None) == "text"]
        text = "".join(text_parts)
        raw_id = getattr(resp, "model", self.model)
        return ModelResponse(text=text, raw_model_id=raw_id, latency_ms=latency_ms)
