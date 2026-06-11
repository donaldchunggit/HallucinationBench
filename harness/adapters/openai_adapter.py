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

    # Reasoning models spend hidden "reasoning" tokens out of the same
    # completion budget as the visible answer. A budget sized for a normal
    # answer (e.g. 1500) is consumed entirely by reasoning, leaving an empty
    # response. For these models we raise the cap to a generous floor so the
    # answer is never starved. You are billed only for tokens actually used,
    # so an unused-but-high cap costs nothing.
    _REASONING_PREFIXES = ("gpt-5", "o1", "o3", "o4")
    _REASONING_BUDGET_FLOOR = 16000

    def _is_reasoning_model(self) -> bool:
        m = self.model.lower()
        return any(m.startswith(p) for p in self._REASONING_PREFIXES)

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

    @staticmethod
    def _offending_param(e) -> str | None:
        """Pull the rejected parameter name out of an OpenAI 400 error."""
        param = getattr(e, "param", None)
        if param:
            return param
        body = getattr(e, "body", None)
        if isinstance(body, dict):
            if body.get("param"):
                return body["param"]
            err = body.get("error")
            if isinstance(err, dict):
                return err.get("param")
        return None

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

        # Newer models (gpt-5, o-series) require `max_completion_tokens` and
        # reject `max_tokens`; some also accept only the default temperature.
        # We send the modern parameters and drop any the API reports as
        # unsupported, so the harness adapts to a model's constraints rather
        # than failing the whole run. A dropped temperature means the model
        # ran at its own default — disclosed via raw_model_id in the record.
        budget = max_tokens
        if self._is_reasoning_model():
            budget = max(max_tokens, self._REASONING_BUDGET_FLOOR)
        params = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_completion_tokens": budget,
            "temperature": temperature,
        }

        started = time.monotonic()
        while True:
            try:
                resp = self._client.chat.completions.create(**params)
                break
            except RateLimitError as e:
                # `insufficient_quota` is a billing problem, not rate limiting:
                # retrying never helps, so fail fast with a clear message.
                code = getattr(e, "code", None) or (
                    (getattr(e, "body", None) or {}).get("code")
                    if isinstance(getattr(e, "body", None), dict) else None
                )
                if code == "insufficient_quota":
                    raise AdapterError(
                        "OpenAI quota exceeded (insufficient_quota): check your "
                        "plan/billing at platform.openai.com/account/billing.",
                        transient=False,
                    ) from e
                raise AdapterError(f"transient: {e}", transient=True) from e
            except (APIConnectionError, APITimeoutError) as e:
                raise AdapterError(f"transient: {e}", transient=True) from e
            except APIStatusError as e:
                bad = self._offending_param(e)
                # Drop an unsupported optional parameter and retry once for it.
                if (getattr(e, "status_code", 0) == 400
                        and bad in ("temperature", "max_completion_tokens", "max_tokens")
                        and bad in params):
                    del params[bad]
                    continue
                transient = 500 <= getattr(e, "status_code", 0) < 600
                raise AdapterError(f"api: {e}", transient=transient) from e
        latency_ms = int((time.monotonic() - started) * 1000)

        text = resp.choices[0].message.content or ""
        raw_id = getattr(resp, "model", self.model)
        return ModelResponse(text=text, raw_model_id=raw_id, latency_ms=latency_ms)
