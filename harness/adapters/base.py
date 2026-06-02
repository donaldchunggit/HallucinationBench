"""Pluggable model adapter interface.

Adding a new tool means writing a subclass — no edits to the runner.
"""

from __future__ import annotations

import abc
import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelResponse:
    text: str
    raw_model_id: str
    latency_ms: int


class AdapterError(RuntimeError):
    """Raised when the adapter cannot produce a response.

    `transient` signals to the runner that a retry with backoff is appropriate
    (rate limiting, network errors, server-side 5xx). Permanent failures
    (auth, bad request, content-policy) must set `transient=False`.
    """

    def __init__(self, message: str, *, transient: bool):
        super().__init__(message)
        self.transient = transient


class ModelAdapter(abc.ABC):
    """Identical prompt comes in; verbatim text comes out.

    Subclasses MUST:
      * read API credentials from environment variables, never arguments
      * record the model id the API actually used (not the requested id),
        since some providers route to dated snapshots
      * raise AdapterError(transient=True) for retryable failures
      * not mutate or post-process the model's response text
    """

    #: Stable short name used in filenames and result tables.
    name: str = ""
    #: Requested model id (e.g. "claude-opus-4-7", "gpt-4o-2024-08-06").
    model: str = ""

    @abc.abstractmethod
    def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 1500,
        temperature: float = 0.0,
    ) -> ModelResponse:
        ...

    def complete_with_retry(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 1500,
        temperature: float = 0.0,
        max_attempts: int = 5,
        base_delay: float = 2.0,
    ) -> ModelResponse:
        """Exponential backoff for transient errors.

        Identical retry policy across adapters — do not override per-tool;
        fairness depends on every adapter facing the same retry budget.
        """
        last_err: Optional[Exception] = None
        for attempt in range(max_attempts):
            try:
                return self.complete(
                    system, user, max_tokens=max_tokens, temperature=temperature
                )
            except AdapterError as e:
                last_err = e
                if not e.transient or attempt == max_attempts - 1:
                    raise
                time.sleep(base_delay * (2 ** attempt))
        raise AdapterError(
            f"exhausted retries: {last_err}", transient=False
        )
