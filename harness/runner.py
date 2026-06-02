"""Run each question N times against each adapter and write raw outputs.

The runner never mutates model output. The on-disk JSON file is the
evidence. Re-scoring or re-parsing is done from those files, not from
in-memory data.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from .adapters import AdapterError, ModelAdapter
from .prompts import PROMPT_VERSION, SYSTEM_PROMPT, render_user_prompt
from .questions import Question


_RUN_NUM_RE = re.compile(r"^run-(\d+)_")


def _next_run_id(results_dir: Path) -> str:
    """Return the next sequential run id, formatted `run-N_YYYY-MM-DD`.

    The integer keeps incrementing across days so two runs on the same
    day never collide, and chronological order is obvious at a glance
    even when the same day produced several runs.
    """
    next_num = 1
    if results_dir.exists():
        for d in results_dir.iterdir():
            if not d.is_dir():
                continue
            m = _RUN_NUM_RE.match(d.name)
            if m:
                next_num = max(next_num, int(m.group(1)) + 1)
    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return f"run-{next_num}_{date}"


@dataclass
class RunRecord:
    run_id: str
    question_id: str
    tool: str
    model_requested: str
    model_returned: str
    run_index: int
    prompt_version: str
    system_prompt: str
    user_prompt: str
    response_text: str
    timestamp_utc: str
    latency_ms: int
    error: Optional[str] = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s)


def run_one(
    adapter: ModelAdapter,
    question: Question,
    *,
    run_index: int,
    run_id: str,
    out_dir: Path,
    max_tokens: int = 1500,
    temperature: float = 0.0,
) -> RunRecord:
    user_prompt = render_user_prompt(question.question)
    record = RunRecord(
        run_id=run_id,
        question_id=question.id,
        tool=adapter.name,
        model_requested=adapter.model,
        model_returned="",
        run_index=run_index,
        prompt_version=PROMPT_VERSION,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_text="",
        timestamp_utc=_utc_now_iso(),
        latency_ms=0,
    )
    try:
        resp = adapter.complete_with_retry(
            SYSTEM_PROMPT,
            user_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        record.response_text = resp.text
        record.model_returned = resp.raw_model_id
        record.latency_ms = resp.latency_ms
    except AdapterError as e:
        record.error = str(e)

    _write_record(record, out_dir)
    return record


def _write_record(record: RunRecord, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = (
        f"{_safe(record.tool)}__{_safe(record.model_requested)}__"
        f"{_safe(record.question_id)}__r{record.run_index}.json"
    )
    with (out_dir / fname).open("w", encoding="utf-8") as f:
        json.dump(asdict(record), f, indent=2, ensure_ascii=False)


def run_benchmark(
    adapters: List[ModelAdapter],
    questions: List[Question],
    *,
    n_runs: int = 3,
    results_dir: Path | str = "results/runs",
    run_id: Optional[str] = None,
    max_tokens: int = 1500,
    temperature: float = 0.0,
    workers: int = 1,
) -> Path:
    """Run every adapter against every question N times. Return the run directory."""
    results_dir = Path(results_dir)
    run_id = run_id or _next_run_id(results_dir)
    base = results_dir / run_id
    raw_dir = base / "raw"
    base.mkdir(parents=True, exist_ok=True)

    manifest = {
        "run_id": run_id,
        "started_utc": _utc_now_iso(),
        "prompt_version": PROMPT_VERSION,
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt_template": render_user_prompt("{question}"),
        "n_runs_per_question_per_tool": n_runs,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "adapters": [
            {"tool": a.name, "model_requested": a.model} for a in adapters
        ],
        "questions": [
            {
                "id": q.id,
                "is_sample": q.is_sample,
                "jurisdiction": q.jurisdiction,
                "practice_area": q.practice_area,
                "difficulty": q.difficulty,
            }
            for q in questions
        ],
    }
    with (base / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    tasks = [
        (adapter, question, run_index)
        for adapter in adapters
        for question in questions
        for run_index in range(n_runs)
    ]

    def _run_task(task):
        adapter, question, run_index = task
        result = run_one(
            adapter,
            question,
            run_index=run_index,
            run_id=run_id,
            out_dir=raw_dir,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        # Small sleep per worker to be polite to providers.
        time.sleep(0.25)
        return result

    if workers <= 1:
        for task in tasks:
            _run_task(task)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_run_task, task): task for task in tasks}
            for future in as_completed(futures):
                future.result()  # re-raise any exception from the worker

    manifest["finished_utc"] = _utc_now_iso()
    with (base / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    return base
