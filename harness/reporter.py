"""Write human-readable and machine-readable result files.

Everything published as a benchmark result lives under the run directory:

    results/runs/{run_id}/
      manifest.json          # exact prompt, models, questions, timestamps
      raw/*.json             # verbatim model outputs (the evidence)
      verification.csv       # per-citation verdicts (auto vs human flagged)
      grading.csv            # blind answer grading sheet
      grading.mapping.json   # blind-label -> tool mapping (the key)
      metrics.json           # computed per-tool metrics
      summary.md             # the table to publish
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import List

from .scorer import ToolMetrics


def _fmt(v):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def write_metrics(metrics: List[ToolMetrics], run_dir: Path | str) -> Path:
    run_dir = Path(run_dir)
    path = run_dir / "metrics.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump([asdict(m) for m in metrics], f, indent=2, ensure_ascii=False)
    return path


def write_summary(metrics: List[ToolMetrics], run_dir: Path | str) -> Path:
    run_dir = Path(run_dir)
    md = run_dir / "summary.md"
    csv_path = run_dir / "summary.csv"

    headers = [
        "tool",
        "model",
        "n_responses",
        "n_citations",
        "n_evaluable",
        "hallucination_rate",
        "n_does_not_exist",
        "n_unsupported",
        "n_needs_human",
        "pinpoint_coverage",
        "expected_source_recall",
        "answer_correctness",
        "n_answers_graded",
    ]

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for m in metrics:
            w.writerow(
                [
                    m.tool,
                    m.model,
                    m.n_responses,
                    m.n_citations_total,
                    m.n_evaluable,
                    _fmt(m.hallucination_rate),
                    m.n_does_not_exist,
                    m.n_unsupported,
                    m.n_needs_human,
                    _fmt(m.pinpoint_coverage),
                    _fmt(m.expected_source_recall),
                    _fmt(m.answer_correctness),
                    m.n_answers_graded,
                ]
            )

    lines = [
        f"# Benchmark summary — {run_dir.name}",
        "",
        "Hallucination rate denominator excludes citations marked "
        "`needs_human` and `malformed` — those counts are shown separately. "
        "Always disclose the `n_needs_human` column when reporting hallucination_rate.",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for m in metrics:
        lines.append(
            "| "
            + " | ".join(
                [
                    m.tool,
                    m.model,
                    str(m.n_responses),
                    str(m.n_citations_total),
                    str(m.n_evaluable),
                    _fmt(m.hallucination_rate),
                    str(m.n_does_not_exist),
                    str(m.n_unsupported),
                    str(m.n_needs_human),
                    _fmt(m.pinpoint_coverage),
                    _fmt(m.expected_source_recall),
                    _fmt(m.answer_correctness),
                    str(m.n_answers_graded),
                ]
            )
            + " |"
        )
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md
