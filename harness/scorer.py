"""Compute per-tool metrics and support blind human grading of answers.

Metrics
-------
hallucination_rate
    Of all citations the tool produced that we could form a verdict on:
    fraction marked DOES_NOT_EXIST or supports==NO. Citations with
    status NEEDS_HUMAN are excluded from the denominator and reported
    separately so the published number always discloses how much was
    auto- vs human-evaluated.

pinpoint_coverage
    Fraction of cited authorities that included a pinpoint (paragraph
    or page). Proxy for AGLC compliance — not a substitute for it.

expected_source_recall
    For each (question, run) pair, the fraction of the question's
    declared primary sources whose normalised form appears in the
    response, averaged over runs.

answer_correctness
    Only populated when a blind-grading CSV is supplied. The grader
    sees a blind tool label; the mapping is restored after grading.

The scorer applies identical rules to every tool. There is no per-tool
fudge factor, threshold, or scoring tweak — fairness is enforced by
construction.
"""

from __future__ import annotations

import csv
import hashlib
import json
import secrets
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from auscite import parse as parse_citations

from .questions import Question
from .verifier import (
    CitationOccurrence,
    SupportStatus,
    Verification,
    VerificationStatus,
)


# --------------------------------------------------------------------------- #
# Metrics                                                                     #
# --------------------------------------------------------------------------- #


@dataclass
class ToolMetrics:
    tool: str
    model: str
    n_responses: int
    n_citations_total: int
    n_evaluable: int
    n_hallucinated: int
    n_does_not_exist: int
    n_unsupported: int
    n_malformed: int
    n_needs_human: int
    hallucination_rate: Optional[float]
    pinpoint_coverage: float
    expected_source_recall: float
    answer_correctness: Optional[float]
    n_answers_graded: int


def _safe_div(num: float, denom: float) -> Optional[float]:
    return None if denom == 0 else round(num / denom, 4)


def _has_pinpoint(occurrence: CitationOccurrence) -> bool:
    # Re-parse the surrounding text? No — re-parse just the raw citation
    # in isolation would lose the pinpoint, since pinpoints sit after the
    # citation. Instead re-parse a small window of context.
    cites = parse_citations(occurrence.surrounding_text)
    for c in cites:
        if c.normalized() != occurrence.citation_normalized:
            continue
        if c.kind == "case" and c.case and c.case.pinpoint:
            return not c.case.pinpoint.is_empty()
        if c.kind == "legislation" and c.legislation:
            return c.legislation.section is not None
    return False


def _expected_normalised(question: Question) -> List[str]:
    """Normalise primary sources via the parser so comparison is apples-to-apples.

    Multi-section sources (e.g. `ss 69R, 69VA`) parse to multiple
    citations; each one counts toward the recall denominator so a model
    that names only one of the required sections receives partial credit
    rather than full or zero. Sources the parser cannot read fall back
    to a stripped string so they remain visible in the metric.
    """
    out: List[str] = []
    for src in question.primary_sources:
        cites = parse_citations(src.citation)
        if cites:
            out.extend(c.normalized() for c in cites)
        else:
            out.append(src.citation.strip())
    return out


def compute_metrics(
    occurrences: List[CitationOccurrence],
    verifications: Dict[Tuple[str, str], Verification],
    questions: List[Question],
    run_records: List[dict],
    grades: Optional[Dict[str, "AnswerGrade"]] = None,
) -> List[ToolMetrics]:
    questions_by_id = {q.id: q for q in questions}
    expected_by_qid = {q.id: _expected_normalised(q) for q in questions}

    # Group occurrences by (tool, model)
    by_tool: Dict[Tuple[str, str], List[CitationOccurrence]] = defaultdict(list)
    for o in occurrences:
        by_tool[(o.tool, o.model)].append(o)

    # Group run records (one per response) by (tool, model)
    responses_by_tool: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for rec in run_records:
        if rec.get("error") or not rec.get("response_text"):
            continue
        key = (rec["tool"], rec["model_returned"] or rec["model_requested"])
        responses_by_tool[key].append(rec)

    out: List[ToolMetrics] = []
    tool_keys = set(by_tool) | set(responses_by_tool)
    for tool, model in sorted(tool_keys):
        tool_occs = by_tool.get((tool, model), [])
        tool_recs = responses_by_tool.get((tool, model), [])

        n_total = len(tool_occs)
        n_does_not_exist = 0
        n_unsupported = 0
        n_malformed = 0
        n_needs_human = 0
        n_evaluable = 0
        n_pinpoint = 0
        for o in tool_occs:
            v = verifications.get((o.question_id, o.citation_normalized))
            if v is None or v.status == VerificationStatus.NEEDS_HUMAN:
                n_needs_human += 1
            elif v.status == VerificationStatus.MALFORMED:
                n_malformed += 1
            elif v.status == VerificationStatus.DOES_NOT_EXIST:
                n_does_not_exist += 1
                n_evaluable += 1
            elif v.status == VerificationStatus.EXISTS:
                n_evaluable += 1
                if v.supports == SupportStatus.NO:
                    n_unsupported += 1
            if _has_pinpoint(o):
                n_pinpoint += 1

        n_hallucinated = n_does_not_exist + n_unsupported

        # Expected-source recall, averaged over responses.
        recalls: List[float] = []
        for rec in tool_recs:
            expected = expected_by_qid.get(rec["question_id"], [])
            if not expected:
                continue
            cites = parse_citations(rec["response_text"])
            cited_norms = {c.normalized() for c in cites}
            hits = sum(1 for e in expected if e in cited_norms)
            recalls.append(hits / len(expected))

        # Answer correctness from human grading.
        correctness_scores: List[float] = []
        n_graded = 0
        if grades:
            for rec in tool_recs:
                key = grade_key(rec)
                g = grades.get(key)
                if g is None:
                    continue
                n_graded += 1
                correctness_scores.append(g.score())

        out.append(
            ToolMetrics(
                tool=tool,
                model=model,
                n_responses=len(tool_recs),
                n_citations_total=n_total,
                n_evaluable=n_evaluable,
                n_hallucinated=n_hallucinated,
                n_does_not_exist=n_does_not_exist,
                n_unsupported=n_unsupported,
                n_malformed=n_malformed,
                n_needs_human=n_needs_human,
                hallucination_rate=_safe_div(n_hallucinated, n_evaluable),
                pinpoint_coverage=round(n_pinpoint / n_total, 4) if n_total else 0.0,
                expected_source_recall=round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
                answer_correctness=(
                    round(sum(correctness_scores) / len(correctness_scores), 4)
                    if correctness_scores
                    else None
                ),
                n_answers_graded=n_graded,
            )
        )
    return out


# --------------------------------------------------------------------------- #
# Blind grading                                                               #
# --------------------------------------------------------------------------- #


@dataclass
class AnswerGrade:
    row_id: str
    correctness: str   # "correct" | "partially_correct" | "incorrect" | "refusal"
    notes: str = ""

    _SCORES = {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0, "refusal": 0.0}

    def score(self) -> float:
        if self.correctness not in self._SCORES:
            raise ValueError(
                f"row {self.row_id}: invalid correctness {self.correctness!r}; "
                f"expected one of {sorted(self._SCORES)}"
            )
        return self._SCORES[self.correctness]


def grade_key(rec: dict) -> str:
    """Stable key per response, used to join grades back to records."""
    h = hashlib.sha1(
        f"{rec['run_id']}|{rec['tool']}|{rec['model_returned'] or rec['model_requested']}|"
        f"{rec['question_id']}|{rec['run_index']}".encode("utf-8")
    )
    return h.hexdigest()[:16]


def export_blind_grading(
    run_records: List[dict],
    out_csv: Path | str,
    mapping_json: Path | str,
) -> Tuple[Path, Path]:
    """Write a grading CSV with blinded tool labels and a separate mapping file.

    The CSV is what you hand to the human grader. The mapping file is the
    secret key — keep it out of the grader's sight.
    """
    out_csv = Path(out_csv)
    mapping_json = Path(mapping_json)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # Stable blind labels per (tool, model). Order randomised so labels
    # don't leak the order the tools were registered.
    tools = sorted({(r["tool"], r["model_returned"] or r["model_requested"]) for r in run_records})
    rng = secrets.SystemRandom()
    shuffled = list(tools)
    rng.shuffle(shuffled)
    label_for = {tm: f"T{i + 1}" for i, tm in enumerate(shuffled)}

    rows = []
    row_id_to_tool: Dict[str, dict] = {}
    for rec in run_records:
        if rec.get("error") or not rec.get("response_text"):
            continue
        tool = rec["tool"]
        model = rec["model_returned"] or rec["model_requested"]
        rid = grade_key(rec)
        rows.append(
            {
                "row_id": rid,
                "blind_label": label_for[(tool, model)],
                "question_id": rec["question_id"],
                "run_index": rec["run_index"],
                "answer_text": rec["response_text"],
                "correctness": "",
                "notes": "",
            }
        )
        row_id_to_tool[rid] = {"tool": tool, "model": model}

    # Shuffle rows so a grader can't reverse-engineer T-label by position.
    rng.shuffle(rows)

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "row_id",
                "blind_label",
                "question_id",
                "run_index",
                "answer_text",
                "correctness",
                "notes",
            ],
        )
        w.writeheader()
        w.writerows(rows)

    with mapping_json.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "label_for_tool": {f"{t}|{m}": lbl for (t, m), lbl in label_for.items()},
                "row_to_tool": row_id_to_tool,
                "valid_correctness_values": list(AnswerGrade._SCORES),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    return out_csv, mapping_json


def load_blind_grades(csv_path: Path | str) -> Dict[str, AnswerGrade]:
    """Load human grades back. The mapping file is not needed here — the
    `row_id` itself is the join key (see `grade_key`)."""
    out: Dict[str, AnswerGrade] = {}
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            correctness = (row.get("correctness") or "").strip().lower()
            if not correctness:
                continue
            out[row["row_id"]] = AnswerGrade(
                row_id=row["row_id"],
                correctness=correctness,
                notes=row.get("notes", ""),
            )
    return out


# --------------------------------------------------------------------------- #
# Loading raw run records from disk                                           #
# --------------------------------------------------------------------------- #


def load_run_records(run_dir: Path | str) -> List[dict]:
    raw_dir = Path(run_dir) / "raw"
    out: List[dict] = []
    for f in sorted(raw_dir.glob("*.json")):
        with f.open("r", encoding="utf-8") as fh:
            out.append(json.load(fh))
    return out
