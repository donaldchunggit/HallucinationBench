"""Question store: load and validate the YAML question set."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml

from auscite import JURISDICTIONS

_DIFFICULTIES = ("easy", "medium", "hard")
_SOURCE_TYPES = ("case", "legislation")


@dataclass
class PrimarySource:
    type: str
    citation: str
    pinpoint: Optional[str] = None


@dataclass
class Question:
    id: str
    is_sample: bool
    question: str
    jurisdiction: str
    practice_area: str
    difficulty: str
    correct_answer: str
    primary_sources: List[PrimarySource] = field(default_factory=list)
    notes: Optional[str] = None


class QuestionStoreError(ValueError):
    """Raised when a question file fails validation."""


def _require(obj: dict, key: str, qid: str) -> object:
    if key not in obj:
        raise QuestionStoreError(f"question {qid!r}: missing required field {key!r}")
    return obj[key]


def _validate_question(raw: dict, index: int) -> Question:
    qid = raw.get("id", f"<index {index}>")
    sources_raw = _require(raw, "primary_sources", qid)
    if not isinstance(sources_raw, list) or not sources_raw:
        raise QuestionStoreError(
            f"question {qid!r}: primary_sources must be a non-empty list"
        )
    sources: List[PrimarySource] = []
    for s in sources_raw:
        stype = _require(s, "type", qid)
        if stype not in _SOURCE_TYPES:
            raise QuestionStoreError(
                f"question {qid!r}: source type {stype!r} not in {_SOURCE_TYPES}"
            )
        sources.append(
            PrimarySource(
                type=stype,
                citation=_require(s, "citation", qid),
                pinpoint=s.get("pinpoint"),
            )
        )

    jurisdiction = _require(raw, "jurisdiction", qid)
    if jurisdiction not in JURISDICTIONS:
        raise QuestionStoreError(
            f"question {qid!r}: jurisdiction {jurisdiction!r} not in {JURISDICTIONS}"
        )

    difficulty = _require(raw, "difficulty", qid)
    if difficulty not in _DIFFICULTIES:
        raise QuestionStoreError(
            f"question {qid!r}: difficulty {difficulty!r} not in {_DIFFICULTIES}"
        )

    return Question(
        id=qid,
        is_sample=bool(_require(raw, "is_sample", qid)),
        question=" ".join(_require(raw, "question", qid).split()),
        jurisdiction=jurisdiction,
        practice_area=_require(raw, "practice_area", qid),
        difficulty=difficulty,
        correct_answer=_require(raw, "correct_answer", qid),
        primary_sources=sources,
        notes=raw.get("notes"),
    )


def load_questions(
    path: Path | str, allow_samples: bool = False
) -> List[Question]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, list):
        raise QuestionStoreError(f"{path}: top-level YAML must be a list")
    questions = [_validate_question(q, i) for i, q in enumerate(data)]

    seen_ids: set = set()
    for q in questions:
        if q.id in seen_ids:
            raise QuestionStoreError(f"duplicate question id {q.id!r}")
        seen_ids.add(q.id)

    sample_count = sum(1 for q in questions if q.is_sample)
    if sample_count and not allow_samples:
        raise QuestionStoreError(
            f"{sample_count} of {len(questions)} questions are marked is_sample. "
            f"Pass allow_samples=True to run anyway (the published set must have none)."
        )
    return questions
