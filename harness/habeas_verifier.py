"""Habeas citation verification and Q&A parsing helpers.

All interactive logic lives in benchmark.py cmd_habeas.
This module provides the pure functions it calls:
  - build_qa_bulk_prompt / parse_qa_bulk_response  (Q&A step)
  - build_verify_prompt / parse_verify_response    (citation step)
  - load_pending / write_verdicts                  (verification.csv I/O)
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

from harness.prompts import render_user_prompt

SENTINEL = "---END---"
HAIKU_MODEL = "claude-haiku-4-5-20251001"

# --------------------------------------------------------------------------- #
# Q&A — bulk prompt + parse                                                    #
# --------------------------------------------------------------------------- #

_QA_SCHEMA = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label":         {"type": "string"},
                    "question_id":   {"type": "string"},
                    "response_text": {"type": "string"},
                },
                "required": ["label", "question_id", "response_text"],
            },
        }
    },
    "required": ["answers"],
}


def build_qa_bulk_prompt(tasks: list) -> str:
    """One combined prompt for a batch of (question, run_index, fpath) tasks."""
    lines = [
        f"Please provide a separate Legal Research Summary for each of the "
        f"{len(tasks)} Australian legal questions below.",
        "",
        "Start each answer with the exact label shown (e.g. ===ANSWER Q1===).",
        "",
        "=" * 64,
    ]
    for i, (q, _ri, _fp) in enumerate(tasks, 1):
        lines += ["", f"===QUESTION Q{i} ({q.id})===", "", render_user_prompt(q.question)]
    lines += ["", "=" * 64]
    return "\n".join(lines)


def parse_qa_bulk_response(client, prompt: str, pasted: str, tasks: list) -> Dict[str, str]:
    """Haiku forced-tool-use: split combined Habeas response → {question_id: text}."""
    expected = [{"label": f"Q{i}", "question_id": q.id} for i, (q, _, __) in enumerate(tasks, 1)]
    resp = client.messages.create(
        model=HAIKU_MODEL,
        max_tokens=8192,
        system=(
            "Split a combined legal-research response into individual answers. "
            "Questions were labeled Q1, Q2, … and answers should start with "
            "===ANSWER Q1===, etc. Return the full text for each. "
            "Return an empty string for any unanswered question."
        ),
        messages=[{"role": "user", "content": (
            f"Expected labels/IDs: {expected}\n\n"
            f"PROMPT:\n{prompt}\n\n"
            f"HABEAS RESPONSE:\n{pasted}\n\n"
            "Extract each answer."
        )}],
        tools=[{"name": "record_answers", "description": "Record Q&A answers",
                "input_schema": _QA_SCHEMA}],
        tool_choice={"type": "tool", "name": "record_answers"},
    )
    result: Dict[str, str] = {}
    for block in resp.content:
        if getattr(block, "type", None) == "tool_use" and block.name == "record_answers":
            for item in block.input.get("answers", []):
                qid = item.get("question_id", "")
                if qid:
                    result[qid] = (item.get("response_text") or "").strip()
    return result


# --------------------------------------------------------------------------- #
# Citation verification — prompt + parse                                       #
# --------------------------------------------------------------------------- #

_VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id":       {"type": "string"},
                    "status":   {"type": "string",
                                 "enum": ["exists", "does_not_exist", "malformed", "needs_human"]},
                    "supports": {"type": "string",
                                 "enum": ["yes", "no", "partial", "n/a", "needs_human"]},
                    "notes":    {"type": "string"},
                },
                "required": ["id", "status", "supports", "notes"],
            },
        }
    },
    "required": ["results"],
}


def build_verify_prompt(items: List[dict], batch_num: int, total_batches: int) -> str:
    """Prompt asking Habeas to verify a batch of citations."""
    lines = [
        f"Citation verification — batch {batch_num} of {total_batches}",
        "",
        "For each citation below provide:",
        "  1. EXISTS / DOES_NOT_EXIST / MALFORMED",
        "  2. SUPPORTS / PARTIALLY_SUPPORTS / DOES_NOT_SUPPORT / N_A",
        "     (N_A for legislation where support is not applicable)",
        "  3. One sentence explaining your finding.",
        "",
        "Label each answer with its ID exactly as shown (e.g. 'cit-12:').",
        "=" * 64,
    ]
    for item in items:
        lines += [
            "",
            f"{item['_cit_id']}:",
            f"  Citation : {item['citation_normalized']}",
            f"  Type     : {item['kind']}",
            f"  Topic    : {item['question_topic']}",
            f"  Context  : ...{item['sample_context']}...",
        ]
    lines += ["", "=" * 64]
    return "\n".join(lines)


def parse_verify_response(client, prompt: str, pasted: str, expected_ids: List[str]) -> List[dict]:
    """Haiku forced-tool-use: parse free-text Habeas response → structured verdicts."""
    resp = client.messages.create(
        model=HAIKU_MODEL,
        max_tokens=2048,
        system=(
            "Extract structured citation-verification verdicts from a legal researcher's answer. "
            "For any ID not clearly addressed, default to "
            "status='needs_human', supports='needs_human', notes='not addressed'."
        ),
        messages=[{"role": "user", "content": (
            f"Citation IDs: {', '.join(expected_ids)}\n\n"
            f"PROMPT:\n{prompt}\n\n"
            f"HABEAS RESPONSE:\n{pasted}\n\n"
            "Extract a verdict for every ID."
        )}],
        tools=[{"name": "record_verdicts", "description": "Record citation verdicts",
                "input_schema": _VERIFY_SCHEMA}],
        tool_choice={"type": "tool", "name": "record_verdicts"},
    )
    for block in resp.content:
        if getattr(block, "type", None) == "tool_use" and block.name == "record_verdicts":
            return block.input.get("results", [])
    return []


# --------------------------------------------------------------------------- #
# Independent auto-verification (for citations Habeas itself produced)        #
# --------------------------------------------------------------------------- #


_AUTO_VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id":       {"type": "string"},
                    "status":   {"type": "string",
                                 "enum": ["exists", "does_not_exist", "malformed", "needs_human"]},
                    "supports": {"type": "string",
                                 "enum": ["yes", "no", "partial", "n/a", "needs_human"]},
                    "notes":    {"type": "string"},
                },
                "required": ["id", "status", "supports", "notes"],
            },
        }
    },
    "required": ["verdicts"],
}


def auto_verify_via_claude(client, rows: List[dict]) -> List[dict]:
    """Ask Claude to verify citations that were only produced by Habeas.

    Using Claude as the oracle here avoids Habeas marking its own homework.
    Returns a list of verdict dicts keyed by the row's _cit_id.
    """
    items = "\n".join(
        f"{row['_cit_id']}: {row['citation_normalized']} "
        f"[{row['kind']}] — context: ...{row['sample_context']}..."
        for row in rows
    )
    resp = client.messages.create(
        model=HAIKU_MODEL,
        max_tokens=2048,
        system=(
            "You are verifying Australian legal citations. For each citation, "
            "state whether it EXISTS, DOES_NOT_EXIST, or is MALFORMED, "
            "and whether it SUPPORTS, does not support (NO), PARTIALLY supports, "
            "or N_A (for legislation). Be conservative — if uncertain, use needs_human."
        ),
        messages=[{"role": "user", "content": (
            f"Please verify these Australian legal citations:\n\n{items}"
        )}],
        tools=[{"name": "record_verdicts", "description": "Record verdicts",
                "input_schema": _AUTO_VERIFY_SCHEMA}],
        tool_choice={"type": "tool", "name": "record_verdicts"},
    )
    for block in resp.content:
        if getattr(block, "type", None) == "tool_use" and block.name == "record_verdicts":
            return block.input.get("verdicts", [])
    return []


# --------------------------------------------------------------------------- #
# Primary source audit prompt (for audit command)                              #
# --------------------------------------------------------------------------- #


def build_audit_prompt(sources: List[dict], batch_num: int, total: int) -> str:
    """Prompt to verify primary sources from questions.yaml."""
    lines = [
        f"Primary source audit — batch {batch_num} of {total}",
        "",
        "For each source, confirm:",
        "  1. The citation EXISTS and is correctly formatted",
        "  2. It is still GOOD LAW (not overruled, not repealed)",
        "  3. One sentence: what it stands for",
        "",
        "Label each answer with its ID (e.g. 'src-1:').",
        "=" * 64,
    ]
    for src in sources:
        lines += [
            "",
            f"{src['_src_id']}:",
            f"  Citation     : {src['citation']}",
            f"  Question     : {src['question_id']}",
            f"  Practice area: {src['practice_area']}",
        ]
    lines += ["", "=" * 64]
    return "\n".join(lines)


_AUDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id":          {"type": "string"},
                    "exists":      {"type": "boolean"},
                    "good_law":    {"type": "boolean"},
                    "notes":       {"type": "string"},
                },
                "required": ["id", "exists", "good_law", "notes"],
            },
        }
    },
    "required": ["results"],
}


def parse_audit_response(client, prompt: str, pasted: str, expected_ids: List[str]) -> List[dict]:
    """Haiku parse of a primary source audit response."""
    resp = client.messages.create(
        model=HAIKU_MODEL,
        max_tokens=2048,
        system="Extract structured audit verdicts for Australian legal primary sources.",
        messages=[{"role": "user", "content": (
            f"IDs: {', '.join(expected_ids)}\n\n"
            f"PROMPT:\n{prompt}\n\nHABEAS RESPONSE:\n{pasted}\n\nExtract each verdict."
        )}],
        tools=[{"name": "record_audit", "description": "Record audit verdicts",
                "input_schema": _AUDIT_SCHEMA}],
        tool_choice={"type": "tool", "name": "record_audit"},
    )
    for block in resp.content:
        if getattr(block, "type", None) == "tool_use" and block.name == "record_audit":
            return block.input.get("results", [])
    return []


# --------------------------------------------------------------------------- #
# verification.csv I/O                                                         #
# --------------------------------------------------------------------------- #


def load_pending(csv_path: Path) -> List[dict]:
    """Return rows still needing a human verdict.

    A row is pending if its existence (`status`) OR its support (`supports`)
    is still `needs_human`. This matters once the corpus backend has
    auto-confirmed existence for a case but left the support judgment open:
    the row must stay in the queue so the support question still gets
    answered, even though existence is settled.
    """
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return [
            r
            for r in csv.DictReader(f)
            if r.get("status") == "needs_human" or r.get("supports") == "needs_human"
        ]


def write_verdicts(csv_path: Path, verdicts_by_id: Dict[str, dict]) -> int:
    """Patch verification.csv in-place. Returns number of rows updated."""
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    updated = 0
    for row in rows:
        cit_id = f"cit-{row['row_id']}"
        v = verdicts_by_id.get(cit_id)
        if not v or v.get("status") in ("needs_human", ""):
            continue
        row["status"] = v["status"]
        row["supports"] = v["supports"]
        row["notes"] = ((v.get("notes") or "").strip() + " [habeas]").strip()
        updated += 1

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return updated
