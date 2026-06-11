"""Australian Legal Citation Benchmark

    python benchmark.py run      # Claude + ChatGPT (~2 min with --workers 8)
    python benchmark.py corpus   # auto-confirm citation existence vs the corpus
    python benchmark.py habeas   # Habeas Q&A + remaining support judgments
    python benchmark.py score    # compare all three tools

Quick test with 10 questions:
    python benchmark.py run --limit 10 --n-runs 1 --workers 8
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv(Path(__file__).resolve().parent / ".env", override=False)
except ImportError:
    pass

from harness.prompts import render_user_prompt
from harness.questions import load_questions
from harness.reporter import write_metrics, write_summary
from harness.runner import RunRecord, _safe, _utc_now_iso, run_benchmark, run_one
from harness.scorer import compute_metrics, export_blind_grading, load_blind_grades, load_run_records
from harness.verifier import ManualCSVBackend, Verifier, extract_occurrences


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = REPO_ROOT / "results" / "runs"
DEFAULT_QUESTIONS = REPO_ROOT / "data" / "questions.yaml"
DEFAULT_ADAPTERS = [
    "anthropic:claude-opus-4-7",
    "openai:gpt-5",
]


# --------------------------------------------------------------------------- #
# Utilities                                                                    #
# --------------------------------------------------------------------------- #


def latest_run_dir() -> Optional[Path]:
    if not DEFAULT_RESULTS_DIR.exists():
        return None
    candidates = [d for d in DEFAULT_RESULTS_DIR.iterdir()
                  if d.is_dir() and (d / "manifest.json").exists()]
    return max(candidates, key=lambda d: d.stat().st_mtime) if candidates else None


def resolve_run_dir(arg: Optional[str] = None) -> Path:
    if arg:
        p = Path(arg)
        if not p.is_absolute():
            p = REPO_ROOT / arg
        if not (p / "manifest.json").exists():
            raise SystemExit(f"not a run directory: {p}")
        return p
    d = latest_run_dir()
    if d is None:
        raise SystemExit("no runs found — run `python benchmark.py run` first.")
    return d


def _build_adapter(spec: str):
    if ":" not in spec:
        raise SystemExit(f"adapter spec must be tool:model, got {spec!r}")
    tool, model = spec.split(":", 1)
    if tool == "anthropic":
        from harness.adapters.anthropic_adapter import AnthropicAdapter
        return AnthropicAdapter(model)
    if tool == "openai":
        from harness.adapters.openai_adapter import OpenAIAdapter
        return OpenAIAdapter(model)
    raise SystemExit(f"unknown tool {tool!r} — supported: anthropic, openai")


def _pct(v) -> str:
    return "  n/a " if v is None else f"{v * 100:5.1f}%"


def _wilson_ci(p: float, n: int, z: float = 1.96):
    """Wilson score 95% confidence interval for a proportion."""
    if n == 0 or p is None:
        return None, None
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


def _table(rows: List[List[str]], headers: List[str]) -> str:
    all_rows = [headers] + rows
    widths = [max(len(str(r[i])) for r in all_rows) for i in range(len(headers))]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    sep = "  ".join("-" * w for w in widths)
    lines = [fmt.format(*headers), sep]
    lines += [fmt.format(*r) for r in rows]
    return "\n".join(lines)


def _read_response(sentinel: str) -> str:
    """Read stdin lines until sentinel. Returns stripped text."""
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == sentinel:
            break
        lines.append(line)
    return "\n".join(lines).strip()


# --------------------------------------------------------------------------- #
# run                                                                          #
# --------------------------------------------------------------------------- #


def cmd_run(args):
    questions = load_questions(args.questions)
    if args.limit:
        questions = questions[:args.limit]

    adapters = [_build_adapter(s) for s in (args.adapter or DEFAULT_ADAPTERS)]

    print(f"Running {len(questions)} questions × {args.n_runs} run(s) × {len(adapters)} tool(s)...")
    run_dir = run_benchmark(
        adapters, questions,
        n_runs=args.n_runs,
        results_dir=DEFAULT_RESULTS_DIR,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        workers=args.workers,
    )

    ok, err = Counter(), Counter()
    for r in load_run_records(run_dir):
        key = f"{r['tool']}:{r['model_returned'] or r['model_requested']}"
        (err if r.get("error") else ok)[key] += 1

    print(f"\nDone — {run_dir.name}")
    for key in sorted(set(ok) | set(err)):
        flag = "  ← ALL FAILED" if ok[key] == 0 else ""
        print(f"  {key:45s}  ok={ok[key]}  errors={err[key]}{flag}")
    print("\nNext:  python benchmark.py habeas")


# --------------------------------------------------------------------------- #
# habeas                                                                       #
# --------------------------------------------------------------------------- #


def cmd_habeas(args):
    from harness.habeas_verifier import (
        SENTINEL, build_qa_bulk_prompt, parse_qa_bulk_response,
        load_pending, build_verify_prompt, parse_verify_response, write_verdicts,
        auto_verify_via_claude,
    )
    import anthropic

    run_dir = resolve_run_dir(args.run_dir)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    questions = load_questions(args.questions)
    qids_in_run = {q["id"] for q in manifest.get("questions", [])}
    questions = [q for q in questions if q.id in qids_in_run]

    tool, model = "habeas", args.model
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    B = args.batch_size
    SEP = "=" * 60

    # ── Step 1: Q&A ─────────────────────────────────────────────────────────
    tasks = []
    for q in questions:
        fpath = raw_dir / f"{_safe(tool)}__{_safe(model)}__{_safe(q.id)}__r0.json"
        if fpath.exists():
            r = json.loads(fpath.read_text(encoding="utf-8"))
            if r.get("response_text") and not r.get("error"):
                continue
        tasks.append((q, 0, fpath))

    if tasks:
        client = anthropic.Anthropic()
        total = len(tasks)
        n_batches = (total + B - 1) // B
        done = 0

        print(f"\nSTEP 1 — Q&A  ({total} questions, {n_batches} batch(es))")
        print(f"Paste each batch into Habeas, paste the response back, type {SENTINEL!r}.\n")

        for bn in range(n_batches):
            batch = tasks[bn * B : (bn + 1) * B]
            prompt = build_qa_bulk_prompt(batch)

            print(f"\n{SEP}\nBatch {bn+1}/{n_batches}\n{SEP}\n")
            print(prompt)
            print(f"\n{SEP}\nPaste Habeas response, then type  {SENTINEL}:\n")

            pasted = _read_response(SENTINEL)
            if not pasted:
                print("  Skipped — re-run `habeas` to fill this batch later.")
                continue

            print("  Parsing...", end=" ", flush=True)
            answers = parse_qa_bulk_response(client, prompt, pasted, batch)

            for q, _, fpath in batch:
                text = answers.get(q.id, "").strip()
                if not text:
                    print(f"\n  {q.id}: not extracted — re-run `habeas` to retry.")
                    continue
                rec = RunRecord(
                    run_id=manifest["run_id"], question_id=q.id,
                    tool=tool, model_requested=model, model_returned=model,
                    run_index=0, prompt_version=manifest["prompt_version"],
                    system_prompt=manifest["system_prompt"],
                    user_prompt=render_user_prompt(q.question),
                    response_text=text, timestamp_utc=_utc_now_iso(), latency_ms=0,
                )
                with fpath.open("w", encoding="utf-8") as f:
                    json.dump(asdict(rec), f, indent=2, ensure_ascii=False)
                done += 1
            print(f"{done}/{total} saved.")

            # Update manifest after each batch so progress survives restarts.
            al = manifest.setdefault("adapters", [])
            if not any(a.get("tool") == tool and a.get("model_requested") == model for a in al):
                al.append({"tool": tool, "model_requested": model, "source": "manual"})
            manifest["finished_utc"] = _utc_now_iso()
            manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

        print(f"\nQ&A done: {done}/{total} answers recorded.")
    else:
        print("\nSTEP 1 — Q&A  (all answers already recorded)")

    # ── Step 2: Citation verification ───────────────────────────────────────
    print(f"\nSTEP 2 — Citation verification")

    csv_path = run_dir / "verification.csv"
    if not csv_path.exists():
        print("Generating verification.csv...")
        ManualCSVBackend(csv_path).export_checklist(extract_occurrences(run_dir), questions=questions)

    pending = load_pending(csv_path)
    if not pending:
        print("  All citations already verified.")
    else:
        client = anthropic.Anthropic()
        for row in pending:
            row["_cit_id"] = f"cit-{row['row_id']}"

        # Citations only Habeas produced → verify via Claude (avoids self-marking)
        habeas_only = [r for r in pending
                       if set(r.get("tools", "").split(",")) == {"habeas"}]
        to_habeas = [r for r in pending if r not in habeas_only]

        if habeas_only:
            print(f"  Auto-verifying {len(habeas_only)} Habeas-only citation(s) via Claude "
                  f"(independent oracle)...", end=" ", flush=True)
            verdicts_raw = auto_verify_via_claude(client, habeas_only)
            verdicts = {v["id"]: v for v in verdicts_raw if v.get("id")}
            n = write_verdicts(csv_path, verdicts)
            print(f"{n} written.")
            # Reload pending after auto-verification
            pending = load_pending(csv_path)
            for row in pending:
                row["_cit_id"] = f"cit-{row['row_id']}"
            to_habeas = pending

        batches = [to_habeas[i : i + B] for i in range(0, len(to_habeas), B)]
        updated = 0

        if not batches:
            print("  All remaining citations verified.")
        else:
            print(f"  {len(to_habeas)} citation(s) to verify via Habeas, {len(batches)} batch(es).")
            print(f"  Paste each into Habeas, paste back, type {SENTINEL!r}.\n")

        for i, batch in enumerate(batches, 1):
            prompt = build_verify_prompt(batch, i, len(batches))
            ids = [item["_cit_id"] for item in batch]

            print(f"\n{SEP}\nVerification batch {i}/{len(batches)}\n{SEP}\n")
            print(prompt)
            print(f"\n{SEP}\nPaste Habeas response, then type  {SENTINEL}:\n")

            pasted = _read_response(SENTINEL)
            if not pasted:
                print(f"  Skipped batch {i}.")
                continue

            print("  Parsing...", end=" ", flush=True)
            results = parse_verify_response(client, prompt, pasted, ids)
            verdicts = {r["id"]: r for r in results if r.get("id")}
            n = write_verdicts(csv_path, verdicts)
            updated += n
            resolved = sum(1 for r in results if r.get("status") not in ("needs_human", ""))
            print(f"{resolved}/{len(batch)} resolved, {n} rows written.")

        remaining = len(load_pending(csv_path))
        print(f"\nVerification done: {updated} rows updated, {remaining} still pending.")

    print("\nAll done.  python benchmark.py score")


# --------------------------------------------------------------------------- #
# score                                                                        #
# --------------------------------------------------------------------------- #


def cmd_score(args):
    run_dir = resolve_run_dir(args.run_dir)
    questions = load_questions(args.questions)
    records = load_run_records(run_dir)
    occurrences = extract_occurrences(run_dir)

    csv_path = run_dir / "verification.csv"
    if not csv_path.exists():
        ManualCSVBackend(csv_path).export_checklist(occurrences, questions=questions)

    verifier = Verifier(ManualCSVBackend(csv_path))
    results = verifier.verify_all(occurrences)
    verifications = {
        (r.verification.question_id, r.verification.citation_normalized): r.verification
        for r in results
    }
    verifier.write_results(results, run_dir / "verifications.detail.csv")

    grades = load_blind_grades(run_dir / "grading.csv") if (run_dir / "grading.csv").exists() else None
    metrics = compute_metrics(occurrences, verifications, questions, records, grades)
    write_metrics(metrics, run_dir)
    write_summary(metrics, run_dir)

    print(f"\n{run_dir.name}\n")
    rows = [[m.tool, m.model, str(m.n_responses), str(m.n_citations_total),
             _pct(m.hallucination_rate), _pct(m.pinpoint_coverage),
             _pct(m.expected_source_recall), str(m.n_needs_human)]
            for m in metrics]
    print(_table(rows, ["Tool", "Model", "Resp", "Cites", "Halluc%", "Pinpt%", "Recall%", "Need-hum"]))

    # Confidence intervals on hallucination rate
    print()
    print("95% confidence intervals on Halluc% (Wilson score):")
    for m in metrics:
        lo, hi = _wilson_ci(m.hallucination_rate or 0.0, m.n_evaluable)
        if lo is None:
            print(f"  {m.tool:10s}  n/a (no verified citations)")
        else:
            print(f"  {m.tool:10s}  {(m.hallucination_rate or 0)*100:.1f}%  "
                  f"(95% CI  {lo*100:.1f}%-{hi*100:.1f}%,  n={m.n_evaluable})")

    # Question set balance
    from collections import Counter
    diff_counts = Counter(q.difficulty for q in questions)
    juris_counts = Counter(q.jurisdiction for q in questions)
    print()
    print(f"Question set: {len(questions)} questions")
    print(f"  Difficulty : {dict(sorted(diff_counts.items()))}")
    print(f"  Jurisdiction: {dict(sorted(juris_counts.items()))}")

    # Recency warning — count questions with primary sources from 2025+
    recent = sum(
        1 for q in questions
        if any("2025" in s.citation or "2026" in s.citation for s in q.primary_sources)
    )
    if recent > len(questions) // 2:
        print(f"  NOTE: {recent}/{len(questions)} questions involve 2025-2026 authorities "
              f"-- results may disadvantage models with earlier training cutoffs.")

    unverified = sum(m.n_needs_human for m in metrics)
    if unverified:
        print(f"\n  {unverified} citations unverified — run `habeas` to fill them in.")
    print()


# --------------------------------------------------------------------------- #
# corpus — automated existence check                                           #
# --------------------------------------------------------------------------- #


DEFAULT_CORPUS_INDEX = REPO_ROOT / "data" / "corpus_index.sqlite"


def cmd_corpus(args):
    """Auto-confirm citation EXISTENCE against the Open Australian Legal Corpus.

    This is the independent-oracle step: instead of a tool (or a human)
    asserting that a citation exists, a frozen public corpus is consulted.
    Found citations are marked `exists` in verification.csv; legislation hits
    are fully closed (`supports=n/a`), while case hits still leave the support
    judgment to a human. Misses are left untouched (`needs_human`) — the corpus
    is partial and frozen, so absence is never treated as a fabrication.
    """
    import csv as _csv
    from harness.verifier import LocalCorpusBackend, VerificationStatus, SupportStatus

    run_dir = resolve_run_dir(args.run_dir)
    questions = load_questions(args.questions)
    occurrences = extract_occurrences(run_dir)

    csv_path = run_dir / "verification.csv"
    if not csv_path.exists():
        print("Generating verification.csv...")
        ManualCSVBackend(csv_path).export_checklist(occurrences, questions=questions)

    backend = LocalCorpusBackend(args.index)
    print(f"\nCorpus index: {backend.meta.get('dataset', '?')}")
    print(f"  built {backend.meta.get('built_at', '?')}, "
          f"{backend.meta.get('source_mode', '?')}")
    print(f"  {backend.meta.get('keys_total', '?')} citation keys; "
          f"doc dates {backend.meta.get('doc_date_min','?')}..{backend.meta.get('doc_date_max','?')}")

    # Build {(question_id, citation_normalized): Verification} from the corpus.
    verdicts = {}
    per_tool_hit = Counter()
    per_tool_miss = Counter()
    for o in occurrences:
        v = backend.verify(o)
        verdicts[(o.question_id, o.citation_normalized)] = v
        if v.status == VerificationStatus.EXISTS:
            per_tool_hit[o.tool] += 1
        else:
            per_tool_miss[o.tool] += 1

    # Patch verification.csv: only ever upgrade existence; never downgrade a
    # human/answer-key verdict, and never assert non-existence.
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = _csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    updated = 0
    for row in rows:
        v = verdicts.get((row["question_id"], row["citation_normalized"]))
        if v is None or v.status != VerificationStatus.EXISTS:
            continue
        changed = False
        if row.get("status") == VerificationStatus.NEEDS_HUMAN.value:
            row["status"] = VerificationStatus.EXISTS.value
            changed = True
        # Close the support question only for legislation (n/a by convention).
        if (v.supports == SupportStatus.NOT_APPLICABLE
                and row.get("supports") == SupportStatus.NEEDS_HUMAN.value):
            row["supports"] = SupportStatus.NOT_APPLICABLE.value
            changed = True
        if changed:
            note = (row.get("notes") or "").strip()
            row["notes"] = (note + f" [{v.notes}]").strip()
            updated += 1

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    total_hit = sum(per_tool_hit.values())
    total_miss = sum(per_tool_miss.values())
    print(f"\nExistence auto-confirmed for {total_hit} citation occurrence(s); "
          f"{total_miss} not in corpus (left for human/Habeas).")
    print(f"  {updated} verification.csv row(s) upgraded.\n")
    print(f"  {'Tool':12s}  {'corpus-confirmed':>16s}  {'needs human':>12s}")
    for tool in sorted(set(per_tool_hit) | set(per_tool_miss)):
        print(f"  {tool:12s}  {per_tool_hit[tool]:>16d}  {per_tool_miss[tool]:>12d}")
    print("\n  Next: python benchmark.py habeas   (resolves remaining support judgments)")


# --------------------------------------------------------------------------- #
# Advanced / recovery                                                          #
# --------------------------------------------------------------------------- #


def cmd_audit(args):
    """Verify primary sources in questions.yaml via Habeas.

    Generates prompts asking Habeas to confirm each primary source exists
    and is still good law. Outputs a report — you then manually update
    good_law_checked in questions.yaml for confirmed sources.
    """
    from harness.habeas_verifier import (
        SENTINEL, build_audit_prompt, parse_audit_response,
    )
    import anthropic

    import yaml as _yaml
    with open(args.questions, encoding="utf-8") as f:
        raw_questions = _yaml.safe_load(f)

    B = args.batch_size
    SEP = "=" * 60

    # Collect all primary sources from questions not yet verified
    sources = []
    for q in raw_questions:
        if q.get("good_law_checked"):
            continue
        for src in q.get("primary_sources", []):
            sources.append({
                "_src_id": f"src-{len(sources)+1}",
                "citation": src.get("citation", ""),
                "question_id": q.get("id", "?"),
                "practice_area": q.get("practice_area", ""),
            })

    if not sources:
        print("All primary sources already marked good_law_checked.")
        return

    client = anthropic.Anthropic()
    batches = [sources[i : i + B] for i in range(0, len(sources), B)]
    confirmed = []
    flagged = []

    print(f"\n{len(sources)} primary sources to audit across {len(batches)} batch(es).")
    print(f"Paste each batch into Habeas, paste back, type {SENTINEL!r}.\n")

    for i, batch in enumerate(batches, 1):
        prompt = build_audit_prompt(batch, i, len(batches))
        ids = [s["_src_id"] for s in batch]

        print(f"\n{SEP}\nAudit batch {i}/{len(batches)}\n{SEP}\n")
        print(prompt)
        print(f"\n{SEP}\nPaste Habeas response, then type  {SENTINEL}:\n")

        pasted = _read_response(SENTINEL)
        if not pasted:
            print(f"  Skipped batch {i}.")
            continue

        print("  Parsing...", end=" ", flush=True)
        results = parse_audit_response(client, prompt, pasted, ids)
        src_by_id = {s["_src_id"]: s for s in batch}

        for r in results:
            src = src_by_id.get(r.get("id", ""))
            if not src:
                continue
            if r.get("exists") and r.get("good_law"):
                confirmed.append(src)
            else:
                flagged.append({**src, "notes": r.get("notes", "")})

        print(f"{len([r for r in results if r.get('exists')])}/{len(batch)} confirmed.")

    print(f"\nAudit complete.")
    print(f"  Confirmed good law : {len(confirmed)}")
    print(f"  Needs attention    : {len(flagged)}")
    if flagged:
        print("\nSources that need review:")
        for s in flagged:
            print(f"  {s['question_id']}  {s['citation']}")
            if s.get("notes"):
                print(f"    → {s['notes']}")
    print(
        "\nFor confirmed sources, set `good_law_checked: true` in questions.yaml. "
        "Run `python benchmark.py audit` again to check remaining sources."
    )


def cmd_rerun(args):
    run_dir = resolve_run_dir(args.run_dir)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    questions = load_questions(args.questions)
    qids = {q["id"] for q in manifest.get("questions", [])}
    questions = [q for q in questions if q.id in qids]
    adapter = _build_adapter(args.adapter)
    n_runs = manifest.get("n_runs_per_question_per_tool", 1)
    print(f"Re-running {adapter.name}:{adapter.model} — {len(questions)} questions × {n_runs} run(s)...")
    done = err = 0
    for q in questions:
        for ri in range(n_runs):
            rec = run_one(adapter, q, run_index=ri, run_id=manifest["run_id"],
                          out_dir=run_dir / "raw",
                          max_tokens=manifest.get("max_tokens", 1500),
                          temperature=manifest.get("temperature", 0.0))
            done += 1
            if rec.error:
                err += 1
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Done: {done} records ({err} errors)")


def cmd_status(args):
    run_dir = resolve_run_dir(args.run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    ok, err = Counter(), Counter()
    for f in (run_dir / "raw").glob("*.json"):
        r = json.loads(f.read_text(encoding="utf-8"))
        key = f"{r['tool']}:{r['model_returned'] or r['model_requested']}"
        (err if r.get("error") else ok)[key] += 1
    print(f"\n{run_dir.name}  (started {manifest.get('started_utc', '?')})")
    for key in sorted(set(ok) | set(err)):
        print(f"  {key:45s}  ok={ok[key]}  err={err[key]}")
    print()


def cmd_grade(args):
    run_dir = resolve_run_dir(args.run_dir)
    records = load_run_records(run_dir)
    csv_path, mapping = export_blind_grading(records, run_dir / "grading.csv", run_dir / "grading.mapping.json")
    n = sum(1 for r in records if not r.get("error") and r.get("response_text"))
    print(f"Grading sheet ({n} answers): {csv_path}")
    print(f"Mapping (keep private):      {mapping}")
    print("Fill `correctness` column, then: python benchmark.py score")


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #


def main(argv=None):
    p = argparse.ArgumentParser(prog="benchmark.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    # run
    r = sub.add_parser("run", help="run Claude + ChatGPT")
    r.add_argument("--limit", type=int, default=None, metavar="N",
                   help="use only the first N questions (e.g. --limit 10 for a quick test)")
    r.add_argument("--n-runs", type=int, default=3)
    r.add_argument("--workers", type=int, default=1, help="parallel API workers (try 8)")
    r.add_argument("--adapter", action="append", default=None, metavar="tool:model")
    r.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    r.add_argument("--max-tokens", type=int, default=1500)
    r.add_argument("--temperature", type=float, default=0.0)
    r.set_defaults(func=cmd_run)

    # habeas
    h = sub.add_parser("habeas", help="Habeas Q&A + citation verification")
    h.add_argument("--run-dir", default=None)
    h.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    h.add_argument("--model", default="habeas")
    h.add_argument("--batch-size", type=int, default=20)
    h.set_defaults(func=cmd_habeas)

    # corpus
    c = sub.add_parser("corpus", help="auto-confirm citation existence via the Open Australian Legal Corpus")
    c.add_argument("--run-dir", default=None)
    c.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    c.add_argument("--index", default=str(DEFAULT_CORPUS_INDEX),
                   help="path to corpus_index.sqlite (build with scripts/build_corpus_index.py)")
    c.set_defaults(func=cmd_corpus)

    # score
    s = sub.add_parser("score", help="print results table")
    s.add_argument("--run-dir", default=None)
    s.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    s.set_defaults(func=cmd_score)

    # recovery / advanced
    rr = sub.add_parser("rerun", help="re-run one adapter after a failure")
    rr.add_argument("--adapter", required=True)
    rr.add_argument("--run-dir", default=None)
    rr.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    rr.set_defaults(func=cmd_rerun)

    st = sub.add_parser("status", help="show run state")
    st.add_argument("--run-dir", default=None)
    st.set_defaults(func=cmd_status)

    g = sub.add_parser("grade", help="blind answer-grading sheet")
    g.add_argument("--run-dir", default=None)
    g.set_defaults(func=cmd_grade)

    au = sub.add_parser("audit", help="verify primary sources in questions.yaml via Habeas")
    au.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    au.add_argument("--batch-size", type=int, default=20)
    au.set_defaults(func=cmd_audit)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
