"""Australian Legal Citation Benchmark

    python benchmark.py run      # Claude + ChatGPT (~2 min with --workers 8)
    python benchmark.py habeas   # Habeas Q&A + citation verification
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
    "openai:gpt-4o-2024-08-06",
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
        batches = [pending[i : i + B] for i in range(0, len(pending), B)]
        updated = 0

        print(f"  {len(pending)} citations, {len(batches)} batch(es).")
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
    unverified = sum(m.n_needs_human for m in metrics)
    if unverified:
        print(f"\n  {unverified} citations unverified — run `habeas` to fill them in.")
    print()


# --------------------------------------------------------------------------- #
# Advanced / recovery                                                          #
# --------------------------------------------------------------------------- #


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

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
