"""Build a local citation-existence index from the Open Australian Legal Corpus.

The Open Australian Legal Corpus (Umar Butler / Isaacus, CC-BY-4.0, ~232k
documents) is the source of truth for the *existence* half of the
hallucination metric. This script pulls only the lightweight metadata
columns from the corpus's Hugging Face parquet files (never the 9 GB `text`
column), parses every document's citation with the same `auscite` parser the
benchmark uses, and writes a compact SQLite index of normalised citation keys.

`harness.verifier.LocalCorpusBackend` reads that index to decide EXISTS vs
NEEDS_HUMAN for each citation a model produced.

Usage:
    pip install duckdb
    python scripts/build_corpus_index.py
    # writes data/corpus_index.sqlite

Coverage you are buying (and its limits) is recorded in the `meta` table and
printed at the end. In short: case law is limited to the High Court, Federal
Court and NSW Caselaw; legislation covers the Commonwealth and NSW/Qld/WA/SA/
Tas registers; and the snapshot is frozen at the corpus's scrape date, so any
authority newer than that (e.g. 2025-26 matters) will NOT be present. A miss
is therefore treated as "needs human", never as "does not exist".
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from pathlib import Path

# Make `import auscite` work when run as `python scripts/build_corpus_index.py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auscite import parse as parse_citations  # noqa: E402

DATASET = "isaacus/open-australian-legal-corpus"
PARQUET_LISTING = (
    f"https://huggingface.co/api/datasets/{DATASET}/parquet/corpus/corpus"
)
JSONL_URL = (
    f"https://huggingface.co/datasets/{DATASET}/resolve/main/corpus.jsonl"
)
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "corpus_index.sqlite"

# Metadata columns we pull. `text` is deliberately excluded — it is ~95% of the
# corpus by size and we never need it for an existence check.
COLUMNS = "citation, type, source, jurisdiction, date"


def _list_parquet_shards(con) -> list[str]:
    rows = con.execute(
        f"SELECT * FROM read_json_auto('{PARQUET_LISTING}')"
    ).fetchall()
    # read_json_auto returns one row per URL string in the JSON array.
    shards = [r[0] for r in rows]
    if not shards:
        raise SystemExit("could not list parquet shards from Hugging Face")
    return shards


def _create_schema(db: sqlite3.Connection) -> None:
    db.executescript(
        """
        DROP TABLE IF EXISTS citations;
        DROP TABLE IF EXISTS meta;
        CREATE TABLE citations (
            cite_key     TEXT PRIMARY KEY,  -- auscite normalized() form
            kind         TEXT NOT NULL,     -- 'case' | 'legislation'
            title        TEXT,              -- original corpus citation title
            source       TEXT,
            jurisdiction TEXT,
            doc_date     TEXT
        );
        CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT);
        """
    )


def build(out_path: Path, limit_shards: int | None = None) -> None:
    import duckdb

    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")

    shards = _list_parquet_shards(con)
    if limit_shards:
        shards = shards[:limit_shards]
    print(f"corpus: {DATASET}")
    print(f"parquet shards: {len(shards)}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(out_path)
    _create_schema(db)

    n_docs = 0
    n_unparsed = 0
    inserted = 0
    src_counts: dict[str, int] = {}
    min_date = "9999"
    max_date = "0000"
    t0 = time.time()

    for i, shard in enumerate(shards, 1):
        rows = con.execute(
            f"SELECT {COLUMNS} FROM read_parquet('{shard}')"
        ).fetchall()
        batch: list[tuple] = []
        for citation, doc_type, source, jurisdiction, date in rows:
            n_docs += 1
            src_counts[source] = src_counts.get(source, 0) + 1
            doc_date = str(date)[:10] if date else ""
            if doc_date and doc_date[:4].isdigit():
                min_date = min(min_date, doc_date)
                max_date = max(max_date, doc_date)
            cites = parse_citations(citation or "")
            if not cites:
                n_unparsed += 1
                continue
            for c in cites:
                batch.append(
                    (c.normalized(), c.kind, citation, source, jurisdiction, doc_date)
                )
        db.executemany(
            "INSERT OR IGNORE INTO citations "
            "(cite_key, kind, title, source, jurisdiction, doc_date) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            batch,
        )
        db.commit()
        inserted += len(batch)
        print(
            f"  shard {i}/{len(shards)}: {n_docs:,} docs, "
            f"{inserted:,} keys, {time.time() - t0:.0f}s",
            flush=True,
        )

    _finalize(db, out_path, source_mode=f"parquet:{len(shards)} shards (partial)",
              n_docs=n_docs, n_unparsed=n_unparsed,
              src_counts=src_counts, min_date=min_date, max_date=max_date)


def _parse_into_batch(citation, source, jurisdiction, date, counters) -> list[tuple]:
    """Parse one document's citation and return rows to insert, updating counters."""
    counters["n_docs"] += 1
    counters["src_counts"][source] = counters["src_counts"].get(source, 0) + 1
    doc_date = str(date)[:10] if date else ""
    if doc_date and doc_date[:4].isdigit():
        counters["min_date"] = min(counters["min_date"], doc_date)
        counters["max_date"] = max(counters["max_date"], doc_date)
    cites = parse_citations(citation or "")
    if not cites:
        counters["n_unparsed"] += 1
        return []
    return [
        (c.normalized(), c.kind, citation, source, jurisdiction, doc_date)
        for c in cites
    ]


def build_from_jsonl(out_path: Path, url: str = JSONL_URL) -> None:
    """Stream the full corpus.jsonl (~9.4 GB) and index every citation.

    The file is streamed line by line and never saved to disk in full; only
    the lightweight metadata fields of each record are kept. This is the
    complete index (the auto-converted parquet on Hugging Face is only a
    partial conversion and omits some sources, e.g. Commonwealth legislation).
    """
    import json
    import urllib.request

    out_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(out_path)
    _create_schema(db)

    counters = {
        "n_docs": 0,
        "n_unparsed": 0,
        "src_counts": {},
        "min_date": "9999",
        "max_date": "0000",
    }
    inserted = 0
    bytes_read = 0
    batch: list[tuple] = []
    t0 = time.time()

    print(f"streaming {url}")
    print("(~9.4 GB; this is a one-time download)")
    req = urllib.request.Request(url, headers={"User-Agent": "auscite-benchmark/1.0"})
    with urllib.request.urlopen(req) as resp:
        for raw in resp:
            bytes_read += len(raw)
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            batch += _parse_into_batch(
                rec.get("citation"), rec.get("source"),
                rec.get("jurisdiction"), rec.get("date"), counters,
            )
            if len(batch) >= 20000:
                db.executemany(
                    "INSERT OR IGNORE INTO citations "
                    "(cite_key, kind, title, source, jurisdiction, doc_date) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    batch,
                )
                db.commit()
                inserted += len(batch)
                batch.clear()
            if counters["n_docs"] % 20000 == 0:
                print(
                    f"  {counters['n_docs']:,} docs, {inserted:,} keys, "
                    f"{bytes_read / 1e9:.2f} GB, {time.time() - t0:.0f}s",
                    flush=True,
                )

    if batch:
        db.executemany(
            "INSERT OR IGNORE INTO citations "
            "(cite_key, kind, title, source, jurisdiction, doc_date) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            batch,
        )
        db.commit()
        inserted += len(batch)

    _finalize(db, out_path, source_mode="jsonl (full)",
              n_docs=counters["n_docs"], n_unparsed=counters["n_unparsed"],
              src_counts=counters["src_counts"],
              min_date=counters["min_date"], max_date=counters["max_date"])


def _finalize(db, out_path, source_mode, n_docs, n_unparsed,
              src_counts, min_date, max_date) -> None:
    n_keys = db.execute("SELECT COUNT(*) FROM citations").fetchone()[0]
    n_case = db.execute("SELECT COUNT(*) FROM citations WHERE kind='case'").fetchone()[0]
    n_leg = db.execute(
        "SELECT COUNT(*) FROM citations WHERE kind='legislation'"
    ).fetchone()[0]

    meta = {
        "dataset": DATASET,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source_mode": source_mode,
        "documents_seen": str(n_docs),
        "documents_unparsed": str(n_unparsed),
        "keys_total": str(n_keys),
        "keys_case": str(n_case),
        "keys_legislation": str(n_leg),
        "doc_date_min": min_date,
        "doc_date_max": max_date,
        "sources": ",".join(f"{k}:{v}" for k, v in sorted(src_counts.items())),
        "policy": "hit=>exists; miss=>needs_human (never does_not_exist)",
    }
    db.executemany(
        "INSERT OR REPLACE INTO meta (k, v) VALUES (?, ?)", list(meta.items())
    )
    db.commit()
    db.close()

    print("\nDone.")
    print(f"  wrote {out_path}")
    print(f"  source         : {source_mode}")
    print(f"  documents seen : {n_docs:,}")
    print(f"  unparsed cites : {n_unparsed:,}")
    print(f"  index keys     : {n_keys:,}  (case={n_case:,}, legislation={n_leg:,})")
    print(f"  doc date range : {min_date} .. {max_date}")
    print(f"  sources        :")
    for k, v in sorted(src_counts.items()):
        print(f"      {k:32s} {v:,}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out", type=Path, default=DEFAULT_OUT, help="output sqlite path"
    )
    ap.add_argument(
        "--mode",
        choices=("jsonl", "parquet"),
        default="jsonl",
        help="jsonl = full corpus (~9.4 GB stream, complete); "
             "parquet = Hugging Face auto-parquet (fast but PARTIAL, omits "
             "some sources incl. Commonwealth legislation). Default: jsonl.",
    )
    ap.add_argument(
        "--limit-shards",
        type=int,
        default=None,
        help="parquet mode only: index just the first N shards (smoke test)",
    )
    args = ap.parse_args()
    if args.mode == "jsonl":
        build_from_jsonl(args.out)
    else:
        build(args.out, args.limit_shards)


if __name__ == "__main__":
    main()
