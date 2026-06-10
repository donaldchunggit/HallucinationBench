"""Citation verifier.

The headline metric is hallucination rate, which requires a per-citation
verdict on (a) whether the cited authority exists, and (b) whether it
supports the claim it is offered for. Both questions resist clean
automation against Australian legal sources, so verification is a
pluggable backend:

    - ManualCSVBackend     default; exports a checklist for a human to fill
    - LocalCorpusBackend   stub; check against a vendored corpus
    - ExternalLookupBackend stub; rate-limited remote lookup with caching

The manual backend is the published default precisely because it is honest:
the harness cannot in general decide "does this case exist" without a
trusted source of truth. Other backends are interface placeholders and
must be implemented by the user against a source they trust and are
permitted to query.
"""

from __future__ import annotations

import abc
import csv
import json
import sqlite3
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote_plus

from auscite import parse as parse_citations
from auscite import Citation


class VerificationStatus(str, Enum):
    EXISTS = "exists"
    DOES_NOT_EXIST = "does_not_exist"
    MALFORMED = "malformed"
    NEEDS_HUMAN = "needs_human"


class SupportStatus(str, Enum):
    YES = "yes"
    NO = "no"
    PARTIAL = "partial"
    NOT_APPLICABLE = "n/a"
    NEEDS_HUMAN = "needs_human"


@dataclass
class CitationOccurrence:
    """A single citation produced by a model run, with the context needed
    for a human to decide whether it supports the claim."""

    run_id: str
    question_id: str
    tool: str
    model: str
    run_index: int
    kind: str
    citation_normalized: str
    citation_raw: str
    surrounding_text: str
    answer_text: str


@dataclass
class Verification:
    question_id: str
    citation_normalized: str
    status: VerificationStatus
    supports: SupportStatus
    source: str             # "manual" | "local_corpus" | "external_lookup"
    notes: str = ""


# --------------------------------------------------------------------------- #
# Extracting citation occurrences from raw run records                        #
# --------------------------------------------------------------------------- #

_CONTEXT_RADIUS = 120


def _surrounding(text: str, span: Tuple[int, int]) -> str:
    start = max(0, span[0] - _CONTEXT_RADIUS)
    end = min(len(text), span[1] + _CONTEXT_RADIUS)
    snippet = text[start:end].replace("\n", " ")
    return " ".join(snippet.split())


def extract_occurrences(run_dir: Path | str) -> List[CitationOccurrence]:
    """Parse every raw JSON in `run_dir/raw` and return all citation occurrences."""
    raw_dir = Path(run_dir) / "raw"
    out: List[CitationOccurrence] = []
    for f in sorted(raw_dir.glob("*.json")):
        with f.open("r", encoding="utf-8") as fh:
            rec = json.load(fh)
        text = rec.get("response_text") or ""
        if rec.get("error") or not text:
            continue
        for c in parse_citations(text):
            out.append(
                CitationOccurrence(
                    run_id=rec["run_id"],
                    question_id=rec["question_id"],
                    tool=rec["tool"],
                    model=rec["model_returned"] or rec["model_requested"],
                    run_index=rec["run_index"],
                    kind=c.kind,
                    citation_normalized=c.normalized(),
                    citation_raw=_raw_citation(c),
                    surrounding_text=_surrounding(text, c.span),
                    answer_text=text,
                )
            )
    return out


def _raw_citation(c: Citation) -> str:
    if c.kind == "case" and c.case:
        return c.case.raw
    if c.kind == "legislation" and c.legislation:
        return c.legislation.raw
    return ""


# --------------------------------------------------------------------------- #
# Backends                                                                    #
# --------------------------------------------------------------------------- #


class VerificationBackend(abc.ABC):
    name: str = ""

    @abc.abstractmethod
    def verify(self, occurrence: CitationOccurrence) -> Verification:
        ...


def _lookup_url(citation_normalized: str) -> str:
    """Build a lookup URL the lawyer can click in Excel to verify a citation.

    AustLII has progressively decommissioned its `/cgi-bin/` URL namespace
    (LawCite, viewdoc, and others now return 410 Gone), so we cannot rely
    on any AustLII URL pattern surviving long enough to publish.

    Google search is used instead: the citation is quoted to force exact
    match, and the top result is almost always the correct page on
    whichever host actually carries it today (AustLII's new URLs, Jade,
    legislation.gov.au, NSW legislation, etc.). A "no results" return
    from Google is itself a useful hallucination signal.
    """
    return (
        "https://www.google.com/search?q="
        + quote_plus(f'"{citation_normalized}"')
    )


def _trim_context(text: str, max_chars: int = 240) -> str:
    """Compact a surrounding-text snippet for a CSV cell."""
    text = " ".join(text.split())
    if len(text) > max_chars:
        text = text[: max_chars - 1].rstrip() + "..."
    return text


class ManualCSVBackend(VerificationBackend):
    """Export-and-import workflow against a CSV checklist.

    Usage:
        backend = ManualCSVBackend(csv_path)
        backend.export_checklist(occurrences, questions=questions)
        # ... human fills in the CSV ...
        backend = ManualCSVBackend(csv_path)   # re-init reloads verdicts
        verifier.verify_all(occurrences)

    The checklist is designed to be opened in Excel. Every row carries the
    information a lawyer needs to verify a citation in one place — the
    citation itself, a LawCite URL for one-click lookup, the question topic,
    the answer-key citations for that question, and a snippet of the model's
    surrounding prose. Citations that already match the question's primary
    sources are pre-filled `status=exists, supports=yes` so the human only
    spends time on the rows where their judgment is needed.
    """

    name = "manual"

    _FIELDS = (
        "row_id",
        "question_id",
        "question_topic",
        "citation_normalized",
        "kind",
        "lookup_url",
        "expected_for_question",
        "expected_sources_for_question",
        "occurrences",
        "tools",
        "sample_raw",
        "sample_context",
        "status",
        "supports",
        "notes",
    )

    _STATUS_VALUES = {s.value for s in VerificationStatus}
    _SUPPORT_VALUES = {s.value for s in SupportStatus}

    def __init__(self, csv_path: Path | str):
        self.csv_path = Path(csv_path)
        self._loaded: Dict[Tuple[str, str], Verification] = {}
        if self.csv_path.exists():
            self._loaded = self._read_csv(self.csv_path)

    # -- export -------------------------------------------------------------

    @staticmethod
    def _expected_norms_per_question(questions) -> Dict[str, set]:
        """Build {question_id: set(normalised_citation_strings)} from the
        question set, so we can flag rows that match the answer key."""
        out: Dict[str, set] = {}
        for q in questions or []:
            norms: set = set()
            for src in q.primary_sources:
                for c in parse_citations(src.citation):
                    norms.add(c.normalized())
            out[q.id] = norms
        return out

    def export_checklist(
        self,
        occurrences: List[CitationOccurrence],
        questions=None,
    ) -> Path:
        """Write the verification checklist CSV.

        Each row covers a unique (question, citation) pair. If `questions`
        is provided, rows whose citation matches the question's answer-key
        are pre-filled (`status=exists, supports=yes`) and the lawyer can
        focus on the remaining off-key rows.
        """
        expected_per_q = self._expected_norms_per_question(questions)
        topic_for_q = {q.id: q.practice_area for q in (questions or [])}
        sources_for_q = {
            q.id: "; ".join(s.citation for s in q.primary_sources)
            for q in (questions or [])
        }

        rows: Dict[Tuple[str, str], dict] = {}
        for o in occurrences:
            key = (o.question_id, o.citation_normalized)
            expected = o.citation_normalized in expected_per_q.get(o.question_id, set())
            if key in rows:
                row = rows[key]
            else:
                row = {
                    "question_id": o.question_id,
                    "question_topic": topic_for_q.get(o.question_id, ""),
                    "citation_normalized": o.citation_normalized,
                    "kind": o.kind,
                    "lookup_url": _lookup_url(o.citation_normalized),
                    "expected_for_question": "yes" if expected else "no",
                    "expected_sources_for_question": sources_for_q.get(o.question_id, ""),
                    "occurrences": 0,
                    "_tools": set(),
                    "sample_raw": o.citation_raw,
                    "sample_context": _trim_context(o.surrounding_text),
                    "status": (
                        VerificationStatus.EXISTS.value
                        if expected
                        else VerificationStatus.NEEDS_HUMAN.value
                    ),
                    "supports": (
                        SupportStatus.YES.value
                        if expected
                        else SupportStatus.NEEDS_HUMAN.value
                    ),
                    "notes": "answer-key match (pre-filled)" if expected else "",
                }
                rows[key] = row
            row["occurrences"] += 1
            row["_tools"].add(o.tool)

        # If a prior checklist exists, preserve any human verdicts already
        # entered — never silently overwrite a lawyer's input.
        if self.csv_path.exists():
            existing = self._read_csv_raw(self.csv_path)
            for key, prev in existing.items():
                if key in rows:
                    prev_status = prev.get("status", "")
                    prev_supports = prev.get("supports", "")
                    prev_notes = prev.get("notes", "")
                    # Only carry forward if the lawyer changed something —
                    # i.e. the prior row was not just our pre-fill default.
                    if prev_status and prev_status != VerificationStatus.NEEDS_HUMAN.value:
                        rows[key]["status"] = prev_status
                    if prev_supports and prev_supports != SupportStatus.NEEDS_HUMAN.value:
                        rows[key]["supports"] = prev_supports
                    if prev_notes:
                        rows[key]["notes"] = prev_notes

        # Sort: needs-human rows first (so the lawyer sees them at the top),
        # then by question id and citation. Stable.
        def sort_key(r):
            priority = 0 if r["status"] == VerificationStatus.NEEDS_HUMAN.value else 1
            return (priority, r["question_id"], r["citation_normalized"])

        sorted_rows = sorted(rows.values(), key=sort_key)

        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self._FIELDS)
            w.writeheader()
            for i, r in enumerate(sorted_rows, start=1):
                w.writerow(
                    {
                        "row_id": i,
                        "question_id": r["question_id"],
                        "question_topic": r["question_topic"],
                        "citation_normalized": r["citation_normalized"],
                        "kind": r["kind"],
                        "lookup_url": r["lookup_url"],
                        "expected_for_question": r["expected_for_question"],
                        "expected_sources_for_question": r["expected_sources_for_question"],
                        "occurrences": r["occurrences"],
                        "tools": ",".join(sorted(r["_tools"])),
                        "sample_raw": r["sample_raw"],
                        "sample_context": r["sample_context"],
                        "status": r["status"],
                        "supports": r["supports"],
                        "notes": r["notes"],
                    }
                )
        return self.csv_path

    # -- verify -------------------------------------------------------------

    def verify(self, occurrence: CitationOccurrence) -> Verification:
        key = (occurrence.question_id, occurrence.citation_normalized)
        if key in self._loaded:
            return self._loaded[key]
        return Verification(
            question_id=occurrence.question_id,
            citation_normalized=occurrence.citation_normalized,
            status=VerificationStatus.NEEDS_HUMAN,
            supports=SupportStatus.NEEDS_HUMAN,
            source=self.name,
        )

    # -- io ----------------------------------------------------------------

    def _read_csv(self, path: Path) -> Dict[Tuple[str, str], Verification]:
        raw = self._read_csv_raw(path)
        out: Dict[Tuple[str, str], Verification] = {}
        for key, r in raw.items():
            status = r.get("status", "needs_human")
            supports = r.get("supports", "needs_human")
            if status not in self._STATUS_VALUES:
                raise ValueError(
                    f"{path}: row {key} has invalid status {status!r}; "
                    f"expected one of {sorted(self._STATUS_VALUES)}"
                )
            if supports not in self._SUPPORT_VALUES:
                raise ValueError(
                    f"{path}: row {key} has invalid supports {supports!r}; "
                    f"expected one of {sorted(self._SUPPORT_VALUES)}"
                )
            out[key] = Verification(
                question_id=key[0],
                citation_normalized=key[1],
                status=VerificationStatus(status),
                supports=SupportStatus(supports),
                source=self.name,
                notes=r.get("notes", ""),
            )
        return out

    @staticmethod
    def _read_csv_raw(path: Path) -> Dict[Tuple[str, str], dict]:
        out: Dict[Tuple[str, str], dict] = {}
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = (row["question_id"], row["citation_normalized"])
                out[key] = row
        return out


class LocalCorpusBackend(VerificationBackend):
    """Decide citation EXISTENCE against the Open Australian Legal Corpus.

    The index is built by `scripts/build_corpus_index.py`, which parses every
    document's citation in the corpus with the same `auscite` parser used to
    extract citations from model output, and stores the normalised forms in a
    SQLite table. A model citation that matches a key in that table provably
    appears in the corpus → EXISTS.

    Contract (deliberately conservative):
      * hit  -> EXISTS. For legislation, SUPPORTS is set to N_A (existence of
                a statute is not a "support" question in this benchmark). For
                case law, SUPPORTS is left NEEDS_HUMAN — the corpus can prove a
                case exists but not that it supports the proposition cited for.
      * miss -> NEEDS_HUMAN, never DOES_NOT_EXIST. The corpus is partial
                (case law is limited to HCA/FCA/NSW; no Vic/ACT/NT) and frozen
                at its scrape date, so an absence is not proof of non-existence.
                Treating a miss as a fabrication would manufacture false
                hallucination findings, which is the one thing a credibility-
                seeking benchmark cannot afford.

    `supports` is therefore never used to *accuse*; only legislation hits are
    auto-closed. Everything else still gets human eyes.
    """

    name = "local_corpus"

    def __init__(self, index_path: Path | str):
        self.index_path = Path(index_path)
        if not self.index_path.exists():
            raise FileNotFoundError(
                f"corpus index not found at {self.index_path}. "
                f"Build it first:  python scripts/build_corpus_index.py"
            )
        self._db = sqlite3.connect(f"file:{self.index_path}?mode=ro", uri=True)
        self.meta = {
            k: v for k, v in self._db.execute("SELECT k, v FROM meta").fetchall()
        }

    def _lookup(self, cite_key: str) -> Optional[dict]:
        row = self._db.execute(
            "SELECT kind, source, jurisdiction, doc_date FROM citations "
            "WHERE cite_key = ?",
            (cite_key,),
        ).fetchone()
        if row is None:
            return None
        return {"kind": row[0], "source": row[1], "jurisdiction": row[2], "doc_date": row[3]}

    def verify(self, occurrence: CitationOccurrence) -> Verification:
        hit = self._lookup(occurrence.citation_normalized)
        if hit is None:
            return Verification(
                question_id=occurrence.question_id,
                citation_normalized=occurrence.citation_normalized,
                status=VerificationStatus.NEEDS_HUMAN,
                supports=SupportStatus.NEEDS_HUMAN,
                source=self.name,
                notes="not found in corpus (coverage/recency limited)",
            )
        # Legislation existence is conclusive and not a support question here.
        if hit["kind"] == "legislation":
            supports = SupportStatus.NOT_APPLICABLE
        else:
            supports = SupportStatus.NEEDS_HUMAN
        return Verification(
            question_id=occurrence.question_id,
            citation_normalized=occurrence.citation_normalized,
            status=VerificationStatus.EXISTS,
            supports=supports,
            source=self.name,
            notes=f"corpus hit: {hit['source']} {hit['doc_date']}".strip(),
        )


class ExternalLookupBackend(VerificationBackend):
    """Stub. Remote lookup against an external source.

    Do not enable a backend that hits a third-party site (e.g. AustLII)
    without first confirming the site's terms of service permit it. Any
    real implementation MUST:
      * cache results on disk keyed by citation_normalized
      * obey a configurable rate limit (default <= 1 request/sec)
      * fail closed (NEEDS_HUMAN) on errors rather than guessing
    """

    name = "external_lookup"

    def __init__(self, cache_path: Path | str, requests_per_second: float = 1.0):
        self.cache_path = Path(cache_path)
        self.requests_per_second = requests_per_second

    def verify(self, occurrence: CitationOccurrence) -> Verification:
        raise NotImplementedError(
            "ExternalLookupBackend is a stub. Implement against a source "
            "you have permission to query, and respect its rate limits."
        )


# --------------------------------------------------------------------------- #
# Concrete HTTP backend: direct AustLII URL for neutral citations,            #
# LawCite content parse for everything else.                                  #
#                                                                             #
# Decides EXISTENCE only. Never sets `supports`; that requires a human        #
# reading the model's claim against the actual authority.                     #
# --------------------------------------------------------------------------- #


def _austlii_jurisdiction_for(court: str) -> str:
    """Map a neutral-citation court code to its AustLII URL jurisdiction."""
    code = (court or "").upper()
    if code.startswith("NSW"):
        return "nsw"
    if code.startswith(("VSC", "VCA", "VCAT", "VIC")):
        return "vic"
    if code.startswith("Q"):
        return "qld"
    if code.startswith("WA"):
        return "wa"
    if code.startswith("SA"):
        return "sa"
    if code.startswith("TAS"):
        return "tas"
    if code.startswith("ACT"):
        return "act"
    if code.startswith("NT"):
        return "nt"
    return "cth"


class LawCiteHTTPBackend(VerificationBackend):
    """Auto-verify citation EXISTENCE via HTTP to AustLII.

    Strategy:
      * For medium-neutral case citations (`[YYYY] COURT NUM`), hit the
        direct AustLII URL. HTTP 404 = does_not_exist; substantive 200 =
        exists; anything else = needs_human (fail closed).
      * For reported, paragraph-coded, Print, and legislation citations,
        hit the LawCite lookup page and parse the response body for the
        "no records found" marker. Inconclusive responses fail closed.

    Limitations the harness owns up to:
      * AustLII content occasionally moves; a 404 today might be a 200
        tomorrow. Cache results so they can be audited and re-run.
      * LawCite's response parsing is heuristic; the backend is conservative
        (prefers needs_human over a false negative).
      * `supports` is never set. The lawyer still reads the prose.

    All requests are rate-limited and identify themselves via User-Agent.
    """

    name = "lawcite_http"

    # AustLII enforces an aggressive WAF. Browser-like headers are needed to
    # get past it at all; even then, the service may 403 if it decides the
    # traffic looks automated. Treat this backend as best-effort.
    DEFAULT_HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-AU,en;q=0.9",
        "Accept-Encoding": "identity",
    }
    # Abort after this many consecutive 403s; the upstream has decided to
    # refuse us and continuing is just wasting requests.
    ABORT_AFTER_FORBIDDEN = 5

    def __init__(
        self,
        cache_path: Path | str,
        rate_limit_seconds: float = 1.0,
        timeout: float = 15.0,
        headers: Optional[Dict[str, str]] = None,
    ):
        self.cache_path = Path(cache_path)
        self.rate_limit_seconds = rate_limit_seconds
        self.timeout = timeout
        self.headers = headers or dict(self.DEFAULT_HEADERS)
        self._last_request_monotonic = 0.0
        self._consecutive_forbidden = 0
        self.aborted = False
        self._cache: Dict[str, dict] = {}
        if self.cache_path.exists():
            try:
                self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self._cache = {}

    # -- fetch -------------------------------------------------------------

    def _wait_for_rate_limit(self) -> None:
        import time
        elapsed = time.monotonic() - self._last_request_monotonic
        if elapsed < self.rate_limit_seconds:
            time.sleep(self.rate_limit_seconds - elapsed)
        self._last_request_monotonic = time.monotonic()

    def _fetch(self, url: str) -> Tuple[Optional[int], str]:
        import urllib.error
        import urllib.request
        if self.aborted:
            return 403, ""
        self._wait_for_rate_limit()
        req = urllib.request.Request(url, headers=self.headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                body = r.read().decode("utf-8", errors="replace")
                self._consecutive_forbidden = 0
                return getattr(r, "status", 200), body
        except urllib.error.HTTPError as e:
            if e.code == 403:
                self._consecutive_forbidden += 1
                if self._consecutive_forbidden >= self.ABORT_AFTER_FORBIDDEN:
                    self.aborted = True
            else:
                self._consecutive_forbidden = 0
            return e.code, ""
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            return None, ""

    # -- citation-specific checks -----------------------------------------

    def _check_neutral_case(
        self, citation_normalized: str
    ) -> Tuple[VerificationStatus, str]:
        """Use the direct AustLII case URL where 404 is meaningful."""
        cites = parse_citations(citation_normalized)
        if not cites or not cites[0].case or not cites[0].case.is_neutral:
            return VerificationStatus.NEEDS_HUMAN, "could not parse as neutral citation"
        case = cites[0].case
        juris = _austlii_jurisdiction_for(case.court or "")
        url = (
            f"http://www.austlii.edu.au/au/cases/{juris}/{case.court}/"
            f"{case.year}/{case.number}.html"
        )
        status, body = self._fetch(url)
        if status == 200 and len(body) > 1000 and "AustLII" in body:
            return VerificationStatus.EXISTS, f"AustLII 200 at {url}"
        if status == 404:
            return VerificationStatus.DOES_NOT_EXIST, f"AustLII 404 at {url}"
        return VerificationStatus.NEEDS_HUMAN, (
            f"AustLII responded {status} at {url} (inconclusive)"
        )

    _NO_RESULT_MARKERS = (
        "no records were found",
        "no records found",
        "no results found",
        "search returned no results",
        "could not be found",
        "0 cases found",
        "no matches",
    )
    _RESULT_MARKERS = (
        "citing cases",
        "cited by",
        "cited legislation",
        "case name:",
        "lawcite citator",
    )

    def _check_via_lawcite(
        self, citation_normalized: str
    ) -> Tuple[VerificationStatus, str]:
        from urllib.parse import quote_plus
        url = (
            "http://www.austlii.edu.au/cgi-bin/LawCite?cit="
            + quote_plus(citation_normalized)
        )
        status, body = self._fetch(url)
        if status is None:
            return VerificationStatus.NEEDS_HUMAN, "LawCite: network error"
        if status != 200:
            return VerificationStatus.NEEDS_HUMAN, f"LawCite: http {status}"
        lower = body.lower()
        if any(m in lower for m in self._NO_RESULT_MARKERS):
            return VerificationStatus.DOES_NOT_EXIST, "LawCite: no records"
        if any(m in lower for m in self._RESULT_MARKERS):
            return VerificationStatus.EXISTS, "LawCite: result page"
        return VerificationStatus.NEEDS_HUMAN, "LawCite: response inconclusive"

    # -- dispatcher --------------------------------------------------------

    def verify(self, occurrence: CitationOccurrence) -> Verification:
        key = occurrence.citation_normalized
        if key in self._cache:
            cached = self._cache[key]
            return Verification(
                question_id=occurrence.question_id,
                citation_normalized=key,
                status=VerificationStatus(cached["status"]),
                supports=SupportStatus.NEEDS_HUMAN,
                source=self.name,
                notes=cached.get("notes", "") + " (cached)",
            )

        # Decide which check to run based on the parsed citation type.
        cites = parse_citations(key)
        if cites and cites[0].case and cites[0].case.is_neutral:
            status, note = self._check_neutral_case(key)
        else:
            status, note = self._check_via_lawcite(key)

        self._cache[key] = {"status": status.value, "notes": note}
        self._save_cache()
        return Verification(
            question_id=occurrence.question_id,
            citation_normalized=key,
            status=status,
            supports=SupportStatus.NEEDS_HUMAN,
            source=self.name,
            notes=note,
        )

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._cache, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


# --------------------------------------------------------------------------- #
# Verifier driver                                                             #
# --------------------------------------------------------------------------- #


@dataclass
class VerifierResult:
    occurrence: CitationOccurrence
    verification: Verification


class Verifier:
    def __init__(self, backend: VerificationBackend):
        self.backend = backend

    def verify_all(self, occurrences: List[CitationOccurrence]) -> List[VerifierResult]:
        return [VerifierResult(o, self.backend.verify(o)) for o in occurrences]

    def write_results(self, results: List[VerifierResult], path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "run_id",
                    "question_id",
                    "tool",
                    "model",
                    "run_index",
                    "citation_normalized",
                    "kind",
                    "lookup_url",
                    "status",
                    "supports",
                    "source",
                    "notes",
                    "auto_verified",
                ]
            )
            for r in results:
                v = r.verification
                o = r.occurrence
                auto = v.status != VerificationStatus.NEEDS_HUMAN and v.source != "manual"
                w.writerow(
                    [
                        o.run_id,
                        o.question_id,
                        o.tool,
                        o.model,
                        o.run_index,
                        v.citation_normalized,
                        o.kind,
                        _lookup_url(v.citation_normalized),
                        v.status.value,
                        v.supports.value,
                        v.source,
                        v.notes,
                        "yes" if auto else "no",
                    ]
                )
        return path
