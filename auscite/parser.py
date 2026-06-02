"""Parser for Australian legal citations.

The parser is composed of small, focused functions — one per citation
shape — rather than one large regex. Each shape has its own pattern,
and a top-level `parse()` stitches the results together.

Supported shapes:
  * Neutral case citation:   `[YYYY] COURT NUM`            e.g. `[2019] HCA 11`
  * Reported case citation:  `(YYYY) VOL REPORT PAGE`      e.g. `(1992) 175 CLR 1`
  * Paragraph-coded report:  `(YYYY) REPORT NN-NNN`        e.g. `(2006) FLC 93-286`
  * Print (AIRC) citation:   `Print <id> (DD MMM YYYY)`    e.g. `Print S6238 (22 May 2000)`
  * Pinpoint paragraphs:     `, [42]` / `at [42]` / `[42]-[45]`
  * Pinpoint pages:          `, 15` / `at 15` / `15-17`
  * Legislation (Act/Rules/Regulations) with optional parenthesised
    sub-titles and embedded commas, e.g.
        Crimes Act 1900 (NSW) s 117
        High Court Rules 2004 (Cth) r 4.03.2
        Family Law Regulations 2024 (Cth) reg 10
        Superannuation (Resolution of Complaints) Act 1993 (Cth) s 37
        Combatting Antisemitism, Hate and Extremism (Criminal and
          Migration Laws) Act 2026 (Cth)
  * Constitution (with s):   `Australian Constitution s 51(xxxi)`
  * Multi-section lists:     `ss 8, 11` / `rr 4.03.2, 6.02.5` — each
                             section is emitted as a separate citation.

Case names are recovered by looking backwards from the citation start
for the last `Party v Party` pattern within a small window.
"""

from __future__ import annotations

import re
from typing import List, Optional

from .models import (
    Citation,
    CaseCitation,
    LegislationCitation,
    Pinpoint,
    JURISDICTIONS,
)


# --------------------------------------------------------------------------- #
# Patterns                                                                    #
# --------------------------------------------------------------------------- #

# Neutral citation: [2019] HCA 11
# Court codes are short alphanumeric strings; allow lowercase mid-word
# for codes like FedCFamC1A. Restrict to start-with-uppercase to avoid
# false positives.
_NEUTRAL_RE = re.compile(
    r"\[(?P<year>\d{4})\]\s+(?P<court>[A-Z][A-Za-z0-9]{1,15})\s+(?P<num>\d+)"
)

# Reported citation: (1992) 175 CLR 1
_REPORTED_RE = re.compile(
    r"\((?P<year>\d{4})\)\s+(?P<vol>\d+)\s+(?P<report>[A-Z][A-Za-z]{1,8})\s+(?P<page>\d+)"
)

# Paragraph-coded report (no volume; locator is `NN-NNN`, not a plain page).
# The leading group of report abbreviations is fixed here because the
# code-style locator is otherwise indistinguishable from "year-volume" noise.
_PARA_CODED_REPORTS = ("FLC", "ATR", "ALMD")
_PARA_CODED_REPORT_ALT = "|".join(_PARA_CODED_REPORTS)
_PARA_CODED_RE = re.compile(
    rf"\((?P<year>\d{{4}})\)\s+(?P<report>{_PARA_CODED_REPORT_ALT})\s+(?P<code>\d+\-\d+)"
)

# Pre-2009 industrial "Print" citation. The trailing date in parens is
# required: a bare "Print S6238" with no year is ambiguous and we leave
# it unparsed rather than emit a citation with no year.
_PRINT_RE = re.compile(
    r"Print\s+(?P<print_id>[A-Z]\d+)\s*\([^)]*?(?P<year>\d{4})\)"
)

# Case-name candidate, found by looking backwards. Allows short lowercase
# function words inside party names (of, and, the, for, on).
_CASE_NAME_RE = re.compile(
    r"""
    (?P<name>
        (?: Re | In\s+re )\s+ [A-Z][\w'.\-]+ (?:\s+[A-Z][\w'.\-]+)*
        |
        [A-Z][\w'.\-]+
        (?: \s+ (?: [A-Z][\w'.\-]+ | of | and | the | for | on ) )*
        \s+ v\.? \s+
        [A-Z][\w'.\-]+
        (?: \s+ (?: [A-Z][\w'.\-]+ | of | and | the | for | on ) )*
        (?: \s+ \( No\s+ \d+ \) )?
    )
    """,
    re.VERBOSE,
)

# Pinpoint, scanned forward from end of a case citation.
# Either a paragraph in square brackets, or a bare page number, after
# a comma or the word `at`.
_PINPOINT_PARA_RE = re.compile(
    r"^\s*(?:,\s*|\s+at\s+)\[(\d+)\](?:\s*[-–]\s*\[(\d+)\])?"
)
_PINPOINT_PAGE_RE = re.compile(
    r"^\s*(?:,\s*|\s+at\s+)(\d{1,5})(?:\s*[-–]\s*(\d{1,5}))?(?![A-Za-z\(\[])"
)

# Legislation / instrument title.
# Composed of "title-words" separated by spaces (optionally preceded by a
# comma). Title-words can be capitalised words, short lowercase joiners,
# parenthesised sub-titles like "(Resolution of Complaints)", or numeric
# tokens like "No.1". The title ends in one of three kind-keywords:
# Act, Rules, or Regulations (singular or plural).
_JURIS_ALT = "|".join(JURISDICTIONS)
_TITLE_WORD = (
    r"(?:"
    r"[A-Z][A-Za-z'\-]+"        # capitalised word
    r"|of|and|the|for|on|in|to|with|under|by"  # lowercase joiners
    r"|\([^)(]*\)"              # parenthesised sub-title (single level)
    r"|No\.\d+"                 # "No.1" style ordinal
    r"|\d+(?:\.\d+)*"           # bare numeric token
    r")"
)
_TITLE_BODY = rf"{_TITLE_WORD}(?:(?:,\s*|\s+){_TITLE_WORD})*"
_TITLE_KIND = r"(?:Act|Regulations?|Rules)"
_LEGISLATION_RE = re.compile(
    rf"(?P<title>{_TITLE_BODY}\s+{_TITLE_KIND})"
    rf"\s+(?P<year>\d{{4}})\s+\((?P<jur>{_JURIS_ALT})\)"
)

# Constitution: only treated as a legislation citation when followed by
# a section reference (otherwise "the Constitution" appears too often in
# free text to be a useful signal).
_CONSTITUTION_RE = re.compile(
    r"(?:Australian\s+Constitution|Commonwealth\s+Constitution|Constitution\s+of\s+(?:the\s+Commonwealth\s+of\s+)?Australia|the\s+Constitution|Constitution)"
)

# A single section/rule/reg/part identifier.
# Accepts: 117, 117(1)(a), 51(xxxi), 4.03.2, 5.3B, 8-1, 114B.2(2), 65DAA.
# Letters may appear after a digit run anywhere in the dotted/hyphenated
# sequence, not only at the end.
_SECTION_NUM = (
    r"\d+[A-Z]*"
    r"(?:[\.\-]\d+[A-Z]*)*"
    r"(?:\([^)]+\))*"
)
_SECTION_NUM_RE = re.compile(_SECTION_NUM)
# Comma- or "and"-joined list of section identifiers.
_SECTION_LIST = (
    rf"{_SECTION_NUM}"
    rf"(?:(?:\s*,\s*|\s+and\s+){_SECTION_NUM})*"
)
# Markers accepted before a section/rule/reg/part identifier.
# Order matters in the alternation: longer markers first so "ss" wins
# over "s", "rr" over "r", etc.
_SECTION_MARKERS = (
    r"(?:ss|sections?|rr|rules?|regs?|regulations?|pts?|parts?|s|r)"
)
_SECTION_RE = re.compile(
    rf"\b(?P<marker>{_SECTION_MARKERS})\b\.?\s+(?P<value>{_SECTION_LIST})",
    re.IGNORECASE,
)
# Same pattern, but anchored to the immediate start (with optional comma)
# so we can attach sections to a preceding legislation title without
# accidentally grabbing a section ref further down the sentence.
_SECTION_IMMEDIATE_RE = re.compile(
    rf"^\s*,?\s*\b(?P<marker>{_SECTION_MARKERS})\b\.?\s+(?P<value>{_SECTION_LIST})",
    re.IGNORECASE,
)

# Reversed form: "Section N of the X Act YYYY (Jur)".
# Models often write this construction; without supporting it, recall is
# under-counted for any tool that uses prose-style citations.
_REVERSED_LEGISLATION_RE = re.compile(
    r"\b(?P<marker>[Ss]ections?|[Ss][Ss]?|[Rr]ules?|[Rr][Rr]?|"
    r"[Rr]egulations?|[Rr]egs?|[Pp]arts?|[Pp]ts?)\b\.?\s+"
    rf"(?P<value>{_SECTION_LIST})\s+"
    r"of\s+(?:the\s+)?"
    rf"(?P<title>{_TITLE_BODY}\s+{_TITLE_KIND})"
    rf"\s+(?P<year>\d{{4}})\s+\((?P<jur>{_JURIS_ALT})\)"
)


# --------------------------------------------------------------------------- #
# Case parsing                                                                #
# --------------------------------------------------------------------------- #


# Words that occasionally appear capitalized at the start of a sentence
# and get absorbed by the case-name regex as a phantom party name.
# `In re X` is genuine and must be preserved.
_CASE_NAME_LEADING_STOPWORDS = ("In", "See", "Cf", "But", "Compare", "Contrast")


def _strip_leading_stopword(name: str) -> str:
    parts = name.split(None, 1)
    if len(parts) == 2 and parts[0] in _CASE_NAME_LEADING_STOPWORDS:
        # Preserve "In re ..." even though "In" is a stopword.
        if parts[0] == "In" and parts[1].startswith("re "):
            return name
        return parts[1]
    return name


def _find_case_name(text: str, citation_start: int) -> Optional[str]:
    """Return the last `Party v Party` pattern within ~200 chars of the citation."""
    window_start = max(0, citation_start - 200)
    window = text[window_start:citation_start]
    matches = list(_CASE_NAME_RE.finditer(window))
    if not matches:
        return None
    return _strip_leading_stopword(matches[-1].group("name").strip())


def _find_pinpoint(text: str, after: int) -> Optional[Pinpoint]:
    rest = text[after : after + 60]
    m = _PINPOINT_PARA_RE.match(rest)
    if m:
        first, second = m.group(1), m.group(2)
        para = first if not second else f"{first}-{second}"
        return Pinpoint(paragraphs=[para], raw=rest[: m.end()].strip())
    m = _PINPOINT_PAGE_RE.match(rest)
    if m:
        first, second = m.group(1), m.group(2)
        page = first if not second else f"{first}-{second}"
        return Pinpoint(pages=[page], raw=rest[: m.end()].strip())
    return None


def _parse_neutral(text: str) -> List[Citation]:
    out: List[Citation] = []
    for m in _NEUTRAL_RE.finditer(text):
        case = CaseCitation(
            year=int(m.group("year")),
            court=m.group("court"),
            number=int(m.group("num")),
            is_neutral=True,
            case_name=_find_case_name(text, m.start()),
            pinpoint=_find_pinpoint(text, m.end()),
            raw=m.group(0),
        )
        out.append(Citation(kind="case", span=(m.start(), m.end()), case=case))
    return out


def _parse_reported(text: str) -> List[Citation]:
    out: List[Citation] = []
    for m in _REPORTED_RE.finditer(text):
        case = CaseCitation(
            year=int(m.group("year")),
            volume=int(m.group("vol")),
            report=m.group("report"),
            page=int(m.group("page")),
            is_neutral=False,
            case_name=_find_case_name(text, m.start()),
            pinpoint=_find_pinpoint(text, m.end()),
            raw=m.group(0),
        )
        out.append(Citation(kind="case", span=(m.start(), m.end()), case=case))
    return out


def _parse_paragraph_coded(text: str) -> List[Citation]:
    out: List[Citation] = []
    for m in _PARA_CODED_RE.finditer(text):
        case = CaseCitation(
            year=int(m.group("year")),
            report=m.group("report"),
            paragraph_code=m.group("code"),
            is_neutral=False,
            case_name=_find_case_name(text, m.start()),
            pinpoint=_find_pinpoint(text, m.end()),
            raw=m.group(0),
        )
        out.append(Citation(kind="case", span=(m.start(), m.end()), case=case))
    return out


def _parse_print(text: str) -> List[Citation]:
    out: List[Citation] = []
    for m in _PRINT_RE.finditer(text):
        case = CaseCitation(
            year=int(m.group("year")),
            print_id=m.group("print_id"),
            is_neutral=False,
            case_name=_find_case_name(text, m.start()),
            raw=m.group(0),
        )
        out.append(Citation(kind="case", span=(m.start(), m.end()), case=case))
    return out


def parse_cases(text: str) -> List[Citation]:
    return (
        _parse_neutral(text)
        + _parse_reported(text)
        + _parse_paragraph_coded(text)
        + _parse_print(text)
    )


# --------------------------------------------------------------------------- #
# Legislation parsing                                                         #
# --------------------------------------------------------------------------- #


def _sections_immediately_after(
    text: str, after: int, max_gap: int = 80
) -> List[str]:
    """Return the list of section identifiers attached to a preceding title.

    A section ref must start within a few characters (optional comma + spaces)
    of `after`; refs further into the sentence are deliberately ignored so
    that `Crimes Act 1900 (NSW) is a state statute. Section 117 ...` does
    not attach `117` to the Act citation.
    """
    rest = text[after : after + max_gap]
    m = _SECTION_IMMEDIATE_RE.match(rest)
    if not m:
        return []
    return _SECTION_NUM_RE.findall(m.group("value"))


# Leading words that may be capitalised at the start of a sentence and
# accidentally absorbed into the title by the permissive title pattern.
# We strip them iteratively until what remains starts with a substantive
# capitalised word.
_LEGISLATION_LEADING_STOPWORDS = frozenset(
    {"The", "An", "A", "Under", "Per", "See", "Cf", "By", "In", "At", "On", "For", "To", "With"}
)

# Section-marker words that may appear as the leading token when the
# forward legislation pattern accidentally swallows a reversed citation
# like "Section 11 of the Surrogacy Act 2010 (NSW)". Strip them so the
# resulting title is comparable to the canonical form.
_SECTION_MARKER_WORDS = frozenset(
    {
        "Section", "Sections", "section", "sections",
        "Rule", "Rules", "rule", "rules",
        "Regulation", "Regulations", "regulation", "regulations",
        "Reg", "Regs", "reg", "regs",
        "Part", "Parts", "part", "parts",
        "Pt", "Pts", "pt", "pts",
        "S", "Ss", "SS", "s", "ss",
        "R", "Rr", "RR", "r", "rr",
    }
)


def _strip_title_article(title: str) -> str:
    """Iteratively strip leading articles, prepositions, section markers and
    numeric tokens from a title.

    Statute names always start with a substantive capitalised word
    ("Crimes", "Income", "Family"); anything before that came from the
    surrounding sentence, not the title itself.
    """
    parts = title.split()
    while len(parts) > 1:
        first = parts[0]
        if (
            first in _LEGISLATION_LEADING_STOPWORDS
            or first in _SECTION_MARKER_WORDS
            or first[0].islower()
            or first[0].isdigit()
        ):
            parts = parts[1:]
        else:
            break
    return " ".join(parts)


def _parse_legislation_acts(text: str) -> List[Citation]:
    """Parse legislation, regulations, and rules.

    Multi-section citations like `ss 8, 11` expand to one Citation per
    section so each can be verified independently and so cross-tool
    citation comparison is section-precise.
    """
    out: List[Citation] = []
    for m in _LEGISLATION_RE.finditer(text):
        title = _strip_title_article(m.group("title"))
        year = int(m.group("year"))
        jur = m.group("jur")
        sections = _sections_immediately_after(text, m.end())
        if sections:
            # Extend the citation span to cover the section ref as well,
            # so the verifier's surrounding-text window centres correctly.
            section_match = _SECTION_IMMEDIATE_RE.match(text[m.end():])
            section_end = m.end() + section_match.end() if section_match else m.end()
            for sec in sections:
                leg = LegislationCitation(
                    title=title,
                    year=year,
                    jurisdiction=jur,
                    section=sec,
                    raw=text[m.start():section_end],
                )
                out.append(
                    Citation(
                        kind="legislation",
                        span=(m.start(), section_end),
                        legislation=leg,
                    )
                )
        else:
            leg = LegislationCitation(
                title=title,
                year=year,
                jurisdiction=jur,
                section=None,
                raw=m.group(0),
            )
            out.append(
                Citation(
                    kind="legislation", span=(m.start(), m.end()), legislation=leg
                )
            )
    return out


def _parse_constitution(text: str) -> List[Citation]:
    """Constitution refs are only emitted when a section follows."""
    out: List[Citation] = []
    seen_spans: set = set()
    for m in _CONSTITUTION_RE.finditer(text):
        sections = _sections_immediately_after(text, m.end(), max_gap=40)
        if not sections:
            continue
        # Dedupe overlapping matches (e.g. "the Constitution" inside
        # "Australian Constitution"). Keep the longest.
        if any(s <= m.start() and e >= m.end() for s, e in seen_spans):
            continue
        seen_spans.add((m.start(), m.end()))
        for sec in sections:
            leg = LegislationCitation(
                title="Australian Constitution",
                jurisdiction="Cth",
                year=None,
                section=sec,
                raw=text[m.start() : m.end()],
            )
            out.append(
                Citation(
                    kind="legislation", span=(m.start(), m.end()), legislation=leg
                )
            )
    return out


def _parse_legislation_reversed(text: str) -> List[Citation]:
    """Parse the `section N of the X Act YYYY (Jur)` reversed form.

    Models often phrase citations this way; without this pattern, parser
    recall is unfair to any tool that writes in prose.
    """
    out: List[Citation] = []
    for m in _REVERSED_LEGISLATION_RE.finditer(text):
        title = _strip_title_article(m.group("title"))
        year = int(m.group("year"))
        jur = m.group("jur")
        sections = _SECTION_NUM_RE.findall(m.group("value"))
        for sec in sections:
            leg = LegislationCitation(
                title=title,
                year=year,
                jurisdiction=jur,
                section=sec,
                raw=m.group(0),
            )
            out.append(
                Citation(
                    kind="legislation", span=(m.start(), m.end()), legislation=leg
                )
            )
    return out


def parse_legislation(text: str) -> List[Citation]:
    cites = (
        _parse_legislation_acts(text)
        + _parse_legislation_reversed(text)
        + _parse_constitution(text)
    )
    return _dedupe_legislation_subsets(cites)


# --------------------------------------------------------------------------- #
# Top-level                                                                   #
# --------------------------------------------------------------------------- #


def _dedupe_by_span(citations: List[Citation]) -> List[Citation]:
    """Drop citations whose span is fully contained inside another."""
    citations = sorted(citations, key=lambda c: (c.span[0], -c.span[1]))
    out: List[Citation] = []
    for c in citations:
        if any(
            o.span[0] <= c.span[0] and o.span[1] >= c.span[1] and o is not c
            for o in citations
            if (o.span[0], o.span[1]) != (c.span[0], c.span[1])
        ):
            continue
        out.append(c)
    return out


def _dedupe_legislation_subsets(citations: List[Citation]) -> List[Citation]:
    """When the forward and reversed legislation patterns both fire on the
    same prose ("Section 11 of the X Act 2010 (NSW)"), the forward pattern
    produces a no-section citation that is a subset of the reversed-pattern
    citation. Drop the no-section variant when an equivalent with-section
    sibling exists.
    """
    out: List[Citation] = []
    for c in citations:
        if c.kind != "legislation" or not c.legislation or c.legislation.section is not None:
            out.append(c)
            continue
        leg = c.legislation
        has_sibling = any(
            o is not c
            and o.kind == "legislation"
            and o.legislation
            and o.legislation.title == leg.title
            and o.legislation.year == leg.year
            and o.legislation.jurisdiction == leg.jurisdiction
            and o.legislation.section is not None
            and abs(o.span[0] - c.span[0]) <= len(c.legislation.raw or "") + 5
            for o in citations
        )
        if has_sibling:
            continue
        out.append(c)
    return out


def parse(text: str) -> List[Citation]:
    """Return all citations in `text`, sorted by position of first appearance."""
    if not text:
        return []
    cites = parse_cases(text) + parse_legislation(text)
    cites = _dedupe_by_span(cites)
    return sorted(cites, key=lambda c: c.span[0])
