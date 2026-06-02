"""Citation data classes.

A `Citation` is a thin wrapper that lets callers iterate a uniform list
regardless of whether the underlying item is a case or legislation reference.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

JURISDICTIONS = ("Cth", "NSW", "Vic", "Qld", "WA", "SA", "Tas", "ACT", "NT")


@dataclass
class Pinpoint:
    paragraphs: List[str] = field(default_factory=list)
    pages: List[str] = field(default_factory=list)
    raw: str = ""

    def is_empty(self) -> bool:
        return not self.paragraphs and not self.pages


@dataclass
class CaseCitation:
    year: int
    case_name: Optional[str] = None
    court: Optional[str] = None          # neutral citation court code, e.g. "HCA"
    number: Optional[int] = None         # neutral citation case number
    volume: Optional[int] = None         # report-series volume
    report: Optional[str] = None         # report abbreviation, e.g. "CLR"
    page: Optional[int] = None           # first page in report (integer-paged series)
    paragraph_code: Optional[str] = None # for paragraph-coded series (e.g. FLC 93-286)
    print_id: Optional[str] = None       # pre-2009 industrial Print ID, e.g. "S6238"
    is_neutral: bool = False
    pinpoint: Optional[Pinpoint] = None
    raw: str = ""

    def normalized(self) -> str:
        """Canonical short form, used for cross-tool comparison."""
        if self.print_id:
            return f"Print {self.print_id}"
        if self.is_neutral:
            return f"[{self.year}] {self.court} {self.number}"
        if self.paragraph_code:
            return f"({self.year}) {self.report} {self.paragraph_code}"
        return f"({self.year}) {self.volume} {self.report} {self.page}"


def _derive_section_marker(title: str) -> str:
    """Pick the conventional pinpoint marker from the title's trailing kind word.
    Act → s, Rules → r, Regulations / Regulation → reg.
    """
    last = title.rsplit(None, 1)[-1].lower() if title else ""
    if last == "rules":
        return "r"
    if last.startswith("regulation"):
        return "reg"
    return "s"


@dataclass
class LegislationCitation:
    title: str
    jurisdiction: str
    year: Optional[int] = None
    section: Optional[str] = None
    raw: str = ""

    @property
    def section_marker(self) -> str:
        return _derive_section_marker(self.title)

    def normalized(self) -> str:
        head = f"{self.title}"
        if self.year:
            head += f" {self.year}"
        head += f" ({self.jurisdiction})"
        if self.section:
            head += f" {self.section_marker} {self.section}"
        return head


@dataclass
class Citation:
    kind: str  # 'case' | 'legislation'
    span: Tuple[int, int]
    case: Optional[CaseCitation] = None
    legislation: Optional[LegislationCitation] = None

    def normalized(self) -> str:
        if self.kind == "case" and self.case:
            return self.case.normalized()
        if self.kind == "legislation" and self.legislation:
            return self.legislation.normalized()
        return ""
