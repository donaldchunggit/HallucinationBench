"""Australian legal citation parser.

Standalone module: takes free text, returns structured citation objects.
No dependency on the benchmark harness — safe to vendor into other projects.
"""

from .models import (
    Citation,
    CaseCitation,
    LegislationCitation,
    Pinpoint,
    JURISDICTIONS,
)
from .parser import parse, parse_cases, parse_legislation

__all__ = [
    "Citation",
    "CaseCitation",
    "LegislationCitation",
    "Pinpoint",
    "JURISDICTIONS",
    "parse",
    "parse_cases",
    "parse_legislation",
]
