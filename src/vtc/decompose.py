"""Temporal-to-Static Decomposition (TSD): parse an order/change statement into (early event, late event).
Text only; written before any TSD result (2026-11-23 15:40).
  "from A to B" / "A turns into B" / "changes from A to B" -> (A, B)
  "A, then B" / "A and then B" / "first A, then B"          -> (A, B)
  "A before B"                                              -> (A, B)
  "A after B"                                               -> (B, A)
Returns None when no ordered pair is found (e.g. "simultaneously", single events)."""
import re

_CLEAN = re.compile(r"[\s.,;:!?]+$")


def _c(t):
    t = _CLEAN.sub("", t.strip())
    t = re.sub(r"^(first|firstly|initially|at first)[,]?\s+", "", t, flags=re.I)
    return t.strip()


def parse_pair(text):
    s = text.strip()
    m = re.match(r"^(.*?)\b(?:changes?|changing|transforms?|turns?|goes|going|transitions?)?\s*\bfrom\b\s+(.+?)\s+\bto\b\s+(.+)$", s, re.I)
    if m and len(m.group(2)) > 1 and len(m.group(3)) > 1:
        subj = m.group(1).strip()
        a, b = _c(m.group(2)), _c(m.group(3))
        if subj and len(subj.split()) <= 6:
            return (f"{subj} {a}".strip(), f"{subj} {b}".strip())
        return (a, b)
    m = re.match(r"^(.+?),?\s+(?:and\s+)?then\s+(.+)$", s, re.I)
    if m:
        return (_c(m.group(1)), _c(m.group(2)))
    m = re.match(r"^(.+?)\s+\bbefore\b\s+(.+)$", s, re.I)
    if m:
        return (_c(m.group(1)), _c(m.group(2)))
    m = re.match(r"^(.+?)\s+\bafter\b\s+(.+)$", s, re.I)
    if m:
        return (_c(m.group(2)), _c(m.group(1)))
    return None
