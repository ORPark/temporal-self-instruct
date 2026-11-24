"""Rule-based time-reversal answer map sigma, from option/question TEXT only (no labels, no video).
Fixed before any flip-test result was computed (2026-11-23 15:10).

R(text): time reversal of a description.
  - "from A to B"               -> "from B to A"            (order swap only; no word swaps, else double reversal)
  - "A, then B" / "A and then B" / "first A, then B" -> "R(B), then R(A)"
  - "A before B" -> "R(B) before R(A)"; "A after B" -> "R(B) after R(A)"
  - otherwise word-level swaps from a lexicon of time-odd antonyms (direction of motion, monotone change).
    Time-even words (speed, counts, colors, object identity) are deliberately absent.
sigma[j] = k if norm(R(opt_j)) == norm(opt_k); identity if R leaves opt_j unchanged.
If some option has no image among the options, the question is marked invalid (decoder falls back to
the original-only score). Yes/no: sigma = swap if R changes the question text, else identity.

v2 (2026-11-24): norm() also canonicalises counter-clockwise / counter clockwise / anti-clockwise /
anticlockwise to "counterclockwise". v1 left the hyphenated spelling as two words, so every option set
mixing "Clockwise" and "Counter-clockwise" (all of TOMATO rotation) had no match and was marked invalid.
v1 (outputs/sigma/rules.jsonl) is kept frozen for every number logged before 2026-11-24; v2 is
outputs/sigma/rules_v2.jsonl."""
import json, os, re, sys

PAIRS = [
    ("left", "right"), ("leftward", "rightward"), ("leftwards", "rightwards"),
    ("clockwise", "counterclockwise"), ("clockwise", "counter-clockwise"), ("clockwise", "anticlockwise"),
    ("up", "down"), ("upward", "downward"), ("upwards", "downwards"),
    ("rising", "falling"), ("rises", "falls"), ("rise", "fall"), ("raising", "lowering"), ("raises", "lowers"),
    ("ascending", "descending"), ("ascends", "descends"),
    ("increasing", "decreasing"), ("increases", "decreases"), ("increase", "decrease"),
    ("bigger", "smaller"), ("larger", "smaller"), ("grow", "shrink"), ("grows", "shrinks"), ("growing", "shrinking"),
    ("expanding", "contracting"), ("expands", "contracts"),
    ("brighter", "darker"), ("lighter", "darker"),
    ("opening", "closing"), ("opens", "closes"), ("open", "close"), ("opened", "closed"),
    ("towards", "away from"), ("toward", "away from"), ("approaching", "moving away"),
    ("forward", "backward"), ("forwards", "backwards"),
    ("zooming in", "zooming out"), ("zoom in", "zoom out"), ("zooms in", "zooms out"),
    ("entering", "leaving"), ("enters", "leaves"), ("enter", "leave"),
    ("appearing", "disappearing"), ("appears", "disappears"), ("appear", "disappear"),
    ("filling", "emptying"), ("fills", "empties"), ("inflating", "deflating"),
    ("assembling", "disassembling"), ("putting on", "taking off"), ("puts on", "takes off"),
    ("picking up", "putting down"), ("picks up", "puts down"),
    ("pushing", "pulling"), ("pushes", "pulls"), ("push", "pull"),
    ("speeding up", "slowing down"), ("accelerating", "decelerating"),
    ("tightening", "loosening"), ("melting", "freezing"), ("sunrise", "sunset"),
    ("before", "after"),
]
_MAP = {}
for a, b in PAIRS:
    _MAP.setdefault(a, b); _MAP.setdefault(b, a)
_KEYS = sorted(_MAP, key=len, reverse=True)
_WORD_RE = re.compile(r"\b(" + "|".join(re.escape(k) for k in _KEYS) + r")\b", re.I)


def _swap_words(t):
    def rep(m):
        w = m.group(0); r = _MAP[w.lower()]
        return r.capitalize() if w[0].isupper() else r
    return _WORD_RE.sub(rep, t)


def reverse_text(t):
    s = t.strip()
    m = re.match(r"^(.*?\bfrom\b\s+)(.+?)(\s+\bto\b\s+)(.+?)([.\s]*)$", s, re.I)
    if m:
        return f"{m.group(1)}{m.group(4)}{m.group(3)}{m.group(2)}{m.group(5)}"
    m = re.match(r"^(?:first[,]?\s+)?(.+?),?\s+(?:and\s+)?then\s+(.+?)([.\s]*)$", s, re.I)
    if m:
        return f"{_swap_words(m.group(2))}, then {_swap_words(m.group(1))}{m.group(3)}"
    m = re.match(r"^(.+?)\s+\b(before|after)\b\s+(.+?)([.\s]*)$", s, re.I)
    if m:
        return f"{_swap_words(m.group(3))} {m.group(2)} {_swap_words(m.group(1))}{m.group(4)}"
    return _swap_words(s)


_CCW_RE = re.compile(r"\b(?:counter|anti)[- ]?clockwise\b")


def norm(t, v=1):
    t = t.lower()
    if v >= 2:
        t = _CCW_RE.sub("counterclockwise", t)
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    return " ".join(w for w in t.split() if w not in {"the", "a", "an"})


def sigma_for_options(opts, v=1):
    n = len(opts)
    N = [norm(o, v) for o in opts]
    sig = []
    for j, o in enumerate(opts):
        r = norm(reverse_text(o), v)
        if r == N[j]:
            sig.append(j); continue
        hits = [k for k in range(n) if N[k] == r]
        if not hits:
            return None
        sig.append(hits[0])
    return sig if sorted(sig) == list(range(n)) else None


def build(benches=("tempcompass", "vinoground", "tomato", "nextqa_dev"), two_opt=False, v=1):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from vtc.benchmarks import LOADERS, _OPT_RE
    out = []
    for b in benches:
        for it in LOADERS[b]():
            q = it["question"]
            if it["sub"] == "yn":
                stem = q.split("\n")[0]
                odd = norm(reverse_text(stem), v) != norm(stem, v)
                out.append({"qid": it["qid"], "kind": "yn", "sigma": [1, 0] if odd else [0, 1], "valid": True})
                continue
            opts = [m.group(2) for m in _OPT_RE.finditer(q)]
            sig = sigma_for_options(opts, v) if len(opts) >= 2 else None
            if sig is None and two_opt and len(opts) == 2 and all(norm(reverse_text(o), v) != norm(o, v) for o in opts):
                sig = [1, 0]   # both options are time-odd and each other's only candidate image
            out.append({"qid": it["qid"], "kind": "mc", "sigma": sig, "valid": sig is not None})
    return out


if __name__ == "__main__":
    # usage: sigma_rules.py [out_path] [two_opt] [v2]
    path = sys.argv[1] if len(sys.argv) > 1 else "outputs/sigma/rules.jsonl"
    rows = build(two_opt="two_opt" in sys.argv[2:], v=2 if "v2" in sys.argv[2:] else 1)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(len(rows), "written to", path)
