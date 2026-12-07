"""Stage 27: no TSI-W wording may equal or nearly repeat (word Jaccard >= 0.6) a question line of an evaluation
benchmark (case, punctuation and a / the / this ignored). Prints the closest benchmark line of every wording as well. usage: check_wordings.py"""
import os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vtc import benchmarks as BM
from vtc.tsi_wordings import STEMS


def norm(t):
    return " ".join(w for w in re.sub(r"[^a-z0-9 ]", " ", t.lower()).split() if w not in ("the", "this", "a"))


lines = {}
for f in ("tempcompass", "vinoground", "tomato", "motionbench", "tvbench", "nextqa_dev"):
    if not hasattr(BM, f):
        print("no loader:", f); continue
    items = getattr(BM, f)()
    print(f, len(items))
    for it in items:
        for l in it["question"].split("\n"):
            lines.setdefault(norm(l), f)
S = [norm(s) for s in STEMS]
assert len(set(S)) == len(STEMS) == 20, "wordings must be distinct"
bad = []
for s, n in zip(STEMS, S):
    w = set(n.split())
    j, l = max((len(w & set(x.split())) / max(1, len(w | set(x.split()))), x) for x in lines)
    if j >= 0.6:
        bad.append((s, l))
    print(f"{j:.2f}  {s}  <->  {l} ({lines[l]})")
print("TOO CLOSE TO A BENCHMARK LINE:", bad)
sys.exit(1 if bad else 0)
