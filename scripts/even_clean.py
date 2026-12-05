import os, sys, numpy as np
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from vtc.analysis import load_run, load_sigma, predict
from judge_comp import item_hits
sig = load_sigma("outputs/sigma/rules_v2.jsonl")
CLEAN = {("tempcompass", "action"), ("tempcompass", "speed"), ("tomato", "count")}
runs = sys.argv[1].split(","); ref = sys.argv[2]
H = {r: item_hits(predict(load_run(os.path.join("outputs/eval", r))), sig) for r in runs}
common = set.intersection(*[set(h) for h in H.values()])
ev = sorted(q for q in common if H[ref][q][0] == "even")
import re; from vtc import benchmarks as BM; QT = {it["qid"]: it["question"] for f in (BM.tempcompass, BM.tomato) for it in f()}; PAT = re.compile(r"revers|backward|rewind|followed by|bintob|bfirstb|bthenb|earlier|later|begin|end of|start", re.I)
cl = [q for q in ev if H[ref][q][2] in CLEAN and not PAT.search(QT.get(q, ""))]; su = [q for q in ev if H[ref][q][2] not in CLEAN]
def boot(d, n=2000):
    idx = np.random.default_rng(0).integers(0, len(d), size=(n, len(d))); b = 100 * d[idx].mean(1)
    return 100 * d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
print(f"clean even n={len(cl)} (TC action, TC speed, TOMATO count); suspect even n={len(su)}")
print(f"{'run':18s} {'clean':>6s} {'suspect':>8s} {'all':>6s}   clean - {ref} [95% CI]        suspect - {ref}")
for r in runs:
    c = np.array([H[r][q][1] for q in cl], float); s = np.array([H[r][q][1] for q in su], float)
    c0 = np.array([H[ref][q][1] for q in cl], float); s0 = np.array([H[ref][q][1] for q in su], float)
    m, lo, hi = boot(c - c0); ms, los, his = boot(s - s0)
    print(f"{r:18s} {100*c.mean():6.1f} {100*s.mean():8.1f} {100*np.r_[c,s].mean():6.1f}   {m:+5.2f} [{lo:+.2f}, {hi:+.2f}]   {ms:+6.2f} [{los:+.2f}, {his:+.2f}]")
