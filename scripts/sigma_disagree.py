"""Item-level odd-sigma (v2 rules) disagreements between two eval runs: per bench/sub/dim gains and losses,
then random examples of each (question text, sigma, argmax under orig and rev for both runs).
usage (repo root): sigma_disagree.py <run A> <run B> [n_print]"""
import sys, random, collections
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
A, B = sys.argv[1], sys.argv[2]; NP = int(sys.argv[3]) if len(sys.argv) > 3 else 6
from vtc.analysis import load_run, load_sigma
from vtc import benchmarks as BM
import numpy as np
sig = load_sigma("outputs/sigma/rules_v2.jsonl")
def hits(d):
    out = {}
    for r in load_run(f"outputs/eval/{d}"):
        s = sig.get(r["qid"])
        if not s or not s.get("valid", True) or s["sigma"] is None or "s_rev" not in r: continue
        if r["bench"] == "vinoground" and r["sub"] == "video": continue
        n = len(r["s_orig"]); g = s["sigma"]
        if len(g) != n or g == list(range(n)): continue
        po, pr = int(np.argmax(r["s_orig"])), int(np.argmax(r["s_rev"]))
        out[r["qid"]] = dict(hit=pr == g[po], po=po, pr=pr, g=g, gold=r["gold"], key=(r["bench"], r["sub"], r.get("dim")))
    return out
hA, hB = hits(A), hits(B)
q = [k for k in hA if k in hB]
c = collections.Counter()
for k in q:
    c[(hA[k]["key"], hA[k]["hit"], hB[k]["hit"])] += 1
keys = sorted({hA[k]["key"] for k in q}, key=str)
print(f"{'bench/sub/dim':40s} n   {A}->{B}: gain(0->1) loss(1->0) net")
for kk in keys:
    n = sum(v for (a, *_), v in c.items() if a == kk)
    g = c[(kk, False, True)]; l = c[(kk, True, False)]
    print(f"{'/'.join(map(str, kk)):40s} {n:4d}  +{g:3d} -{l:3d}  {g - l:+d}")
items = {}
for f in (BM.tempcompass, BM.vinoground, BM.tomato):
    for it in f(): items[it["qid"]] = it
rnd = random.Random(0)
for lab, cond in (("LOSS (A hit, B miss)", lambda k: hA[k]["hit"] and not hB[k]["hit"]), ("GAIN (A miss, B hit)", lambda k: not hA[k]["hit"] and hB[k]["hit"])):
    ks = [k for k in q if cond(k)]; rnd.shuffle(ks)
    print(f"\n===== {lab}: {len(ks)}")
    for k in ks[:NP]:
        it = items[k]
        print(f"--- {k} {hA[k]['key']} sigma={hA[k]['g']} gold={hA[k]['gold']} | {A}: orig {hA[k]['po']} rev {hA[k]['pr']} | {B}: orig {hB[k]['po']} rev {hB[k]['pr']}")
        print(it["question"][:400])
