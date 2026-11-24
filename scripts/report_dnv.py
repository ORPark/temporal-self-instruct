"""H14 report: Divide-and-Verify on Vinoground Video (format-specific; reported apart from general methods).
Rules fixed before results (docs/01_log.md H14): main = argmax_k [z_k - z_k,rev] (per-segment RCD),
aux = argmax_k z_k. A Video pair counts only if both its pos and neg questions are right; Group needs the
Text pair right too (Text from 8-frame runs: base orig, and the general best deb+TCD).
Paired bootstrap over pairs vs the 8-frame base Video prediction.

usage: report_dnv.py [--dnv outputs/eval/base_dnv/vino_dnv_f16.jsonl] [--base outputs/eval/base]"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vtc.analysis import load_run, merge_runs, predict

ap = argparse.ArgumentParser()
ap.add_argument("--dnv", default="outputs/eval/base_dnv/vino_dnv_f16.jsonl")
ap.add_argument("--base", default="outputs/eval/base")
ap.add_argument("--optrev", default="outputs/eval/base_optrev")
ap.add_argument("--base16", default="outputs/eval/base16", help="16-frame base (same frame count as DnV), if evaluated")
ap.add_argument("--n", type=int, default=2000)
a = ap.parse_args()

D = {}
for l in open(a.dnv, encoding="utf-8"):
    r = json.loads(l); D[r["qid"]] = r
z = lambda r, k: r["z"][k]
RULES = {
    "aux: argmax z": lambda r: int(z(r, "s2") > z(r, "s1")),
    "main: argmax z - z_rev": lambda r: int(z(r, "s2") - z(r, "s2r") > z(r, "s1") - z(r, "s1r")),
}
base = {r["qid"]: r for r in predict(load_run(a.base, benches=("vinoground",)))}
gen = {r["qid"]: r for r in predict(merge_runs(a.base, a.optrev), rule="deb+tcd") if r["bench"] == "vinoground"}
pairs = sorted({int(q[1:].split("_")[0]) for q in D if q.startswith("v")})
pairs = [p for p in pairs if f"v{p}_pos" in D and f"v{p}_neg" in D]
print(f"pairs with both video questions scored: {len(pairs)} (split black/mid: "
      f"{sum(D[f'v{p}_pos']['split'] == 'black' for p in pairs)}/{sum(D[f'v{p}_pos']['split'] == 'mid' for p in pairs)})")


def ok(R, q, pred=None):
    return (pred if pred is not None else R[q]["p"]) == R[q]["gold"]


vb = np.array([ok(base, f"v{p}_pos") and ok(base, f"v{p}_neg") for p in pairs], float)
tb = np.array([ok(base, f"t{p}_pos") and ok(base, f"t{p}_neg") for p in pairs], float)
tg = np.array([ok(gen, f"t{p}_pos") and ok(gen, f"t{p}_neg") for p in pairs], float)
rng = np.random.default_rng(0)
idx = rng.integers(0, len(pairs), size=(a.n, len(pairs)))


def ci(d):
    b = 100 * d[idx].mean(1)
    return f"{100 * d.mean():+.1f} [{np.percentile(b, 2.5):+.1f},{np.percentile(b, 97.5):+.1f}]"


print(f"{'rule':26s} {'Video':>6s} {'vs base':>18s} {'G(base T)':>10s} {'G(deb+TCD T)':>13s} {'vs deb+TCD base G':>19s} first-seg%")
print(f"{'base 8f (orig)':26s} {100 * vb.mean():6.1f} {'':18s} {100 * (vb * tb).mean():10.1f} {100 * (vb * tg).mean():13.1f}")
b16 = {r["qid"]: r for r in predict(load_run(a.base16, frames=16, benches=("vinoground",)))}
v16 = None
if all(f"v{p}_{s}" in b16 for p in pairs for s in ("pos", "neg")):
    v16 = np.array([ok(b16, f"v{p}_pos") and ok(b16, f"v{p}_neg") for p in pairs], float)
    print(f"{'base 16f (orig)':26s} {100 * v16.mean():6.1f} {ci(v16 - vb):>18s} {100 * (v16 * tb).mean():10.1f} {100 * (v16 * tg).mean():13.1f}")
else:
    print("base 16f Vinoground not evaluated yet (eval16_base) -> no same-frame-count baseline")
for name, f in RULES.items():
    v = np.array([ok(D, f"v{p}_pos", f(D[f"v{p}_pos"])) and ok(D, f"v{p}_neg", f(D[f"v{p}_neg"])) for p in pairs], float)
    first = 100 * np.mean([f(D[q]) == 0 for q in D if q.startswith("v")])
    print(f"{name:26s} {100 * v.mean():6.1f} {ci(v - vb):>18s} {100 * (v * tb).mean():10.1f} {100 * (v * tg).mean():13.1f} "
          f"{ci(v * tg - vb * tg):>19s} {first:5.1f}")
    if v16 is not None:
        print(f"{'':26s} vs base 16f: {ci(v - v16)}")
