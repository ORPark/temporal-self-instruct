"""Post hoc (12-14): decompose base -> LM-only -> TSI / TSI+M gains per model size (3 seeds, same-seed pairs, judge_seeds.py).
usage: decomp_gains.py <repo root> <out dir>  (reuses existing decomp_*.json in out dir)"""
import json, os, subprocess, sys

ROOT = sys.argv[1]
OUT = sys.argv[2]
PY = os.path.join(ROOT, ".venv", "Scripts", "python")
SIZES = {
    "0.8B": dict(base="08b/base", lm="08b/lm_s{k}", tsn="08b/tsn_s{k}", cam="08b/cam_s{k}"),
    "2B": dict(base="base", lm="lmx_s{k}", tsn="tsn_s{k}", cam="cam_s{k}"),
    "9B": dict(base="9b/base", lm="9b/lm_s{k}", tsn="9b/tsn_s{k}", cam="9b/cam_s{k}"),
}
COMPS = [("LM-only - base", "lm", "base"), ("TSI - LM-only", "tsn", "lm"), ("TSI+M - LM-only", "cam", "lm"),
         ("TSI+M - base", "cam", "base")]
rows = {}
for size, R in SIZES.items():
    for label, t, b in COMPS:
        args = []
        for k in (1, 2, 3):
            tt, bb = R[t].format(k=k), R[b].format(k=k)
            args += ["--pair", f"{tt}:{bb}", "--dev", f"{tt}_dev:{bb}_dev"]
        out = os.path.join(OUT, f"decomp_{size}_{t}_{b}.json")
        if not os.path.exists(out):
            p = subprocess.run([PY, "scripts/judge_seeds.py", *args, "--out", out], cwd=ROOT, capture_output=True, text=True)
            if p.returncode:
                print(size, label, "FAILED", p.stderr[-400:]); continue
        r = json.load(open(out, encoding="utf-8"))
        bym = {}
        for s in r["per_seed"]:
            for m, v in s["by_metric"].items():
                bym.setdefault(m, []).append(v)
        P = r["pooled"]
        rows[(size, label)] = dict(macro=P["macro"], moved=P["moved_odd_all"], even=P["even_stay"], dev=P["dev"],
                                   by={m: sum(v) / len(v) for m, v in bym.items()})


def f(x):
    if isinstance(x, dict):
        return f"{x['diff']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]"
    return f"{x:+.2f}"


for (size, label), v in rows.items():
    print(f"{size:5s} {label:16s} macro {f(v['macro'])} | moved {f(v['moved'])} | even {f(v['even'])} | dev {f(v['dev'])}")
print()
mets = list(next(iter(rows.values()))["by"].keys())
print("per metric (pooled mean of seeds):", mets)
for (size, label), v in rows.items():
    print(f"{size:5s} {label:16s} " + " ".join(f"{v['by'][m]:+6.2f}" for m in mets))
