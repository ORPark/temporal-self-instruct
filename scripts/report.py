"""Print comparison tables for eval runs.
usage: report.py RUN [RUN ...] [--rules orig,tcd:rev:1.0,...] [--boot 2000]
  RUN   = name=dirA+dirB+...  (dirs of the SAME model are merged by qid; name optional)
  rules = orig | tcd:<pert>:<alpha> | deb | deb+tcd:<pert>:<alpha>   (applied to every run if available)
The first (run, rule) row is the reference for paired bootstrap 95% CIs."""
import argparse, copy, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vtc.analysis import merge_runs, predict, headline, by_dim, order_sensitivity, paired_bootstrap, format_validity, HEAD, equivariance, load_sigma

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--rules", default="orig")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--dims", type=int, default=1)
ap.add_argument("--extra", type=int, default=0, help="print order sensitivity / format validity")
ap.add_argument("--frames", type=int, default=8)
a = ap.parse_args()


def parse_rule(rs):
    parts = rs.split("+")
    rule, pert, alpha = [], "rev", 1.0
    for p in parts:
        if p.startswith("tcd"):
            f = p.split(":")
            rule.append("tcd"); pert = f[1] if len(f) > 1 else "rev"; alpha = float(f[2]) if len(f) > 2 else 1.0
        else:
            rule.append(p)
    return "+".join(rule), pert, alpha


runs = []
for spec in a.runs:
    name, dirs = (spec.split("=", 1) if "=" in spec else (None, spec))
    dirs = dirs.split("+")
    r = merge_runs(*dirs, frames=a.frames)
    runs.append((name or os.path.basename(os.path.normpath(dirs[0])), r))

variants = []
for name, r in runs:
    if not r:
        continue
    for rs in a.rules.split(","):
        rule, pert, alpha = parse_rule(rs)
        need = (["s_" + pert] if "tcd" in rule else []) + (["s_optrev"] if "deb" in rule else [])
        if all(k in r[0] for k in need):
            variants.append((f"{name} [{rs}]", predict(copy.deepcopy(r), rule, alpha, pert)))

cols = ["TC-MC", "TC-YN", "TC-CM", "Vino-T", "Vino-V", "Vino-G", "TOMATO", "macro"]
w = max(len(v[0]) for v in variants) + 2
print("| model".ljust(w) + " | " + " | ".join(cols) + " |")
for name, r in variants:
    h = headline(r)
    print(("| " + name).ljust(w) + " | " + " | ".join(f"{h[k]:6.2f}" for k in HEAD + ["macro"]) + " |")

if len(variants) > 1 and a.boot:
    ref_name, ref = variants[0]
    print(f"\nPaired bootstrap vs {ref_name}: diff [95% CI]; * = CI excludes 0")
    for name, r in variants[1:]:
        bs = paired_bootstrap(ref, r, n=a.boot)
        cells = []
        for k in HEAD + ["macro"]:
            p, lo, hi = bs[k]
            cells.append(f"{p:+.2f}[{lo:+.1f},{hi:+.1f}]" + ("*" if (lo > 0 or hi < 0) else ""))
        print(f"{name}: " + "  ".join(f"{c}={x}" for c, x in zip(cols, cells)))

if a.dims:
    print("\nTempCompass accuracy by dimension (all subtasks pooled)")
    dims = None
    for name, r in variants:
        d = by_dim(r)
        if dims is None:
            dims = list(d)
            print("| model".ljust(w) + " | " + " | ".join(f"{x[:9]:>9}" for x in dims) + " |")
        print(("| " + name).ljust(w) + " | " + " | ".join(f"{d.get(x, float('nan')):9.2f}" for x in dims) + " |")

if a.extra:
    sig_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "sigma", "rules.jsonl")
    if os.path.exists(sig_path):
        S = load_sigma(sig_path)
        print("\nResearch-question metric (single forward): time-odd flips per sigma / time-even stays")
        for name, r in runs:
            if r and "s_rev" in r[0]:
                print(f"  {name}:", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in equivariance(r, S).items()})
    for name, r in runs:
        for pert in ("rev", "frev"):
            if r and f"s_{pert}" in r[0]:
                print(f"order sensitivity {name} (orig vs {pert}):", {k: round(v, 4) for k, v in order_sensitivity(r, pert).items()})
        print(f"format validity {name}:", {k: round(v, 1) for k, v in format_validity(r).items()})
