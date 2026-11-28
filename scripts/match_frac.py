"""Pick --tsi_frac for a new TSI arm so that its number of TSI aux samples is the closest to a reference run's
(stage-14 budget rule: closest 0.05 step, ties -> the smaller frac). Uses the count_aux replay (no GPU).
Prints the frac alone on stdout (diagnostics on stderr), so a queue line can use $(python match_frac.py ...).
usage: match_frac.py --ref outputs/train/tsi_norev --set tsi_unit=slot tsi_path=outputs/tsi/slot_captions_grounded.jsonl tsi_ground_min=0.1"""
import argparse, json, os, sys, tempfile

ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True)
ap.add_argument("--set", nargs="*", default=[], help="key=value overrides of the reference args.json")
a = ap.parse_args()
sys.argv = [sys.argv[0]]                       # count_aux runs its CLI loop over argv on import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import count_aux as CA  # noqa: E402


def val(v):
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return v


base = json.load(open(os.path.join(a.ref, "args.json"), encoding="utf-8"))
_, _, _, per = CA.replay(a.ref)
target = sum(c["tsi"] for c in per)
over = dict(kv.split("=", 1) for kv in a.set)
over = {k: val(v) for k, v in over.items()}
tmp = tempfile.mkdtemp()
best = None
for k in range(1, 21):
    f = round(0.05 * k, 2)
    json.dump(dict(base, **over, tsi_frac=f), open(os.path.join(tmp, "args.json"), "w"))
    _, tsi, _, p = CA.replay(tmp)
    n = sum(c["tsi"] for c in p)
    print(f"frac {f:.2f}: videos {len(tsi)}, aux {n} (target {target})", file=sys.stderr)
    if best is None or abs(n - target) < abs(best[1] - target):
        best = (f, n)
print(f"chosen frac {best[0]:.2f} -> aux {best[1]} (target {target})", file=sys.stderr)
print(f"{best[0]:.2f}")
