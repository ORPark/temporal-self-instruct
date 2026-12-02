"""Held-out check (stage 18 appendix, pre-registered before any result): MotionBench dev (4,017) and TVBench (9 tasks,
2,205), benchmarks never inspected item by item during method design (stage-17 blind rule). Descriptive, no gate.

Groups are sets of runs (seeds); a comparison A:B reports the per-item mean correctness over A's runs minus that
over B's runs, overall and per category, with a 95% item-bootstrap CI.
usage: judge_heldout.py --group base=base_ho --group tsi=tsn_s1_ho,tsn_s2_ho,tsn_s3_ho ...
                        --compare tsi:base --compare tmv:cam ... --out outputs/judge/stage18_heldout.json"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vtc.analysis import load_run, predict

EVAL = "outputs/eval"
NB = 2000


def correct(run):
    recs = predict(load_run(os.path.join(EVAL, run), frames=8, benches=("motionbench", "tvbench")))
    assert recs, f"no held-out outputs in {run}"
    return {r["qid"]: (float(r["p"] == r["gold"]), r["bench"], r["sub"]) for r in recs}


def boot(d, seed=0):
    idx = np.random.default_rng(seed).integers(0, len(d), size=(NB, len(d)))
    b = 100 * d[idx].mean(1)
    return float(100 * d.mean()), [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", action="append", default=[])
    ap.add_argument("--compare", action="append", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    G = {}
    for g in a.group:
        name, runs = g.split("=")
        G[name] = [correct(r) for r in runs.split(",")]
    res = {"groups": {g.split("=")[0]: g.split("=")[1].split(",") for g in a.group}, "accuracy": {}, "compare": {}}
    for name, rs in G.items():
        for bench in ("motionbench", "tvbench"):
            v = [np.mean([c for c, b, _ in r.values() if b == bench]) * 100 for r in rs]
            res["accuracy"][f"{name}/{bench}"] = {"mean": float(np.mean(v)), "per_run": [float(x) for x in v]}
            print(f"{name:10s} {bench:12s} {np.mean(v):5.2f}  runs " + " ".join(f"{x:.2f}" for x in v))
    for cmp_ in a.compare:
        A, B = cmp_.split(":")
        qs = sorted(set.intersection(*[set(r) for r in G[A] + G[B]]))
        meta = {q: G[A][0][q][1:] for q in qs}
        mA = {q: np.mean([r[q][0] for r in G[A]]) for q in qs}
        mB = {q: np.mean([r[q][0] for r in G[B]]) for q in qs}
        out = {}
        cells = [("motionbench", None), ("tvbench", None)] + sorted({(b, s) for b, s in meta.values()})
        for bench, sub in cells:
            sel = [q for q in qs if meta[q][0] == bench and (sub is None or meta[q][1] == sub)]
            if not sel:
                continue
            p, ci = boot(np.array([mA[q] - mB[q] for q in sel]))
            key = f"{bench}/{sub or 'ALL'}"
            out[key] = {"n": len(sel), "diff": p, "ci": ci}
        res["compare"][cmp_] = out
        print(f"--- {A} - {B}")
        for k, v in out.items():
            print(f"  {k:45s} n={v['n']:5d} {v['diff']:+6.2f} [{v['ci'][0]:+6.2f}, {v['ci'][1]:+6.2f}]")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
