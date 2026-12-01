"""Stage 17 judgment (pre-registered in docs/01_log.md, part 1 2026-12-01 13:10 and part 2; written before any
stage-17 result). B = A + real footage + TSI, A = ORDO re-implementation, base = untrained model, all at F frames.

Pooled over seeds = mean of the per-seed paired differences on the same items; 95% CI from a bootstrap that
resamples items (stratified by benchmark for the four-benchmark mean) jointly in every seed.
  W1  four-benchmark mean (TOMATO, TempCompass MC, MotionBench dev, TVBench) B - A: CI lower > 0, every seed > 0
  W2  MotionBench B - A: CI lower > 0; and pooled B - base >= 0
  W3  TOMATO B - A >= -2
  guard  NExT-QA dev B - base >= -1; time-even stay (sigma v2, TOMATO/TempCompass/Vinoground) B - base >= -3
Borderline rule (2026-11-30): a point-threshold criterion (W3, guards) that misses while its CI contains the
threshold is reported as "borderline" for the user's decision; the literal outcome is reported as well.
Descriptive: A - base (does A reproduce ORDO's pattern), held-out curriculum accuracy, TOMATO by source and
dimension, MotionBench by category, TVBench by task.
usage: judge_stage17.py --pair ordoB_s1:ordoA_s1 --pair ... --base base16 --frames 16 --out outputs/judge/stage17.json"""
import argparse, json, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vtc.analysis import load_run, load_sigma, predict
from judge_comp import item_hits, EVAL

NB = 2000
BENCH4 = [("tomato", lambda r: True), ("tempcompass_mc", lambda r: r["sub"] == "mc"),
          ("motionbench", lambda r: True), ("tvbench", lambda r: True)]
ALL_BENCHES = ("tomato", "tempcompass", "vinoground", "motionbench", "tvbench", "nextqa_dev", "ordoA_heldout", "ordoR_heldout")


def correct(recs, bench, filt=lambda r: True):
    b = "tempcompass" if bench.startswith("tempcompass") else bench
    return {r["qid"]: float(r["p"] == r["gold"]) for r in recs if r["bench"] == b and filt(r)}


def paired(TT, BB, bench, filt=lambda r: True):
    """(qids, D[seed, item]) for treatment runs TT and baseline runs BB (same length; a single baseline run
    may be repeated)."""
    cs = [(correct(t, bench, filt), correct(b, bench, filt)) for t, b in zip(TT, BB)]
    q = sorted(set.intersection(*[set(ct) & set(cb) for ct, cb in cs])) if cs else []
    return q, np.array([[ct[k] - cb[k] for k in q] for ct, cb in cs])


def boot(D, seed=0):
    d = D.mean(0)
    if len(d) == 0:
        return None, [None, None]
    idx = np.random.default_rng(seed).integers(0, len(d), size=(NB, len(d)))
    b = 100 * d[idx].mean(1)
    return float(100 * d.mean()), [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def boot_mean4(Ds, seed=0):
    """Ds: list of D matrices (one per benchmark). Mean of the benchmark means; stratified item bootstrap."""
    rng = np.random.default_rng(seed)
    point = float(np.mean([100 * D.mean() for D in Ds]))
    bs = np.zeros(NB)
    for D in Ds:
        d = D.mean(0)
        bs += 100 * d[rng.integers(0, len(d), size=(NB, len(d)))].mean(1)
    bs /= len(Ds)
    return point, [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def summary(TT, BB, label):
    """per-benchmark and grouped pooled differences (descriptive)."""
    out = {}
    for name, f in BENCH4 + [("nextqa_dev", lambda r: True), ("ordoA_heldout", lambda r: True), ("ordoR_heldout", lambda r: True)]:
        q, D = paired(TT, BB, name, f)
        if q:
            p, ci = boot(D)
            out[name] = {"n": len(q), "diff": p, "ci": ci, "per_seed": [float(100 * d.mean()) for d in D]}
    groups = {"tomato_source": ("tomato", "demo"), "tomato_dim": ("tomato", "dim"),
              "motionbench_cat": ("motionbench", "sub"), "tvbench_task": ("tvbench", "sub")}
    for gname, (bench, field) in groups.items():
        vals = sorted({r.get(field) for r in TT[0] if r["bench"] == bench})
        for v in vals:
            q, D = paired(TT, BB, bench, lambda r, v=v, field=field: r.get(field) == v)
            if q:
                p, ci = boot(D)
                out[f"{gname}/{v}"] = {"n": len(q), "diff": p, "ci": ci}
    print(f"--- {label}")
    for k, v in out.items():
        print(f"  {k:42s} n={v['n']:5d} {v['diff']:+6.2f} [{v['ci'][0]:+6.2f}, {v['ci'][1]:+6.2f}]")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", action="append", default=[], help="B_run:A_run, once per seed")
    ap.add_argument("--base", required=True)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    load = lambda run: predict(load_run(os.path.join(EVAL, run), frames=a.frames, benches=ALL_BENCHES))
    Bs, As = [], []
    for pr in a.pair:
        b, a_ = pr.split(":")
        Bs.append(load(b)); As.append(load(a_))
        assert Bs[-1] and As[-1], f"missing eval output for {pr}"
    base = load(a.base)
    Base = [base] * len(Bs)
    res = {"pairs": a.pair, "base": a.base, "frames": a.frames}

    # W1, W2, W3 (B - A)
    Ds, per4 = [], []
    for name, f in BENCH4:
        q, D = paired(Bs, As, name, f)
        assert q, f"no items for {name}"
        Ds.append(D)
    p4, ci4 = boot_mean4(Ds)
    seeds4 = [float(np.mean([100 * D[s].mean() for D in Ds])) for s in range(len(Bs))]
    W1 = ci4[0] > 0 and all(x > 0 for x in seeds4)
    mb = boot(Ds[2]); mb_base = boot(paired(Bs, Base, "motionbench")[1])
    W2 = mb[1][0] > 0 and mb_base[0] >= 0
    to = boot(Ds[0])
    W3 = to[0] >= -2
    # guards (B - base)
    dev = boot(paired(Bs, Base, "nextqa_dev")[1])
    sig = load_sigma("outputs/sigma/rules_v2.jsonl")
    hb = item_hits(base, sig)
    HB = [item_hits(r, sig) for r in Bs]
    q = sorted(set(hb).intersection(*[set(h) for h in HB]))
    q = [x for x in q if hb[x][0] == "even"]
    De = np.array([[float(h[x][1]) - float(hb[x][1]) for x in q] for h in HB])
    ev = boot(De)
    g_dev = dev[0] is None or dev[0] >= -1
    g_ev = ev[0] >= -3
    border = lambda pt, ci, thr: (pt < thr) and ci[0] <= thr <= ci[1]
    res["criteria"] = {
        "W1_mean4": {"diff": p4, "ci": ci4, "per_seed": seeds4, "pass": W1},
        "W2_motionbench": {"diff": mb[0], "ci": mb[1], "B_minus_base": mb_base[0], "B_minus_base_ci": mb_base[1], "pass": W2},
        "W3_tomato": {"diff": to[0], "ci": to[1], "pass": W3, "borderline": border(to[0], to[1], -2)},
        "guard_dev": {"diff": dev[0], "ci": dev[1], "pass": g_dev, "borderline": dev[0] is not None and border(dev[0], dev[1], -1)},
        "guard_even_stay": {"n": len(q), "diff": ev[0], "ci": ev[1], "pass": g_ev, "borderline": border(ev[0], ev[1], -3)},
    }
    res["pass_literal"] = bool(W1 and W2 and W3 and g_dev and g_ev)
    for k, v in res["criteria"].items():
        print(f"{k:18s} {v['diff']:+6.2f} [{v['ci'][0]:+6.2f}, {v['ci'][1]:+6.2f}]  pass={v['pass']}" + (f"  borderline={v['borderline']}" if v.get("borderline") else "")
              + (f"  per_seed={['%+.2f' % x for x in v['per_seed']]}" if "per_seed" in v else ""))
    print("PASS (literal):", res["pass_literal"])
    res["B_minus_A"] = summary(Bs, As, "B - A")
    res["A_minus_base"] = summary(As, Base, "A - base (reproduction check)")
    res["B_minus_base"] = summary(Bs, Base, "B - base")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("SAVED", a.out)


if __name__ == "__main__":
    main()
