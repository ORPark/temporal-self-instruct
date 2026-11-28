"""Stage-4 judgment (unified paper, composition distillation): treatment vs same-seed baseline.

Per --pair TREAT:BASE (eval dirs under outputs/eval):
  - time-odd sigma response (single forward, analysis.equivariance definition) on all items and on the
    motion subset {TOMATO direction, TOMATO rotation, TempCompass direction}; paired item bootstrap CI.
  - time-even stay rate on the same subsets (to catch a model that just flips everything).
  - headline macro (orig decoding), paired bootstrap CI (Vinoground resampled by pair).
Per --dev TREAT:BASE: NExT-QA dev accuracy difference, paired item bootstrap CI. nextqa_dev is disjoint
from seed 1234's training videos only; for runs trained with another seed pass --dev_exclude_seeds <seed>.

Pre-registered criteria (office-ff, design doc section 7, stage 4), checked per pair on point estimates:
  motion sigma response >= BASE + 5pt ; macro >= BASE ; dev >= BASE - 1pt. Two seeds must both pass.
Sigma: v1 = outputs/sigma/rules.jsonl (frozen; TOMATO rotation all invalid, so the motion subset is
direction-only), v2 = rules_v2.jsonl (counter-clockwise spelling fixed; rotation included). v2 is the
one that matches the pre-registered motion subset; v1 is reported for continuity with earlier logs.

usage: judge_comp.py --pair comp:tsi_norev --pair comp_s2:tsi_norev_s2 --dev comp_dev:lm_dev
       [--out outputs/judge/stage4.json]"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vtc.analysis import load_run, load_sigma, predict, headline, paired_bootstrap

MOTION = {("tomato", "direction"), ("tomato", "rotation"), ("tempcompass", "direction")}
SIGMAS = {"v1": "outputs/sigma/rules.jsonl", "v2": "outputs/sigma/rules_v2.jsonl"}
EVAL = "outputs/eval"


def item_hits(recs, sig, pert="rev"):
    """qid -> (kind, hit, (bench, dim), moved_hit); same item set and rule as analysis.equivariance.
    moved_hit (odd items only): hit AND sigma moves the original answer (sigma[po] != po). An odd item can have
    sigma-fixed options (e.g. TOMATO 'clockwise then counter-clockwise' reads the same reversed); choosing one
    of them under both orig and rev is a hit without any use of order, so moved_hit is the order-use part."""
    out = {}
    for r in recs:
        s = sig.get(r["qid"])
        if not s or not s.get("valid", True) or s["sigma"] is None or f"s_{pert}" not in r:
            continue
        if r["bench"] == "vinoground" and r["sub"] == "video":
            continue
        n = len(r["s_orig"]); g = s["sigma"]
        if len(g) != n:
            continue
        po, pr = int(np.argmax(r["s_orig"])), int(np.argmax(r[f"s_{pert}"]))
        odd = g != list(range(n))
        hit = pr == g[po] if odd else pr == po
        out[r["qid"]] = ("odd" if odd else "even", hit, (r["bench"], r.get("dim")), bool(odd and hit and g[po] != po))
    return out


def paired_rate(hA, hB, kind, subset=None, n=2000, seed=0, field=1):
    """field 1 = hit, 3 = moved_hit."""
    q = [k for k in hA if k in hB and hA[k][0] == kind and (subset is None or hA[k][2] in subset)]
    if not q:
        return None
    a = np.array([hA[k][field] for k in q], float); b = np.array([hB[k][field] for k in q], float)
    d = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(q), size=(n, len(q)))
    boot = 100 * d[idx].mean(1)
    return {"n": len(q), "base": float(100 * a.mean()), "treat": float(100 * b.mean()), "diff": float(100 * d.mean()),
            "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


def train_videos(seeds, n_train=1200):
    """Videos in the first n_train training rows for each seed. nextqa_dev excludes only seed 1234's
    videos, so runs trained with another seed have seen part of dev (seed 2: 290 of 490 dev videos)."""
    if not seeds:
        return set()
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
    from train import load_nextqa
    return {v for sd in seeds for v, _, _ in load_nextqa(sd)[:n_train]}


def acc_diff(dA, dB, n=2000, seed=0, exclude=frozenset()):
    A = {r["qid"]: r for r in predict(load_run(dA, benches=("nextqa_dev",)))}
    B = {r["qid"]: r for r in predict(load_run(dB, benches=("nextqa_dev",)))}
    q = [k for k in A if k in B and A[k]["vid"] not in exclude]
    a = np.array([A[k]["p"] == A[k]["gold"] for k in q], float); b = np.array([B[k]["p"] == B[k]["gold"] for k in q], float)
    d = b - a
    idx = np.random.default_rng(seed).integers(0, len(q), size=(n, len(q)))
    boot = 100 * d[idx].mean(1)
    return {"n": len(q), "base": float(100 * a.mean()), "treat": float(100 * b.mean()), "diff": float(100 * d.mean()),
            "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


def fmt(x):
    return "n/a" if x is None else f"{x['base']:.1f} -> {x['treat']:.1f}  {x['diff']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]  (n={x['n']})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", action="append", default=[], help="TREAT:BASE eval dir names")
    ap.add_argument("--dev", action="append", default=[], help="TREAT:BASE NExT-QA dev eval dir names")
    ap.add_argument("--dev_exclude_seeds", default="", help="comma list of training seeds whose first 1200 training videos are dropped from dev (e.g. 2 for seed-2 runs)")
    ap.add_argument("--out", default="outputs/judge/stage4.json")
    a = ap.parse_args()
    sigs = {k: load_sigma(p) for k, p in SIGMAS.items()}
    res = {"pairs": {}, "dev": {}}
    for pr in a.pair:
        t, b = pr.split(":")
        dT, dB = os.path.join(EVAL, t), os.path.join(EVAL, b)
        rT, rB = load_run(dT), load_run(dB)
        if not rT or not rB:
            print(f"[{pr}] missing eval output ({'treat' if not rT else 'base'})"); continue
        hmac = paired_bootstrap(predict(rB), predict(rT))
        row = {"macro": {"base": headline(rB)["macro"], "treat": headline(rT)["macro"], "diff": hmac["macro"][0],
                         "ci": [hmac["macro"][1], hmac["macro"][2]]}}
        print(f"== {t} vs {b}")
        print(f"  macro            {row['macro']['base']:.2f} -> {row['macro']['treat']:.2f}  {row['macro']['diff']:+.2f} [{row['macro']['ci'][0]:+.2f}, {row['macro']['ci'][1]:+.2f}]")
        for v, sig in sigs.items():
            hT, hB = item_hits(rT, sig), item_hits(rB, sig)
            row[v] = {"odd_all": paired_rate(hB, hT, "odd"), "odd_motion": paired_rate(hB, hT, "odd", MOTION),
                      "odd_all_moved": paired_rate(hB, hT, "odd", field=3), "odd_motion_moved": paired_rate(hB, hT, "odd", MOTION, field=3),
                      "even_all": paired_rate(hB, hT, "even"), "even_motion": paired_rate(hB, hT, "even", MOTION),
                      "odd_by_dim": {f"{bb}/{dd}": paired_rate(hB, hT, "odd", {(bb, dd)}) for bb, dd in sorted(MOTION)}}
            print(f"  [{v}] odd all     {fmt(row[v]['odd_all'])}")
            print(f"  [{v}] odd all moved-point hit     {fmt(row[v]['odd_all_moved'])}")
            print(f"  [{v}] odd motion  {fmt(row[v]['odd_motion'])}")
            print(f"  [{v}] odd motion moved-point hit  {fmt(row[v]['odd_motion_moved'])}")
            for k, x in row[v]["odd_by_dim"].items():
                print(f"  [{v}]   {k:22s} {fmt(x)}")
            print(f"  [{v}] even all    {fmt(row[v]['even_all'])}")
        m = row["v2"]["odd_motion"]
        row["criteria"] = {"motion_sigma_ge_base_plus5_v2": bool(m and m["diff"] >= 5.0),
                           "motion_sigma_ge_base_plus5_v1": bool(row["v1"]["odd_motion"] and row["v1"]["odd_motion"]["diff"] >= 5.0),
                           "macro_ge_base": bool(row["macro"]["diff"] >= 0.0)}
        print(f"  criteria: {row['criteria']}")
        res["pairs"][pr] = row
    for pr in a.dev:
        t, b = pr.split(":")
        dT, dB = os.path.join(EVAL, t), os.path.join(EVAL, b)
        if not load_run(dT, benches=("nextqa_dev",)) or not load_run(dB, benches=("nextqa_dev",)):
            print(f"[dev {pr}] missing eval output"); continue
        excl = train_videos([int(z) for z in a.dev_exclude_seeds.split(",") if z.strip()])
        x = acc_diff(dB, dT, exclude=excl)
        x["excluded_train_seeds"] = a.dev_exclude_seeds
        x["criterion_ge_base_minus1"] = bool(x["diff"] >= -1.0)
        res["dev"][pr] = x
        print(f"== dev {t} vs {b}: {fmt(x)}  criterion(>= -1pt): {x['criterion_ge_base_minus1']}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
