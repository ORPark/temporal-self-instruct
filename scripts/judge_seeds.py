"""Stage 15 judgment over several training seeds (pre-registered 2026-11-29, before any stage-15 result).

For --pair TREAT:BASE given once per seed (same-seed baseline), reports per seed and pooled over seeds:
  - macro (7 headline metrics): pooled = mean over seeds of the paired differences; CI from a joint
    bootstrap that resamples the same units (items; Vinoground pairs) in every seed (vtc.analysis units).
  - time-odd moved-point hit (v2 sigma rules; judge_comp.item_hits field 3) on all odd items and on the
    pre-registered subgroups: motion family (TempCompass direction + speed, all TOMATO dims), event family
    (TempCompass order + attribute_change + action, Vinoground text), camera items (odd items whose question
    mentions the camera, panning or zooming) and the rest of the motion family (object items).
  - odd sigma response (v2) and time-even stay rate.
--dev TREAT:BASE once per seed (runs trained with --exclude_dev 1, so nextqa_dev is clean for every seed).
Criteria (stage 15):
  use  : pooled moved hit (all odd) CI lower bound > 0 and every seed's difference > 0;
  perf : pooled macro CI lower bound > 0 and every seed's difference > 0;
  guard: pooled even stay >= -3, pooled dev >= -1; a use-pass also needs pooled macro >= -0.5.
usage: judge_seeds.py --pair cam_s1:tsn_s1 --pair cam_s2:tsn_s2 --pair cam_s3:tsn_s3
                      --dev cam_s1_dev:tsn_s1_dev ... --out outputs/judge/stage15_cam.json"""
import argparse, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vtc.analysis import load_run, load_sigma, predict, HEAD, _units
from vtc import benchmarks as BM
from judge_comp import item_hits, EVAL

MOTION_FAM = {("tempcompass", "direction"), ("tempcompass", "speed"), ("tomato", "direction"), ("tomato", "rotation"),
              ("tomato", "velocity&frequency"), ("tomato", "shape&trend"), ("tomato", "visual cues")}
EVENT_FAM = {("tempcompass", "order"), ("tempcompass", "attribute_change"), ("tempcompass", "action"), ("vinoground", None)}
CAM_RE = re.compile(r"\bcamera\b|\bpann?(ing|ed|s)?\b|\bzoom", re.I)
NB = 2000


def boot_mean(D, n=NB, seed=0):
    """D: (seeds, items) paired differences on the same items -> pooled mean and joint-bootstrap CI."""
    d = D.mean(0)
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n, len(d)))
    b = 100 * d[idx].mean(1)
    return float(100 * d.mean()), [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def macro_mats(rA, rB):
    A = {r["qid"]: r for r in rA}; B = {r["qid"]: r for r in rB}
    common = sorted((A[q] for q in A if q in B), key=lambda r: r["qid"])
    units = _units(common)
    M = {m: i for i, m in enumerate(HEAD)}
    keys = sorted(units, key=str)
    D, Wt = np.zeros((len(keys), len(HEAD))), np.zeros((len(keys), len(HEAD)))
    for u, k in enumerate(keys):
        rs = units[k]
        if k[0] == "vino":
            p = k[1]
            ca, cb = ({r["qid"]: R[r["qid"]]["p"] == r["gold"] for r in rs} for R in (A, B))
            for c, sgn in ((ca, -1), (cb, 1)):
                t = bool(c.get(f"t{p}_pos") and c.get(f"t{p}_neg")); v = bool(c.get(f"v{p}_pos") and c.get(f"v{p}_neg"))
                D[u, M["vinoground/text"]] += sgn * t; D[u, M["vinoground/video"]] += sgn * v; D[u, M["vinoground/group"]] += sgn * (t and v)
            for mm in ("vinoground/text", "vinoground/video", "vinoground/group"):
                Wt[u, M[mm]] = 1
        else:
            r = rs[0]; j = M[f"{r['bench']}/{r['sub']}"]
            D[u, j] = float(B[r["qid"]]["p"] == r["gold"]) - float(A[r["qid"]]["p"] == r["gold"]); Wt[u, j] = 1
    return keys, D, Wt


def pooled_macro(mats, n=NB, seed=0):
    keys0 = mats[0][0]
    assert all(m[0] == keys0 for m in mats), "seeds must share the same item set"
    D = np.mean([m[1] for m in mats], 0); Wt = mats[0][2]
    point = 100 * D.sum(0) / Wt.sum(0)
    rng = np.random.default_rng(seed); U = len(keys0); out = []
    for b0 in range(0, n, 250):
        cnt = rng.multinomial(U, np.full(U, 1.0 / U), size=min(250, n - b0)).astype(np.float64)
        out.append(100 * (cnt @ D) / (cnt @ Wt))
    mac = np.concatenate(out, 0).mean(1)
    return float(point.mean()), [float(np.percentile(mac, 2.5)), float(np.percentile(mac, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", action="append", default=[])
    ap.add_argument("--dev", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--sigma", default="outputs/sigma/rules_v2.jsonl", help="v2 = frozen rule of every pre-registered judgment; v3 = post hoc sensitivity")
    a = ap.parse_args()
    sig = load_sigma(a.sigma)
    qtext = {it["qid"]: it["question"] for f in (BM.tempcompass, BM.vinoground, BM.tomato) for it in f()}
    groups = {"odd_all": lambda key, q: True,
              "motion_family": lambda key, q: key in MOTION_FAM,
              "event_family": lambda key, q: key in EVENT_FAM or key[0] == "vinoground",
              "camera_items": lambda key, q: bool(CAM_RE.search(qtext.get(q, ""))),
              "object_motion_items": lambda key, q: key in MOTION_FAM and not CAM_RE.search(qtext.get(q, ""))}
    per, mats, H = [], [], []
    for pr in a.pair:
        t, b = pr.split(":")
        rT, rB = predict(load_run(os.path.join(EVAL, t))), predict(load_run(os.path.join(EVAL, b)))
        assert rT and rB, f"missing eval output for {pr}"
        mats.append(macro_mats(rB, rT))
        hT, hB = item_hits(rT, sig), item_hits(rB, sig)
        H.append((hT, hB))
        k, D, Wt = mats[-1]
        mac = 100 * D.sum(0) / Wt.sum(0)
        per.append({"pair": pr, "macro": float(mac.mean()), "by_metric": {m: float(x) for m, x in zip(HEAD, mac)}})
    common = sorted(set.intersection(*[set(hT) & set(hB) for hT, hB in H]))
    res = {"pairs": a.pair, "per_seed": per, "pooled": {}}
    mp, mci = pooled_macro(mats)
    res["pooled"]["macro"] = {"diff": mp, "ci": mci, "per_seed": [p["macro"] for p in per]}
    print(f"macro: pooled {mp:+.2f} [{mci[0]:+.2f}, {mci[1]:+.2f}]  per seed " + " ".join(f"{p['macro']:+.2f}" for p in per))
    for kind, field, name in (("odd", 3, "moved"), ("odd", 1, "sigma"), ("even", 1, "even_stay")):
        for g, f in groups.items():
            if kind == "even" and g != "odd_all":
                continue
            q = [x for x in common if H[0][1][x][0] == kind and f(H[0][1][x][2], x)]
            if not q:
                continue
            D = np.array([[float(hT[x][field]) - float(hB[x][field]) for x in q] for hT, hB in H])
            base = np.array([[float(hB[x][field]) for x in q] for _, hB in H]).mean() * 100
            p, ci = boot_mean(D)
            ps = [float(100 * d.mean()) for d in D]
            key = f"{name}_{g}" if kind == "odd" else "even_stay"
            res["pooled"][key] = {"n": len(q), "base": float(base), "diff": p, "ci": ci, "per_seed": ps}
            print(f"{key:28s} n={len(q):4d} base {base:5.1f}  pooled {p:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]  per seed " + " ".join(f"{x:+.2f}" for x in ps))
    devs = []
    for pr in a.dev:
        t, b = pr.split(":")
        A = {r["qid"]: r for r in predict(load_run(os.path.join(EVAL, b), benches=("nextqa_dev",)))}
        B = {r["qid"]: r for r in predict(load_run(os.path.join(EVAL, t), benches=("nextqa_dev",)))}
        q = sorted(k for k in A if k in B)
        devs.append((q, np.array([float(B[k]["p"] == B[k]["gold"]) - float(A[k]["p"] == A[k]["gold"]) for k in q])))
    if devs:
        assert all(d[0] == devs[0][0] for d in devs)
        p, ci = boot_mean(np.stack([d[1] for d in devs]))
        res["pooled"]["dev"] = {"n": len(devs[0][0]), "diff": p, "ci": ci, "per_seed": [float(100 * d[1].mean()) for d in devs]}
        print(f"dev: pooled {p:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] per seed " + " ".join(f"{100 * d[1].mean():+.2f}" for d in devs))
    P = res["pooled"]; mv = P["moved_odd_all"]
    use = mv["ci"][0] > 0 and all(x > 0 for x in mv["per_seed"])
    perf = P["macro"]["ci"][0] > 0 and all(x > 0 for x in P["macro"]["per_seed"])
    guard = P["even_stay"]["diff"] >= -3 and ("dev" not in P or P["dev"]["diff"] >= -1)
    res["criteria"] = {"use": use, "perf": perf, "guard": guard, "use_macro_ge_-0.5": P["macro"]["diff"] >= -0.5,
                       "pass": bool(guard and (perf or (use and P["macro"]["diff"] >= -0.5))), "n_seeds": len(a.pair),
                       "dev_present": "dev" in P}
    print("criteria:", res["criteria"])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
