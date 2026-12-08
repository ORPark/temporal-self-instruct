"""Stage 32: is the order of events already in the answer scores, and is it overruled by the order-free part?

For a time-odd item (sigma v2, sigma(gold) != gold): m(x) = s(gold|x) - s(sigma(gold)|x).
  o = (m(v) - m(Rv)) / 2   order part: changes sign under reversal
  e = (m(v) + m(Rv)) / 2   order-free part: the same for both directions (answer bias, appearance)
  gold beats sigma(gold) on v AND loses to it on Rv  <=>  o > |e|
K = share with o > 0 (chance 50, not affected by answer bias);  U = share with o > |e|.
gap = (2K - 100) - U : guess-corrected "reads the order the right way" minus "the order decides the answer".
Splits of the items: wrong way (o <= 0), overruled (0 < o <= |e|), used (o > |e|).
H32a (base): gap >= +15 and CI lower > 0.   H32b (--pair TREAT:BASE): dU CI lower > 0 and d(gap) CI upper < 0.
Types as in judge_transfer (event is judged; object and camera are descriptive). Item bootstrap, same items in every seed.
usage: judge_use.py --base 9b/base --treat 9b/tsn_s1,9b/tsn_s2,9b/tsn_s3 --ctrl 9b/lm_s1,9b/lm_s2,9b/lm_s3 [--more 9b/cam_s1,...] --out x.json"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vtc.analysis import load_run, load_sigma
from vtc import benchmarks as BM
from judge_comp import EVAL
from judge_seeds import MOTION_FAM, EVENT_FAM, CAM_RE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--treat", default="")
    ap.add_argument("--ctrl", default="")
    ap.add_argument("--more", default="")
    ap.add_argument("--sigma", default="outputs/sigma/rules_v2.jsonl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    qtext = {it["qid"]: it["question"] for f in (BM.tempcompass, BM.vinoground, BM.tomato) for it in f()}
    cam = lambda q: bool(CAM_RE.search(qtext.get(q, "")))
    types = {"event": lambda k, q: (k in EVENT_FAM or k[0] == "vinoground") and not cam(q),
             "object": lambda k, q: k in MOTION_FAM and not cam(q), "camera": lambda k, q: cam(q)}
    sig = load_sigma(a.sigma)
    G = {g: [{r["qid"]: r for r in load_run(os.path.join(EVAL, n))} for n in v.split(",")] for g, v in
         (("base", a.base), ("ctrl", a.ctrl), ("treat", a.treat), ("more", a.more)) if v}
    assert all(x for g in G for x in G[g]), "missing eval output"

    def ok(q, r):
        s = sig.get(q)
        return bool(s and s.get("valid", True) and s["sigma"] is not None and len(s["sigma"]) == len(r["s_orig"]) and s["sigma"][r["gold"]] != r["gold"]
                    and not (r["bench"] == "vinoground" and r["sub"] == "video") and all(q in x and "s_rev" in x[q] for g in G for x in G[g]))

    def oe(r):
        g = r["gold"]; h = sig[r["qid"]]["sigma"][g]
        f, v = r["s_orig"][g] - r["s_orig"][h], r["s_rev"][g] - r["s_rev"][h]
        return (f - v) / 2, (f + v) / 2
    B0 = G["base"][0]
    qs = sorted(q for q, r in B0.items() if ok(q, r))
    res = {"args": vars(a)}
    for t, f in types.items():
        Q = [q for q in qs if f((B0[q]["bench"], B0[q].get("dim")), q)]
        idx = np.random.default_rng(0).integers(0, len(Q), size=(2000, len(Q)))

        def stat(x):
            b = 100 * x[idx].mean(1)
            return float(100 * x.mean()), [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
        out = {"n": len(Q)}; P = {}
        print(f"== {t} n={len(Q)}")
        for g in G:
            X = np.array([[oe(x[q]) for q in Q] for x in G[g]]); o, e = X[..., 0], abs(X[..., 1])
            K, U = (o > 0).astype(float), (o > e).astype(float); P[g] = K.mean(0), U.mean(0)
            r = {"K": stat(K.mean(0)), "U": stat(U.mean(0)), "gap": stat((2 * K - 1 - U).mean(0)), "wrong": float(100 * (o <= 0).mean()),
                 "overruled": float(100 * ((o > 0) & (o <= e)).mean()), "med_o": float(np.median(o)), "med_abs_e": float(np.median(e)),
                 "K_per_seed": (100 * K.mean(1)).tolist(), "U_per_seed": (100 * U.mean(1)).tolist()}
            out[g] = r
            print(f"  {g:5s} K {r['K'][0]:5.1f} [{r['K'][1][0]:.1f}, {r['K'][1][1]:.1f}]  wrong {r['wrong']:5.1f} | overruled {r['overruled']:5.1f} | used {r['U'][0]:5.1f}  gap {r['gap'][0]:+.1f} [{r['gap'][1][0]:+.1f}, {r['gap'][1][1]:+.1f}]  med o {r['med_o']:+.3f} |e| {r['med_abs_e']:.3f}")
        for A in ("treat", "more"):
            if A in P and "ctrl" in P:
                dK, dU = P[A][0] - P["ctrl"][0], P[A][1] - P["ctrl"][1]
                d = {"dK": stat(dK), "dU": stat(dU), "dgap": stat(2 * dK - dU)}
                out[A + "-ctrl"] = d
                print(f"  {A}-ctrl " + "  ".join(f"{k} {v[0]:+.2f} [{v[1][0]:+.2f}, {v[1][1]:+.2f}]" for k, v in d.items()))
        res[t] = out
    ev = res["event"]
    res["H32a"] = bool(ev["base"]["gap"][0] >= 15 and ev["base"]["gap"][1][0] > 0)
    if "treat-ctrl" in ev:
        d = ev["treat-ctrl"]; res["H32b"] = bool(d["dU"][1][0] > 0 and d["dgap"][1][1] < 0)
    print("H32a", res["H32a"], "| H32b", res.get("H32b"))
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
