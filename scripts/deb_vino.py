"""Stage 26 side check: does TSI's Vinoground-Text gain over LM-only survive option-order debiasing?
deb score = log-softmax(original option order) + log-softmax(reversed option order, mapped back); both passes
come from eval_bench (s_orig in outputs/eval/<run>, s_optrev in outputs/eval/<run>_optrev).
Reports item accuracy and pair score (both items of a caption pair right), original and debiased, and the
TSI - LM difference (mean over runs of each group) with a pair-cluster bootstrap.
usage: deb_vino.py --tsi tsn_s1,tsn_s2,tsn_s3 --lm lm,lm_s2 --out outputs/judge/stage26_deb.json"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vtc.analysis import lsm
E = "outputs/eval"


def load(run):
    f = lambda d: {r["qid"]: r for r in map(json.loads, open(f"{E}/{d}/vinoground_f8.jsonl", encoding="utf-8")) if r["sub"] == "text"}
    o, p = f(run), f(run + "_optrev")
    assert set(o) == set(p), f"{run}: item sets differ ({len(o)} vs {len(p)})"
    out = {}
    for q in sorted(o):
        a, b = lsm(o[q]["s_orig"]), lsm(p[q]["s_optrev"])
        out[q] = (o[q]["pair"], int(np.argmax(a)) == o[q]["gold"], int(np.argmax(a + b)) == o[q]["gold"], int(np.argmax(a)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsi", default="tsn_s1,tsn_s2,tsn_s3")
    ap.add_argument("--lm", default="lm,lm_s2")
    ap.add_argument("--out", default="outputs/judge/stage26_deb.json")
    a = ap.parse_args()
    G = {"tsi": a.tsi.split(","), "lm": a.lm.split(",")}
    R = {r: load(r) for g in G.values() for r in g}
    R["base"] = load("base")
    qs = sorted(R["base"])
    pid = np.array([R["base"][q][0] for q in qs]); P = sorted(set(pid)); pos = {p: i for i, p in enumerate(P)}
    res = {"runs": {}}
    M = {}                 # run -> (pairs, 4): item orig, item deb, pair orig, pair deb
    for r, x in R.items():
        c = np.zeros((len(P), 4)); n = np.zeros(len(P)); both = np.ones((len(P), 2))
        for q in qs:
            p, o, d, _ = x[q]; i = pos[p]
            c[i, 0] += o; c[i, 1] += d; n[i] += 1; both[i, 0] *= o; both[i, 1] *= d
        c[:, 0] /= n; c[:, 1] /= n; c[:, 2:] = both
        M[r] = c
        res["runs"][r] = dict(zip(("item_orig", "item_deb", "pair_orig", "pair_deb"), (100 * c.mean(0)).round(2).tolist()),
                              choose_B=100 * float(np.mean([x[q][3] == 1 for q in qs])))
        print(f"{r:8s}", res["runs"][r])
    D = np.mean([M[r] for r in G["tsi"]], 0) - np.mean([M[r] for r in G["lm"]], 0)
    idx = np.random.default_rng(0).integers(0, len(P), size=(2000, len(P)))
    b = 100 * D[idx].mean(1)
    res["tsi_minus_lm"] = {}
    for j, k in enumerate(("item_orig", "item_deb", "pair_orig", "pair_deb")):
        res["tsi_minus_lm"][k] = [100 * float(D[:, j].mean()), float(np.percentile(b[:, j], 2.5)), float(np.percentile(b[:, j], 97.5))]
        print(f"TSI - LM {k:10s} {res['tsi_minus_lm'][k][0]:+.2f} [{res['tsi_minus_lm'][k][1]:+.2f}, {res['tsi_minus_lm'][k][2]:+.2f}]")
    res["H26b_pass"] = res["tsi_minus_lm"]["item_deb"][1] > 0
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print("H26b", res["H26b_pass"], "wrote", a.out)


if __name__ == "__main__":
    main()
