"""Stage 27 (TSI-W) side judgment on Vinoground text: is the letter bias smaller, and is the order skill the same?
Per run: B rate (original option order), item accuracy, option-debiased item accuracy and pair scores (deb_vino.load).
TREAT - BASE (mean over seeds), pair-cluster bootstrap:
  H27b  |B rate - gold B rate| of TREAT is smaller than BASE: CI of the B-rate difference < 0 and every seed < 0
  H27c  (interpretation) debiased item accuracy difference: CI lower bound > 0 -> order skill also rose; else bias only
usage: judge_wording.py --pair tsw_s1:tsn_s1 --pair tsw_s2:tsn_s2 --pair tsw_s3:tsn_s3 --out outputs/judge/stage27_wording.json"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deb_vino import load
KEYS = ("B_rate", "item_orig", "item_deb", "pair_orig", "pair_deb")


def mat(run):
    x = load(run); qs = sorted(x); pid = sorted({x[q][0] for q in qs}); pos = {p: i for i, p in enumerate(pid)}
    c = np.zeros((len(pid), 5)); n = np.zeros(len(pid)); both = np.ones((len(pid), 2))
    for q in qs:
        p, o, d, a = x[q]; i = pos[p]
        c[i, 0] += a == 1; c[i, 1] += o; c[i, 2] += d; n[i] += 1; both[i, 0] *= o; both[i, 1] *= d
    c[:, :3] /= n[:, None]; c[:, 3:] = both
    assert (n == 2).all()
    return 100 * c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res, D = {"runs": {}, "seeds": {}}, []
    for p in a.pair:
        t, b = p.split(":")
        A, B = mat(t), mat(b)
        for r, m in ((t, A), (b, B)):
            res["runs"][r] = dict(zip(KEYS, m.mean(0).round(2).tolist())); print(f"{r:8s}", res["runs"][r])
        res["seeds"][p] = dict(zip(KEYS, (A - B).mean(0).round(2).tolist()))
        D.append(A - B)
    d = np.mean(D, 0)
    bt = d[np.random.default_rng(0).integers(0, len(d), size=(2000, len(d)))].mean(1)
    res["pooled"] = {k: [float(d[:, j].mean()), float(np.percentile(bt[:, j], 2.5)), float(np.percentile(bt[:, j], 97.5))] for j, k in enumerate(KEYS)}
    for k, v in res["pooled"].items():
        print(f"pooled {k:10s} {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]  seeds {[s[k] for s in res['seeds'].values()]}")
    res["H27b_pass"] = bool(res["pooled"]["B_rate"][2] < 0 and all(s["B_rate"] < 0 for s in res["seeds"].values()))
    res["H27c_order_skill_up"] = bool(res["pooled"]["item_deb"][1] > 0)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print("H27b", res["H27b_pass"], "| H27c order skill up", res["H27c_order_skill_up"], "| wrote", a.out)


if __name__ == "__main__":
    main()
