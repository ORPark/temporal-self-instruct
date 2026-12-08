"""Stage 29: does practice on one question type move the answers of another type? (pre-registered before any M-only result)

Types (time-odd items of the frozen sigma rules; Vinoground video excluded as everywhere):
  event  : judge_seeds event family, questions that mention camera / panning / zooming removed
  object : judge_seeds motion family, the same camera questions removed
  camera : odd items whose question mentions camera / panning / zooming (the type M trains)
Per type, TREAT - BASE pooled over seeds (item bootstrap, the same items in every seed):
  moved : share of items whose answer moves to its sigma image under reversal
  acc   : plain accuracy on the normal video
H29a (event) and H29b (object), on the v2 rules: moved pooled >= +3, CI lower > 0, every seed > 0. v3 = sensitivity.
Guards (even stay, dev, macro) come from judge_seeds.py on the same pairs.
usage: judge_transfer.py --pair mon_s1:lmx_s1 --pair mon_s2:lmx_s2 --pair mon_s3:lmx_s3 --out outputs/judge/stage29_transfer.json"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vtc.analysis import load_run, load_sigma, predict
from vtc import benchmarks as BM
from judge_comp import item_hits, EVAL
from judge_seeds import MOTION_FAM, EVENT_FAM, CAM_RE, boot_mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    qtext = {it["qid"]: it["question"] for f in (BM.tempcompass, BM.vinoground, BM.tomato) for it in f()}
    cam = lambda q: bool(CAM_RE.search(qtext.get(q, "")))
    types = {"event": lambda k, q: (k in EVENT_FAM or k[0] == "vinoground") and not cam(q),
             "object": lambda k, q: k in MOTION_FAM and not cam(q),
             "camera": lambda k, q: cam(q)}
    runs = [[predict(load_run(os.path.join(EVAL, n))) for n in p.split(":")] for p in a.pair]
    assert all(r for pr in runs for r in pr), "missing eval output"
    acc = [[{r["qid"]: float(r["p"] == r["gold"]) for r in x} for x in pr] for pr in runs]
    res = {"pairs": a.pair}
    for ver in ("v2", "v3"):
        sig = load_sigma(f"outputs/sigma/rules_{ver}.jsonl")
        H = [[item_hits(x, sig) for x in pr] for pr in runs]
        common = sorted(set.intersection(*[set(h) for pr in H for h in pr]))
        ref = H[0][1]; res[ver] = {}
        print("== sigma", ver)
        for t, f in types.items():
            q = [x for x in common if ref[x][0] == "odd" and f(ref[x][2], x)]
            out = {"n": len(q)}
            for m, get in (("moved", lambda i, j, x: float(H[i][j][x][3])), ("acc", lambda i, j, x: acc[i][j][x])):
                T, B = (np.array([[get(i, j, x) for x in q] for i in range(len(runs))]) for j in (0, 1))
                d, ci = boot_mean(T - B); ps = [float(100 * v) for v in (T - B).mean(1)]
                out[m] = {"base": float(100 * B.mean()), "treat": float(100 * T.mean()), "diff": d, "ci": ci, "per_seed": ps}
                print(f"  {t:7s} {m:5s} n={len(q):4d}  {100 * B.mean():5.1f} -> {100 * T.mean():5.1f}  {d:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]  seeds " + " ".join(f"{v:+.2f}" for v in ps))
            res[ver][t] = out
    for h, t in (("H29a_event", "event"), ("H29b_object", "object")):
        m = res["v2"][t]["moved"]
        res[h] = bool(m["diff"] >= 3 and m["ci"][0] > 0 and all(v > 0 for v in m["per_seed"]))
        print(h, "pass:", res[h])
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
