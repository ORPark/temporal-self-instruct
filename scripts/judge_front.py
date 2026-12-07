"""Stage 28: selective answer change. Reversing the video must move the answer of time-odd items along sigma and must
not move the answer of time-even items.
  right = share of odd items whose answer moves to the sigma image (gold not sigma-fixed; Vinoground video excluded)
  wrong_even = share of even items whose answer changes
An inference tool (TAI) trades the two by its strength. --tool lists eval dirs from strength 0 (base) upwards; the
frontier right(wrong_even) is piecewise linear between them (below strength 0 it stays at the base value, which
favours the tool). For each trained run the score is right - frontier(at the run's own wrong_even).
CI: video-cluster bootstrap (1,000), everything recomputed in each draw; pooled = mean over seeds.
H28 pass: v3 pooled >= 5, v3 CI lower > 0, every seed > 0, and v2 CI lower > 0.
usage: judge_front.py --treat full_s1,full_s2,full_s3 --tool base,base_tai_b0.2,base_tai_b0.4,base_tai_b0.7 --out outputs/judge/stage28_full.json"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vtc.analysis import load_run, load_sigma
E, NB = "outputs/eval", 1000


def run(name):
    R = {r["qid"]: r for r in load_run(os.path.join(E, name)) if "s_rev" in r and not (r["bench"] == "vinoground" and r["sub"] == "video")}
    assert R, f"no orig+rev results in {name}"
    return R


def item_set(sig, R):
    out = []
    for q, r in sorted(R.items()):
        s = sig.get(q)
        if not s or not s.get("valid", True) or s["sigma"] is None or len(s["sigma"]) != len(r["s_orig"]):
            continue
        g = s["sigma"]; odd = g != list(range(len(g)))
        if odd and g[r["gold"]] == r["gold"]:
            continue
        out.append((q, odd, g, f"{r['store']}/{r['vid']}"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--treat", required=True)
    ap.add_argument("--tool", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    treat, tool = a.treat.split(","), a.tool.split(",")
    R = {n: run(n) for n in treat + tool}
    res = {"treat": treat, "tool": tool}
    for ver in ("v3", "v2"):
        its = item_set(load_sigma(f"outputs/sigma/rules_{ver}.jsonl"), R[tool[0]])
        odd = np.array([x[1] for x in its]); _, inv = np.unique([x[3] for x in its], return_inverse=True); U = inv.max() + 1
        W = np.vstack([np.ones(len(its)), np.random.default_rng(0).multinomial(U, np.full(U, 1 / U), size=NB).astype(float)[:, inv]])
        Wo, We = W * odd, W * ~odd

        def rates(n):
            c, m = np.zeros(len(its)), np.zeros(len(its))
            for i, (q, od, g, _) in enumerate(its):
                o, v = int(np.argmax(R[n][q]["s_orig"])), int(np.argmax(R[n][q]["s_rev"]))
                c[i] = o != v; m[i] = od and o != v and v == g[o]
            return 100 * (Wo @ m) / Wo.sum(1), 100 * (We @ c) / We.sum(1), 100 * (Wo @ c) / Wo.sum(1)

        T = [rates(n) for n in tool]
        Ri, Ce = np.stack([t[0] for t in T], 1), np.maximum.accumulate(np.stack([t[1] for t in T], 1), 1)
        out = {"n_odd": int(odd.sum()), "n_even": int((~odd).sum()), "tool": {}, "runs": {}}
        print(f"== {ver}: odd {odd.sum()}, even {(~odd).sum()}")
        for n, t in zip(tool, T):
            out["tool"][n] = {"right": t[0][0], "wrong_odd": t[2][0] - t[0][0], "wrong_even": t[1][0]}
            print(f"   {n:18s} right {t[0][0]:.1f}  wrong move {t[2][0] - t[0][0]:.1f}  even changed {t[1][0]:.1f}")
        D = []
        for n in treat:
            r, c, co = rates(n)
            f = np.array([np.interp(x, cc, y) for x, cc, y in zip(c, Ce, Ri)])
            D.append(r - f)
            out["runs"][n] = {"right": r[0], "wrong_odd": co[0] - r[0], "wrong_even": c[0], "tool_at_same": f[0], "diff": r[0] - f[0]}
            print(f"   {n:18s} right {r[0]:.1f}  wrong move {co[0] - r[0]:.1f}  even changed {c[0]:.1f}  | tool at same {f[0]:.1f}  diff {r[0] - f[0]:+.2f}")
        d = np.mean(D, 0)
        out["pooled"] = [float(d[0]), *map(float, np.percentile(d[1:], [2.5, 97.5]))]
        print("   pooled diff {:+.2f} [{:+.2f}, {:+.2f}]".format(*out["pooled"]))
        res[ver] = out
    p = res["v3"]["pooled"]
    res["H28_pass"] = bool(p[0] >= 5 and p[1] > 0 and all(x["diff"] > 0 for x in res["v3"]["runs"].values()) and res["v2"]["pooled"][1] > 0)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1, default=float)
    print("H28 pass:", res["H28_pass"], "| wrote", a.out)


if __name__ == "__main__":
    main()
