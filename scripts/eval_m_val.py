"""Stage 30 validation set: M questions on videos that no run trained on (nextqa_dev videos).
Every video has both directions of one camera family (make_cam_motion.py --pool dev). Each clip gets four questions:
yes/no about its own and the reversed direction, and the A/B question in both option orders (train.py cam_qa wording).
  eval_m_val.py eval  --name cam_s1 [--adapter dir]   -> outputs/mval/<name>.jsonl
  eval_m_val.py judge --ref cam_s1 --runs tun_a,tun_b --out outputs/judge/stage30_tune.json
judge: accuracy of each run minus --ref (video-cluster bootstrap); NExT-QA dev guard from outputs/eval/<run>_dev.
Adopt a change iff M-val diff >= +2, its CI lower bound > 0 and the dev diff >= -1."""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
META, DIR = "outputs/tsi/cam_motion_dev.jsonl", "outputs/mval"
YN, MC = [["yes", "Yes"], ["no", "No"]], [["A"], ["B"]]


def questions(var):
    from train import cam_qa
    out = []
    for fmt, r_fmt in (("yn", 0.0), ("mc", 0.9)):
        for r_side in (0.0, 0.9):
            q, ans = cam_qa(var, r_fmt, r_side)
            out.append((fmt, q, YN if fmt == "yn" else MC, ["yes", "no"].index(ans) if fmt == "yn" else "AB".index(ans)))
    return out


def evaluate(a):
    from tsdq import load_model
    from vtc.core import load_feats, MODEL_TAG
    os.makedirs(DIR, exist_ok=True)
    path = f"{DIR}/{a.name}.jsonl"
    meta = [json.loads(l) for l in open(META, encoding="utf-8")][: a.limit or None]
    m = load_model(a.adapter); t0 = time.time()
    with open(path, "w", encoding="utf-8") as fo:
        for k, x in enumerate(meta):
            for var in x["variants"]:
                enc = load_feats(MODEL_TAG, "nextqa_cam", f"{x['vid']}__{var}", 8)
                qs = questions(var)
                sc, _ = m.score_options(enc, [q[1] for q in qs], [q[2] for q in qs], max_batch=4)
                fo.write(json.dumps({"vid": x["vid"], "family": x["family"], "var": var, "q": [[q[0], q[3], s] for q, s in zip(qs, sc)]}) + "\n")
            if k % 50 == 0:
                fo.flush(); print(f"{a.name} {k}/{len(meta)} {(time.time() - t0) / 60:.1f} min", flush=True)
    r = load(a.name)
    print("DONE", a.name, {g: round(100 * float(np.mean(v)), 1) for g, v in cells(r).items()}, flush=True)


def load(name):
    return [json.loads(l) for l in open(f"{DIR}/{name}.jsonl", encoding="utf-8")]


def cells(rows):
    out = {}
    for x in rows:
        for fmt, g, s in x["q"]:
            ok = float(int(np.argmax(s)) == g)
            for key in ("all", fmt, x["family"]):
                out.setdefault(key, []).append(ok)
    return out


def by_video(rows):
    out = {}
    for x in rows:
        out.setdefault(x["vid"], []).extend(float(int(np.argmax(s)) == g) for _, g, s in x["q"])
    return {v: float(np.mean(o)) for v, o in out.items()}


def judge(a):
    from vtc.analysis import load_run, predict
    dev = lambda n: {r["qid"]: float(r["p"] == r["gold"]) for r in predict(load_run(f"outputs/eval/{n}_dev", benches=("nextqa_dev",)))}
    ref, rd = by_video(load(a.ref)), dev(a.ref)
    res = {"ref": a.ref, "ref_cells": {k: 100 * float(np.mean(v)) for k, v in cells(load(a.ref)).items()}, "runs": {}, "adopt": []}
    print(a.ref, {k: round(v, 1) for k, v in res["ref_cells"].items()})
    vids = sorted(ref); idx = np.random.default_rng(0).integers(0, len(vids), size=(2000, len(vids)))
    for n in a.runs.split(","):
        x, d = by_video(load(n)), dev(n)
        assert sorted(x) == vids and set(d) == set(rd), n
        diff = 100 * np.array([x[v] - ref[v] for v in vids])
        ci = np.percentile(diff[idx].mean(1), [2.5, 97.5]); dd = 100 * float(np.mean([d[q] - rd[q] for q in rd]))
        ok = bool(diff.mean() >= 2 and ci[0] > 0 and dd >= -1)
        res["runs"][n] = {"cells": {k: 100 * float(np.mean(v)) for k, v in cells(load(n)).items()}, "diff": float(diff.mean()), "ci": ci.tolist(), "dev_diff": dd, "adopt": ok}
        res["adopt"] += [n] * ok
        print(f"{n:16s} M-val {100 * np.mean(list(x.values())):.1f}  diff {diff.mean():+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]  dev {dd:+.2f}  adopt {ok}")
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print("adopt:", res["adopt"], "| wrote", a.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval", "judge"])
    ap.add_argument("--name"); ap.add_argument("--adapter", default=None); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ref", default="cam_s1"); ap.add_argument("--runs", default=""); ap.add_argument("--out", default="outputs/judge/stage30_tune.json")
    a = ap.parse_args()
    evaluate(a) if a.cmd == "eval" else judge(a)


if __name__ == "__main__":
    main()
