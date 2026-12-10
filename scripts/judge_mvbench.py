"""Stage 33: does TSI+M hurt a broad benchmark? MVBench (19 tasks), TREAT vs CTRL paired by seed.
Headline = mean over tasks of task accuracy (MVBench convention). Item bootstrap inside each task (same draws for
every run), 2,000 draws, seed 0; seeds pooled as the mean of the per-seed paired differences.
H33  (no harm): pooled diff CI lower > -1.0.
H33b (gain)   : pooled diff CI lower > 0 and every seed > 0.
Descriptive: per task, the 8 tasks TVBench rebuilt as temporal tasks vs the other 11, values vs base.
usage: judge_mvbench.py --base base_mv --treat cam_s1_mv,cam_s2_mv,cam_s3_mv --ctrl lmx_s1_mv,lmx_s2_mv,lmx_s3_mv --out x.json"""
import argparse, json, os
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TEMPORAL8 = ["action_antonym", "action_count", "action_localization", "action_sequence", "moving_direction",
             "object_shuffle", "scene_transition", "unexpected_action"]


def load(name):
    p = os.path.join(ROOT, "outputs", "eval", name, "mvbench19_f8.jsonl")
    out = {}
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        out[r["qid"]] = (r["sub"], int(r["pred"] == r["gold"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--treat", required=True)
    ap.add_argument("--ctrl", required=True)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    treat, ctrl = a.treat.split(","), a.ctrl.split(",")
    assert len(treat) == len(ctrl)
    names = [a.base] + treat + ctrl
    R = {n: load(n) for n in names}
    qids = sorted(set.intersection(*(set(r) for r in R.values())))
    tasks = sorted({R[a.base][q][0] for q in qids})
    by_task = {t: [q for q in qids if R[a.base][q][0] == t] for t in tasks}
    C = {t: {n: np.array([R[n][q][1] for q in by_task[t]], float) for n in names} for t in tasks}

    def task_acc(idx):                                 # idx: task -> item indices; returns run -> task -> acc
        return {n: {t: 100 * C[t][n][idx[t]].mean() for t in tasks} for n in names}

    def summarise(acc, group):
        m = {n: float(np.mean([acc[n][t] for t in group])) for n in names}
        seeds = [m[x] - m[y] for x, y in zip(treat, ctrl)]
        return m, seeds, float(np.mean(seeds))

    groups = {"all": tasks, "temporal8": [t for t in tasks if t in TEMPORAL8],
              "other": [t for t in tasks if t not in TEMPORAL8]}
    full = {t: np.arange(len(by_task[t])) for t in tasks}
    acc0 = task_acc(full)
    rng = np.random.default_rng(0)
    boot = {g: [] for g in groups}
    boot_task = {t: [] for t in tasks}
    for _ in range(a.draws):
        idx = {t: rng.integers(0, len(by_task[t]), len(by_task[t])) for t in tasks}
        acc = task_acc(idx)
        for g, gt in groups.items():
            boot[g].append(summarise(acc, gt)[2])
        for t in tasks:
            boot_task[t].append(np.mean([acc[x][t] - acc[y][t] for x, y in zip(treat, ctrl)]))
    res = {"runs": {"base": a.base, "treat": treat, "ctrl": ctrl}, "n_items": len(qids),
           "n_per_task": {t: len(by_task[t]) for t in tasks}}
    for g, gt in groups.items():
        m, seeds, d = summarise(acc0, gt)
        ci = [float(np.percentile(boot[g], 2.5)), float(np.percentile(boot[g], 97.5))]
        res[g] = {"tasks": gt, "base": m[a.base], "treat_mean": float(np.mean([m[x] for x in treat])),
                  "ctrl_mean": float(np.mean([m[y] for y in ctrl])), "diff": d, "ci": ci, "per_seed": seeds}
    res["per_task"] = {t: {"base": acc0[a.base][t],
                           "treat_mean": float(np.mean([acc0[x][t] for x in treat])),
                           "ctrl_mean": float(np.mean([acc0[y][t] for y in ctrl])),
                           "diff": float(np.mean([acc0[x][t] - acc0[y][t] for x, y in zip(treat, ctrl)])),
                           "ci": [float(np.percentile(boot_task[t], 2.5)), float(np.percentile(boot_task[t], 97.5))]}
                       for t in tasks}
    al = res["all"]
    res["H33_no_harm"] = al["ci"][0] > -1.0
    res["H33b_gain"] = al["ci"][0] > 0 and all(s > 0 for s in al["per_seed"])
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print(f"items {len(qids)} tasks {len(tasks)} | all diff {al['diff']:+.2f} [{al['ci'][0]:+.2f}, {al['ci'][1]:+.2f}] "
          f"seeds {[round(s, 2) for s in al['per_seed']]} | H33 {res['H33_no_harm']} H33b {res['H33b_gain']}")


if __name__ == "__main__":
    main()
