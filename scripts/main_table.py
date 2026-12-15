"""Paper main table (12-15): absolute scores per model size x method, mean +- sd over seeds (descriptive).

Columns: 7 headline metrics + their mean (macro), order use (time-odd moved hit, sigma v2), time-invariant stay
(even stay, sigma v2 and v3), NExT-QA dev, held-out TVBench and MotionBench (<run>_ho dirs).
Rows: base, LM-only, VT-Contrast, TAI (base, beta 0.7; inference only), TSI, TSI+M for 0.8B and 2B; 9B has no
VT-Contrast / TAI runs; 4B (stage 36, pod) has all six. Runs without an eval dir are skipped, missing _dev / _ho
dirs print '-'.
usage (repo root): .venv/Scripts/python scripts/main_table.py outputs/judge/main_table.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vtc.analysis import load_run, predict, headline, HEAD, load_sigma
from judge_comp import item_hits

EVAL = "outputs/eval"
S2 = load_sigma("outputs/sigma/rules_v2.jsonl")
S3 = load_sigma("outputs/sigma/rules_v3.jsonl")
SEEDS = (1, 2, 3)


def seeds(fmt):
    return [fmt % k for k in SEEDS]


ROWS = {
    "0.8B": [("Base", ["08b/base"]), ("LM-only", seeds("08b/lm_s%d")), ("VT-Contrast", seeds("08b/vtc_s%d")),
             ("TAI (base, b0.7)", ["08b/base_tai_b0.7"]), ("TSI", seeds("08b/tsn_s%d")), ("TSI+M", seeds("08b/cam_s%d"))],
    "2B": [("Base", ["base"]), ("LM-only", seeds("lmx_s%d")), ("VT-Contrast", seeds("vtc_s%d")),
           ("TAI (base, b0.7)", ["base_tai_b0.7"]), ("TSI", seeds("tsn_s%d")), ("TSI+M", seeds("cam_s%d"))],
    "4B": [("Base", ["4b/base"]), ("LM-only", seeds("4b/lm_s%d")), ("VT-Contrast", seeds("4b/vtc_s%d")),
           ("TAI (base, b0.7)", ["4b/base_tai_b0.7"]), ("TSI", seeds("4b/tsn_s%d")), ("TSI+M", seeds("4b/cam_s%d"))],
    "9B": [("Base", ["9b/base"]), ("LM-only", seeds("9b/lm_s%d")), ("TSI", seeds("9b/tsn_s%d")),
           ("TSI+M", seeds("9b/cam_s%d"))],
}


def summary(run):
    p = os.path.join(EVAL, run, "summary_f8.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


def agg(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return [float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, len(vals)]


def main():
    out = {}
    for size, rows in ROWS.items():
        for name, runs in rows:
            runs = [r for r in runs if os.path.isdir(os.path.join(EVAL, r))]     # 4B rows until stage 36 is pulled
            if not runs:
                continue
            per = {}
            for run in runs:
                r = predict(load_run(os.path.join(EVAL, run)))
                hd = headline(r)
                for k in HEAD + ["macro"]:
                    per.setdefault(k, []).append(hd[k])
                h2, h3 = item_hits(r, S2), item_hits(r, S3)
                per.setdefault("moved_v2", []).append(100 * np.mean([v[3] for v in h2.values() if v[0] == "odd"]))
                per.setdefault("even_v2", []).append(100 * np.mean([v[1] for v in h2.values() if v[0] == "even"]))
                per.setdefault("even_v3", []).append(100 * np.mean([v[1] for v in h3.values() if v[0] == "even"]))
                per.setdefault("nextqa_dev", []).append(summary(run + "_dev").get("nextqa_dev/mc"))
                ho = summary(run + "_ho")
                per.setdefault("tvbench", []).append(ho.get("tvbench/ALL"))
                per.setdefault("motionbench", []).append(ho.get("motionbench/ALL"))
            out[f"{size}|{name}"] = dict({k: agg(v) for k, v in per.items()}, runs=runs)
    json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
    cols = HEAD + ["macro", "moved_v2", "even_v2", "even_v3", "nextqa_dev", "tvbench", "motionbench"]
    print("row".ljust(24) + " ".join(c.split("/")[-1][:7].rjust(7) for c in cols))
    for key, v in out.items():
        print(key.ljust(24) + " ".join(("%7.2f" % v[c][0]) if v.get(c) else "      -" for c in cols))


if __name__ == "__main__":
    main()
