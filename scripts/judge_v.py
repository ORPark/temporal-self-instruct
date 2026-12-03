"""Stage 18 (TSI-V) primary judgment, written before any TSI-V result.

Vinoground video items are scored on the concatenated two-segment video (orig) and on the same video with the
two segments swapped (feat_segswap, answer letter flips). Swap-averaged prediction:
    argmax_y [ log_softmax(s_orig)(y) + log_softmax(s_segswap)(1 - y) ]
which removes any constant first/second-segment preference exactly, so it measures whether the model tells the
two clips apart. Pooled over seeds = mean of per-seed paired differences on the same items; 95% CI from an
item bootstrap applied jointly to every seed.
  V1 (primary): swap-averaged video item accuracy, TREAT - BASE: CI lower > 0 and every seed > 0.
Descriptive: swap-averaged pair-level video score, swap-averaged P(first), orig P(first) and item accuracy.
Guards (macro, even stay, dev) come from judge_seeds.py on the same pairs.
usage: judge_v.py --pair tmv_s1_vseg:cam_s1_vseg --pair ... --out outputs/judge/stage18_v.json"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge_seeds import boot_mean

EVAL = "outputs/eval"


def load(run):
    recs = [json.loads(l) for l in open(os.path.join(EVAL, run, "vinoground_f8.jsonl"), encoding="utf-8")]
    return {r["qid"]: r for r in recs if r["sub"] == "video" and "s_orig" in r and "s_feat_segswap" in r}


def ls(s):
    s = np.asarray(s, float)
    return s - np.logaddexp.reduce(s)


def item_stats(R):
    out = {}
    for q, r in R.items():
        sw = ls(r["s_orig"]) + ls(r["s_feat_segswap"])[::-1]
        out[q] = {"sw_ok": float(int(np.argmax(sw)) == r["gold"]), "sw_first": float(int(np.argmax(sw)) == 0),
                  "o_ok": float(int(np.argmax(r["s_orig"])) == r["gold"]), "o_first": float(int(np.argmax(r["s_orig"])) == 0),
                  "pair": r["pair"]}
    return out


def pair_score(st, qs):
    by = {}
    for q in qs:
        by.setdefault(st[q]["pair"], []).append(st[q]["sw_ok"])
    return 100 * np.mean([all(v) for v in by.values()])


def caption_sensitivity(st, qs):
    """(added 12-03 after the stage 18 result, descriptive) share of pairs whose two video items (pos, neg caption)
    pick different videos under the swap-averaged prediction (= both right + both wrong), and the share of those
    that pick the right way round."""
    by = {}
    for q in qs:
        by.setdefault(st[q]["pair"], []).append(st[q]["sw_ok"])
    k = np.array([sum(v) for v in by.values() if len(v) == 2])
    sens = np.mean(k != 1)
    return {"sensitive": float(100 * sens), "both_right": float(100 * np.mean(k == 2)),
            "dir_acc_sensitive": float(100 * np.mean(k[k != 1] == 2)) if sens > 0 else float("nan")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", action="append", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    T, B = [], []
    for pr in a.pair:
        t, b = pr.split(":")
        T.append(item_stats(load(t))); B.append(item_stats(load(b)))
    qs = sorted(set.intersection(*[set(x) for x in T + B]))
    assert qs, "no common video items with both orig and segswap scores"
    res = {"pairs": a.pair, "n_items": len(qs)}
    for key in ("sw_ok", "o_ok", "sw_first", "o_first"):
        D = np.array([[t[q][key] - b[q][key] for q in qs] for t, b in zip(T, B)])
        p, ci = boot_mean(D)
        res[key] = {"treat": float(100 * np.mean([[t[q][key] for q in qs] for t in T])),
                    "base": float(100 * np.mean([[b[q][key] for q in qs] for b in B])),
                    "diff": p, "ci": ci, "per_seed": [float(100 * d.mean()) for d in D]}
        print(f"{key:9s} treat {res[key]['treat']:5.1f} base {res[key]['base']:5.1f}  diff {p:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]  per seed "
              + " ".join(f"{x:+.2f}" for x in res[key]["per_seed"]))
    res["pair_video_sw"] = {"treat": [pair_score(t, qs) for t in T], "base": [pair_score(b, qs) for b in B]}
    print("pair-level swap-averaged video score  treat", [round(x, 1) for x in res["pair_video_sw"]["treat"]],
          " base", [round(x, 1) for x in res["pair_video_sw"]["base"]])
    res["caption_sensitivity"] = {"treat": [caption_sensitivity(t, qs) for t in T], "base": [caption_sensitivity(b, qs) for b in B]}
    for side in ("treat", "base"):
        cs = res["caption_sensitivity"][side]
        print(f"caption-sensitive pairs {side:5s}", [round(c["sensitive"], 1) for c in cs],
              " right way among them", [round(c["dir_acc_sensitive"], 1) for c in cs])
    v = res["sw_ok"]
    res["V1_pass"] = bool(v["ci"][0] > 0 and all(x > 0 for x in v["per_seed"]))
    print("V1 (swap-averaged video item accuracy): pass =", res["V1_pass"])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
