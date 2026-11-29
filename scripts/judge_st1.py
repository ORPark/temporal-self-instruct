"""Stage 16 ST-1a' judgment over seeds 1, 2, 3 (pre-registered in docs/01_log.md, 2026-11-29, before any
ST-1 result). Reads outputs/st1/<run>/<bench>_<mode>.jsonl from state_trace_eval.py.

Runs: st_s{k} (ST-1a', --st_target trace), stc_s{k} (same items, answer letter only), tsn_s{k} (stage-15
baseline, no ST items), base (no adapter).
Pooling: per item, the mean over seeds of the paired difference; 95% CI from the video-clustered bootstrap
(sparse-motion-research unified/analyze.boot, 2000 draws). A hypothesis passes when the pooled CI lower bound
is > 0 and every seed's difference is > 0.
  H17a (main)  KTH+TOMATO 240: st self - tsn D  AND  st self - stc D
  H17b         KTH+TOMATO 240: st forced - base forced (composition from the same own-read trace)
  H17c         MVBench MD 200: st self - tsn D
  H17d         KTH+TOMATO odd items (gold has a sigma partner): sigma response of st (self vs self_rev)
               - sigma response of stc (D vs D_rev); response = pred(rev) is sigma(pred(orig))
  guard        judge_seeds.py st_s{k}:tsn_s{k} on the standard benchmarks: pooled macro >= -0.5 and pooled
               NExT-QA dev >= -1 (stage-15 guard)
usage: judge_st1.py [--bench_json outputs/judge/stage16_st1_bench.json] --out outputs/judge/stage16_st1.json
"""
import argparse, json, os, re, sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import state_trace as ST  # noqa: E402
from state_trace_eval import OUT  # noqa: E402

SEEDS = (1, 2, 3)


def load(run, bench, mode):
    p = os.path.join(OUT, run, f"{bench}_{mode}.jsonl")
    if not os.path.exists(p):
        return None
    return {r["qid"]: r for r in map(json.loads, open(p, encoding="utf-8"))}


def correct(R):
    return {q: float(r["pred"] == r["gold"]) for q, r in R.items()}


def pooled(pairs, qids, vids):
    """pairs: list over seeds of (X dict, Y dict) of per-item values."""
    from analyze import boot
    D = np.array([[x[q] - y[q] for q in qids] for x, y in pairs])
    per = [round(100 * float(d.mean()), 2) for d in D]
    d = D.mean(0)
    ci = [round(v, 2) for v in boot(list(d), vids)]
    return {"n": len(qids), "diff": round(100 * float(d.mean()), 2), "ci": ci, "per_seed": per,
            "pass": ci[0] > 0 and all(v > 0 for v in per)}


def sigma_resp(Ro, Rr, qids):
    from modirect import parse_motion
    from analyze_motion import sigma_map
    out = {}
    for q in qids:
        sg = {int(k): v for k, v in sigma_map([parse_motion(t) for t in Ro[q]["texts"]]).items()}
        if Ro[q]["gold"] in sg:
            out[q] = float(Rr[q]["pred"] == sg.get(Ro[q]["pred"], -1))
    return out


def trace_fidelity(R, reads):
    """self-mode rows parsed from the generation vs the own-read slot states (descriptive)."""
    from vtc import state_trace_fmt as SF
    pat = re.compile(r"^\s*([\d.]+)s: (?:x=([\d.]+), y=([\d.]+)|not visible)", re.M)
    n = vis_agree = 0; err = []
    for r in R.values():
        rows = pat.findall(r.get("gen", ""))
        S = reads.get(r["qid"])
        if S is None or len(rows) != 4:
            continue
        n += 1
        for (t, x, y), s in zip(rows, S):
            gv = bool(x)
            vis_agree += gv == (s is not None)
            if gv and s is not None:
                err.append(max(abs(float(x) - s[0]), abs(float(y) - s[1])))
    return {"n_4rows": n, "visibility_agree": round(100 * vis_agree / max(1, 4 * n), 1),
            "median_max_abs_err": round(float(np.median(err)), 3) if err else None,
            "within_0.10": round(100 * float(np.mean([e <= 0.10 for e in err])), 1) if err else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench_json", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from vtc import state_trace_fmt as SF
    res = {"rules": "pre-registered in docs/01_log.md stage 16 ST-1a' (2026-11-29)", "acc": {}, "tests": {}, "desc": {}}
    for bench in ("modirect", "mvbench"):
        items = {it["qid"]: it for it in ST.items_of(bench)}
        reads = {(r["vid"], r["subject"]): r for r in map(json.loads, open(ST.READS[bench], encoding="utf-8"))}
        S_of = {q: SF.slot_states(reads[(it["vid"], it["subject"].replace("person's ", ""))]["boxes"]) for q, it in items.items()}
        for run in ["base"] + [f"{p}_s{k}" for p in ("st", "stc", "tsn") for k in SEEDS]:
            for mode in ("D", "D_rev", "self", "self_rev", "forced"):
                R = load(run, bench, mode)
                if not R:
                    continue
                groups = defaultdict(list)
                for q, r in R.items():
                    groups[r["sub"]].append(q)
                    if bench == "modirect":
                        groups["KTH+TOMATO"].append(q)
                    else:
                        groups["stationary" if "stationary" in r["texts"][r["gold"]] else "moving"].append(q)
                c = correct(R)
                for g, qs in groups.items():
                    res["acc"][f"{bench}/{g}/{run}/{mode}"] = round(100 * np.mean([c[q] for q in qs]), 2)
                if mode.startswith("self") or mode == "forced":
                    res["desc"][f"{bench}/{run}/{mode}/reached_answer"] = round(100 * np.mean([r["reached"] for r in R.values()]), 1)
                    res["desc"][f"{bench}/{run}/{mode}/mean_tokens"] = round(float(np.mean([r["ntok"] for r in R.values()])), 1)
                if mode == "self":
                    res["desc"][f"{bench}/{run}/self/trace_fidelity"] = trace_fidelity(R, S_of)
    # tests
    def get(run, bench, mode):
        R = load(run, bench, mode)
        return correct(R) if R else None
    T = res["tests"]
    for name, bench, grp, X, Y in (
            ("H17a_vs_tsn", "modirect", None, ("st", "self"), ("tsn", "D")),
            ("H17a_vs_stc", "modirect", None, ("st", "self"), ("stc", "D")),
            ("H17b_forced_vs_base", "modirect", None, ("st", "forced"), ("base", "forced")),
            ("H17c_mvbench_vs_tsn", "mvbench", None, ("st", "self"), ("tsn", "D")),
            ("desc_st_D_vs_tsn_D_modirect", "modirect", None, ("st", "D"), ("tsn", "D")),
            ("desc_stc_D_vs_tsn_D_modirect", "modirect", None, ("stc", "D"), ("tsn", "D")),
            ("desc_st_self_vs_base_D_modirect", "modirect", None, ("st", "self"), ("base", "D")),
            ("desc_st_forced_vs_base_forced_mvbench", "mvbench", None, ("st", "forced"), ("base", "forced"))):
        pairs = []
        for k in SEEDS:
            x = get(f"{X[0]}_s{k}", bench, X[1])
            y = get("base" if Y[0] == "base" else f"{Y[0]}_s{k}", bench, Y[1])
            if x is None or y is None:
                break
            pairs.append((x, y))
        if len(pairs) < len(SEEDS):
            T[name] = {"missing": True}; continue
        qids = sorted(pairs[0][0])
        vids = [load(f"{X[0]}_s1", bench, X[1])[q]["vid"] for q in qids]
        T[name] = pooled(pairs, qids, vids)
    # H17d sigma response
    pairs = []
    for k in SEEDS:
        so, sr = load(f"st_s{k}", "modirect", "self"), load(f"st_s{k}", "modirect", "self_rev")
        co, cr = load(f"stc_s{k}", "modirect", "D"), load(f"stc_s{k}", "modirect", "D_rev")
        if not all((so, sr, co, cr)):
            break
        qids = sorted(so)
        pairs.append((sigma_resp(so, sr, qids), sigma_resp(co, cr, qids)))
    if len(pairs) == len(SEEDS):
        qids = sorted(pairs[0][0])
        so = load("st_s1", "modirect", "self")
        T["H17d_sigma_st_vs_stc"] = pooled(pairs, qids, [so[q]["vid"] for q in qids])
        T["H17d_sigma_st_vs_stc"]["levels"] = {"st": [round(100 * np.mean(list(p[0].values())), 1) for p in pairs],
                                              "stc": [round(100 * np.mean(list(p[1].values())), 1) for p in pairs]}
    else:
        T["H17d_sigma_st_vs_stc"] = {"missing": True}
    v = {k: T[k].get("pass") for k in T if k.startswith("H")}
    v["H17a"] = bool(v.get("H17a_vs_tsn") and v.get("H17a_vs_stc"))
    if a.bench_json and os.path.exists(a.bench_json):
        P = json.load(open(a.bench_json, encoding="utf-8"))["pooled"]
        v["guard_macro"] = P["macro"]["diff"]; v["guard_dev"] = P.get("dev", {}).get("diff")
        v["guard"] = P["macro"]["diff"] >= -0.5 and (v["guard_dev"] is None or v["guard_dev"] >= -1)
    res["verdict"] = v
    js = json.dumps(res, indent=1)
    print(js)
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        open(a.out, "w", encoding="utf-8").write(js)


if __name__ == "__main__":
    main()
