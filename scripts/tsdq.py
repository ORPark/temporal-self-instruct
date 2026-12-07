"""Stage 26 (TSD-selected TSI questions), data check before any training.

score   : frozen base. For every training video, the TSD static question on each half
            z(E|H) = log p(yes) - log p(no) for "Does this video show the following: {E}? Answer yes or no."
          for the half captions of both kinds (action = half_captions.jsonl, state = half_states.jsonl):
            s = [z(c1|H1) - z(c1|H2)] + [z(c2|H2) - z(c2|H1)]      (c1 = first-half, c2 = second-half caption)
          and for null pairs = two slot captions taken from the SAME half (slots 0,1 or 2,3), whose half-level
          order is undefined: s of a null pair has no reason to be positive. tau = 90th percentile of |s_null|.
gate    : one model (--adapter) answers the order questions of every Jaccard < 0.6 pair from the whole video
          (single forward): before_yn and then_mc (TSI's own templates), after_yn and change_mc (new), each in
          both arrangements (so a yes / letter bias costs accuracy).
analyze : pass = Jaccard < 0.6 and s > tau. Gate value = mean accuracy over tsn_s1-3 on the NEW cells of passed
          pairs (action x {after_yn, change_mc}, state x all four). Train only if it is < 90%.
usage: tsdq.py score   --out outputs/tsdq/scores.jsonl
       tsdq.py gate    --name tsn_s1 [--adapter outputs/train/tsn_s1/adapter]
       tsdq.py analyze --runs base,tsn_s1,tsn_s2,tsn_s3 --out outputs/judge/stage26_gate.json"""
import argparse, json, os, re, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
DIR = "outputs/tsdq"
KINDS = {"action": "outputs/tsi/half_captions.jsonl", "state": "outputs/tsi/half_states.jsonl"}
SLOTS = "outputs/tsi/slot_captions.jsonl"
JAC = 0.6
YN = [["yes", "Yes"], ["no", "No"]]
MC = [["A"], ["B"]]
LETTER = "\nAnswer with the option's letter from the given choices directly."


def rows(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def clean(c):
    return c.strip().rstrip(".")


def lo(t):
    return t[0].lower() + t[1:] if t else t


def words(t):     # same normalisation as train.py's Jaccard filter
    return set(re.sub(r"[^a-z0-9 ]", " ", t.lower()).split())


def jaccard(a, b):
    a, b = words(a), words(b)
    return len(a & b) / len(a | b) if a and b else 1.0


def captions():
    """vid -> kind -> (c1, c2), in half_captions order."""
    out = {}
    for kind, p in KINDS.items():
        for x in rows(p):
            if x["c1"].strip() and x["c2"].strip():
                out.setdefault(x["vid"], {})[kind] = (clean(x["c1"]), clean(x["c2"]))
    return out


def questions(c1, c2):
    """(cell, question, options, gold index) for one ordered pair (c1 earlier, c2 later)."""
    a, b = lo(c1), lo(c2)
    q = []
    for x, y, first in ((a, b, True), (b, a, False)):
        q.append(("before_yn", f'Does "{x}" happen before "{y}" in this video?\nAnswer yes or no.', YN, 0 if first else 1))
        q.append(("after_yn", f'Does "{x}" happen after "{y}" in this video?\nAnswer yes or no.', YN, 1 if first else 0))
    th = (f"{c1}, then {b}", f"{c2}, then {a}")
    ch = (f'From "{a}" to "{b}"', f'From "{b}" to "{a}"')
    for g in (0, 1):      # g = position of the true option
        o = th if g == 0 else th[::-1]
        q.append(("then_mc", f"Which option describes the order of events in this video?\nA. {o[0]}\nB. {o[1]}" + LETTER, MC, g))
        o = ch if g == 0 else ch[::-1]
        q.append(("change_mc", f"How does this video change?\nA. {o[0]}\nB. {o[1]}" + LETTER, MC, g))
    return q


def load_model(adapter=None):
    from vtc.core import VTModel
    m = VTModel(vision_on_gpu=False)
    if adapter:
        from peft import PeftModel
        m.model = PeftModel.from_pretrained(m.model, adapter).merge_and_unload()
        m.model.eval()
    return m


def resume(path):
    return {json.loads(l)["vid"] for l in open(path, encoding="utf-8")} if os.path.exists(path) else set()


def score(a):
    from vtc.core import load_feats, MODEL_TAG
    caps = captions()
    slots = {x["vid"]: [clean(c) for c in x["caps"]] for x in rows(SLOTS)}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    done = resume(a.out)
    vids = list(caps)[:a.limit or None]
    m = load_model()
    t0 = time.time()
    with open(a.out, "a", encoding="utf-8") as fo:
        for k, v in enumerate(vids):
            if v in done:
                continue
            enc = load_feats(MODEL_TAG, "nextqa", v, 8)
            T = enc["grid"][0]
            null = [(slots[v][i], slots[v][j]) for i, j in ((0, 1), (2, 3))] if v in slots and len(slots[v]) == 4 else []
            null = [p for p in null if jaccard(*p) < JAC]
            ev = sorted({e for p in list(caps[v].values()) + null for e in p})
            qs = [f"Does this video show the following: {lo(e)}? Answer yes or no." for e in ev]
            z = {}
            for h, order in enumerate((list(range(T // 2)), list(range(T // 2, T)))):
                sc, _ = m.score_options(enc, qs, [YN] * len(qs), order=order, max_batch=a.max_batch)
                for e, s in zip(ev, sc):
                    z[(e, h)] = s[0] - s[1]
            S = lambda p: (z[(p[0], 0)] - z[(p[0], 1)]) + (z[(p[1], 1)] - z[(p[1], 0)])
            r = {"vid": v, "pairs": {kd: {"c1": p[0], "c2": p[1], "jac": jaccard(*p), "s": S(p),
                                          "z": [[z[(e, 0)], z[(e, 1)]] for e in p]} for kd, p in caps[v].items()},
                 "null": [S(p) for p in null]}
            fo.write(json.dumps(r) + "\n")
            if k % 50 == 0:
                fo.flush(); print(f"score {k}/{len(vids)} {(time.time() - t0) / 60:.1f} min", flush=True)
    print("DONE score", flush=True)


def gate(a):
    from vtc.core import load_feats, MODEL_TAG
    caps = captions()
    os.makedirs(DIR if not a.out else os.path.dirname(a.out), exist_ok=True)
    path = a.out or f"{DIR}/gate_{a.name}.jsonl"
    done = resume(path)
    vids = [v for v in caps if any(jaccard(*p) < JAC for p in caps[v].values())][:a.limit or None]
    m = load_model(a.adapter)
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as fo:
        for k, v in enumerate(vids):
            if v in done:
                continue
            enc = load_feats(MODEL_TAG, "nextqa", v, 8)
            its = [(kd,) + q for kd, p in caps[v].items() if jaccard(*p) < JAC for q in questions(*p)]
            sc, _ = m.score_options(enc, [x[2] for x in its], [x[3] for x in its], max_batch=a.max_batch)
            fo.write(json.dumps({"vid": v, "q": [[x[0], x[1], x[4], s] for x, s in zip(its, sc)]}) + "\n")
            if k % 50 == 0:
                fo.flush(); print(f"gate {a.name} {k}/{len(vids)} {(time.time() - t0) / 60:.1f} min", flush=True)
    print("DONE gate", a.name, flush=True)


def analyze(a):
    S = {x["vid"]: x for x in rows(a.scores)}
    null = np.abs([s for x in S.values() for s in x["null"]])
    tau = float(np.percentile(null, 90))
    res = {"tau": tau, "n_null": len(null), "null_abs_median": float(np.median(null)), "pairs": {}, "runs": {}}
    print(f"null pairs {len(null)}  |s| median {np.median(null):.2f}  tau (p90) {tau:.2f}")
    ok = {}
    for kd in KINDS:
        P = {v: x["pairs"][kd] for v, x in S.items() if kd in x["pairs"] and x["pairs"][kd]["jac"] < JAC}
        s = np.array([p["s"] for p in P.values()])
        ok[kd] = {v for v, p in P.items() if p["s"] > tau}
        res["pairs"][kd] = {"jaccard_pool": len(P), "pass": len(ok[kd]), "s_quantiles": np.quantile(s, [.1, .25, .5, .75, .9]).round(3).tolist(),
                            "s_negative": int((s < 0).sum())}
        print(f"{kd:7s} Jaccard pool {len(P)}  pass {len(ok[kd])}  s<0 {int((s < 0).sum())}  s quantiles {res['pairs'][kd]['s_quantiles']}")
    print("videos with a passed pair of either kind:", len(ok["action"] | ok["state"]))
    res["videos_any_pass"] = len(ok["action"] | ok["state"])
    cells = [(kd, f) for kd in KINDS for f in ("before_yn", "then_mc", "after_yn", "change_mc")]
    new = [c for c in cells if c[0] == "state" or c[1] in ("after_yn", "change_mc")]
    for rn in a.runs.split(","):
        acc = {}
        for x in rows(f"{DIR}/gate_{rn}.jsonl"):
            for kd, f, g, s in x["q"]:
                st = "pass" if x["vid"] in ok[kd] else "fail"
                acc.setdefault((kd, f, st), []).append(int(np.argmax(s)) == g)
        out = {f"{kd}/{f}/{st}": [100 * float(np.mean(v)), len(v)] for (kd, f, st), v in sorted(acc.items())}
        pooled = [o for c in new for o in acc.get(c + ("pass",), [])]
        old = [o for c in cells if c not in new for o in acc.get(c + ("pass",), [])]
        res["runs"][rn] = {"cells": out, "new_pass": 100 * float(np.mean(pooled)), "old_pass": 100 * float(np.mean(old)), "n_new": len(pooled)}
        print(f"\n{rn}: NEW cells, passed pairs {res['runs'][rn]['new_pass']:.1f} (n={len(pooled)}) | old cells {res['runs'][rn]['old_pass']:.1f}")
        for c in cells:
            f = lambda st: "{:5.1f} ({})".format(*out[f"{c[0]}/{c[1]}/{st}"]) if f"{c[0]}/{c[1]}/{st}" in out else "-"
            print(f"   {c[0]:7s}{c[1]:10s} pass {f('pass')}   fail {f('fail')}{'   new' if c in new else ''}")
    t = [r for r in a.runs.split(",") if r.startswith("tsn")]
    if t:
        res["gate"] = float(np.mean([res["runs"][r]["new_pass"] for r in t]))
        res["train"] = res["gate"] < 90
        print(f"\nGATE value (mean of {t}) {res['gate']:.1f} -> {'TRAIN' if res['train'] else 'redesign questions'}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print("wrote", a.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score", "gate", "analyze"])
    ap.add_argument("--out", default="")
    ap.add_argument("--name", default="base")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--scores", default=f"{DIR}/scores.jsonl")
    ap.add_argument("--runs", default="base,tsn_s1,tsn_s2,tsn_s3")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_batch", type=int, default=16)
    a = ap.parse_args()
    if a.cmd == "score":
        a.out = a.out or a.scores
        score(a)
    elif a.cmd == "gate":
        gate(a)
    else:
        a.out = a.out or "outputs/judge/stage26_gate.json"
        analyze(a)


if __name__ == "__main__":
    main()
