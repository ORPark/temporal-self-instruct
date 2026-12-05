"""Stage 22: segment-level knowing vs order-level using on Vinoground, same model, same videos, no training.

Position under test (user, 2026-12-04): the model perceives each event (knowing) but fails to compose their order
(using). Stage 20 measured knowing with a linear probe on the ORDER answer itself; here knowing is the perception of
each segment, which is what composition needs.

Items: every Vinoground text item (one per video, 1,000) whose TRUE caption (the gold option) splits into two event
fragments by "first A, then B" / "A then B" / "A before B" / "A after B" (after -> order swapped), each fragment
>= 3 words and the two fragments different. Captions are Vinoground's own (human), not model output.

knowing   For one video, two clips of the 8-frame / 4-slot input: slot 0 only (frames 1-2) and slot 3 only (frames
          7-8), each displayed with the first slot's timestamp (so the clock does not tell where the clip sits).
          Question (no system prompt; Qwen chat template, user = [video, text], enable_thinking=False):
              Which of the following happens in this video clip?
              A. <event x>
              B. <event y>
              Answer with the option's letter from the given choices directly.
          Asked with both option orders; the score of an event is the sum of its log-probs over the two orders.
          seg_first = slot 0 picks the first event, seg_last = slot 3 picks the second event, knowing = both.
using     The existing Vinoground text item on the full video (eval_bench output, s_orig): pick the true caption
          "A before B" over "B before A".
usage: segment_knowing.py run --name base [--adapter outputs/train/tsn_s1/adapter]   -> outputs/segknow/<name>.jsonl
       segment_knowing.py analyze --runs base,lm,tsn_s1,tsn_s2,tsn_s3 --ref base --treat tsn_s1,tsn_s2,tsn_s3"""
import argparse, json, os, re, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
OUT = "outputs/segknow"
TAIL = "Answer with the option's letter from the given choices directly."
_OPT = re.compile(r"^([AB])\. (.+)$", re.M)
_SPLITS = [(re.compile(r"^(?:first[,]?\s+)?(.+?),?\s+(?:and\s+)?then\s+(.+?)[.\s]*$", re.I), False),
           (re.compile(r"^(.+?)\s+\bbefore\b\s+(.+?)[.\s]*$", re.I), False),
           (re.compile(r"^(.+?)\s+\bafter\b\s+(.+?)[.\s]*$", re.I), True)]


def split_events(cap):
    """caption -> (first event, second event) or None."""
    for pat, swap in _SPLITS:
        m = pat.match(cap.strip())
        if m:
            a, b = m.group(1).strip(" ,."), m.group(2).strip(" ,.")
            if swap:
                a, b = b, a
            if len(a.split()) >= 3 and len(b.split()) >= 3 and a.lower() != b.lower():
                return a, b
            return None
    return None


def items():
    from vtc.benchmarks import vinoground
    out = []
    for it in vinoground():
        if it["sub"] != "text":
            continue
        opts = dict(_OPT.findall(it["question"]))
        ev = split_events(opts["AB"[it["gold"]]])
        if ev:
            out.append(dict(qid=it["qid"], vid=it["vid"], pair=it["pair"], dim=it["dim"], first=ev[0], second=ev[1]))
    return out


def seg_q(x, y):
    return f"Which of the following happens in this video clip?\nA. {x}\nB. {y}\n{TAIL}"


def run(a):
    import torch
    from vtc.core import VTModel, load_feats
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{a.name}.jsonl")
    done = {json.loads(l)["qid"] for l in open(path, encoding="utf-8")} if os.path.exists(path) else set()
    its = [it for it in items() if it["qid"] not in done]
    if a.limit:
        its = its[:a.limit]
    print(f"{len(its)} items to score ({len(done)} done)", flush=True)
    torch.manual_seed(0)
    m = VTModel(a.model, vision_on_gpu=False)
    tag = a.model.split("/")[-1]
    if a.adapter:
        from peft import PeftModel
        m.model = PeftModel.from_pretrained(m.model, a.adapter).merge_and_unload()
    m.model.eval()
    with open(path, "a", encoding="utf-8") as fo:
        for k, it in enumerate(its):
            enc = load_feats(tag, "vinoground", it["vid"], 8)
            T = enc["grid"][0]
            rec = dict(it)
            for name, slot in (("s0", 0), (f"s{T - 1}", T - 1)):
                qs = [seg_q(it["first"], it["second"]), seg_q(it["second"], it["first"])]
                sc, _ = m.score_options(enc, qs, [[["A"], ["B"]]] * 2, order=[slot], ts=[enc["ts"][0]], max_batch=a.max_batch)
                rec[name] = [sc[0][0] + sc[1][1], sc[0][1] + sc[1][0]]   # [first event, second event]
            rec["slot_last"] = T - 1
            fo.write(json.dumps(rec) + "\n")
            if k % 100 == 0:
                print(f"{k + 1}/{len(its)}", flush=True)
    print("DONE", a.name, flush=True)


def load(name):
    S = {}
    for l in open(os.path.join(OUT, f"{name}.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        last = r[f"s{r['slot_last']}"]
        S[r["qid"]] = dict(pair=r["pair"], dim=r["dim"], f=r["s0"][0] > r["s0"][1], l=last[1] > last[0])
    E = {}
    for l in open(os.path.join("outputs/eval", name, "vinoground_f8.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        if r["sub"] == "text":
            E[r["qid"]] = int(np.argmax(r["s_orig"])) == r["gold"]
    for q in S:
        S[q]["use"] = E[q]
        S[q]["know"] = S[q]["f"] and S[q]["l"]
    return S


def boot_pairs(qs, pair, fn, n=2000, seed=0):
    """pair-cluster bootstrap of fn(list of qids)."""
    P = sorted({pair[q] for q in qs}); by = {p: [] for p in P}
    for q in qs:
        by[pair[q]].append(q)
    rng = np.random.default_rng(seed); vals = []
    for _ in range(n):
        s = rng.integers(0, len(P), len(P))
        vals.append(fn([q for i in s for q in by[P[i]]]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def analyze(a):
    runs = a.runs.split(","); D = {r: load(r) for r in runs}
    qs = sorted(set.intersection(*[set(d) for d in D.values()]))
    pair = {q: D[runs[0]][q]["pair"] for q in qs}
    rate = lambda d, key, sub: 100 * np.mean([d[q][key] for q in sub])
    rep = {"n_items": len(qs), "n_pairs": len(set(pair.values())), "runs": {}, "vs_ref": {}}
    print(f"items {len(qs)}, pairs {len(set(pair.values()))}")
    print(f"{'run':8s} {'seg_first':>9s} {'seg_last':>8s} {'knowing':>8s} {'using':>6s} {'P(use|know)':>11s} {'P(use|not)':>10s}  knowing-using [95% CI]")
    for r in runs:
        d = D[r]; kn = [q for q in qs if d[q]["know"]]; nk = [q for q in qs if not d[q]["know"]]
        g = rate(d, "know", qs) - rate(d, "use", qs)
        ci = boot_pairs(qs, pair, lambda s: rate(d, "know", s) - rate(d, "use", s))
        rep["runs"][r] = {"seg_first": rate(d, "f", qs), "seg_last": rate(d, "l", qs), "knowing": rate(d, "know", qs),
                          "using": rate(d, "use", qs), "use_given_know": rate(d, "use", kn) if kn else None,
                          "use_given_not": rate(d, "use", nk) if nk else None, "gap": g, "gap_ci": ci}
        x = rep["runs"][r]
        print(f"{r:8s} {x['seg_first']:9.1f} {x['seg_last']:8.1f} {x['knowing']:8.1f} {x['using']:6.1f} {x['use_given_know']:11.1f} {x['use_given_not']:10.1f}  {g:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}]")
    if a.treat:
        T = a.treat.split(","); R = D[a.ref]
        dd = lambda s, t: (rate(D[t], "use", s) - rate(R, "use", s)) - (rate(D[t], "know", s) - rate(R, "know", s))
        per = {t: dd(qs, t) for t in T}
        pooled = float(np.mean(list(per.values())))
        ci = boot_pairs(qs, pair, lambda s: np.mean([dd(s, t) for t in T]))
        for t in T:
            rep["vs_ref"][t] = {"d_using": rate(D[t], "use", qs) - rate(R, "use", qs),
                                "d_knowing": rate(D[t], "know", qs) - rate(R, "know", qs), "d_use_minus_d_know": per[t]}
            v = rep["vs_ref"][t]
            print(f"{t} - {a.ref}: d_using {v['d_using']:+.1f}  d_knowing {v['d_knowing']:+.1f}  d_using - d_knowing {per[t]:+.1f}")
        rep["pooled_d_use_minus_d_know"] = {"mean": pooled, "ci": ci, "per_seed": [per[t] for t in T]}
        print(f"pooled d_using - d_knowing ({','.join(T)} vs {a.ref}): {pooled:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}]")
    json.dump(rep, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "analyze", "items"])
    ap.add_argument("--name"); ap.add_argument("--adapter", default=None)
    ap.add_argument("--model", default=os.environ.get("VTC_MODEL", "Qwen/Qwen3.5-2B"))
    ap.add_argument("--max_batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N items only")
    ap.add_argument("--runs"); ap.add_argument("--ref", default="base"); ap.add_argument("--treat", default="")
    ap.add_argument("--out", default=os.path.join(OUT, "summary.json"))
    a = ap.parse_args()
    if a.mode == "items":
        I = items(); print(len(I), "items,", len({i["pair"] for i in I}), "pairs")
        for i in I[:6]:
            print(" ", i["qid"], i["dim"], "|", i["first"], "||", i["second"])
    else:
        (run if a.mode == "run" else analyze)(a)
