"""Stage 22 post hoc (descriptive): chance-matched knowing, per-dim, pronoun split, vs LM."""
import json, os, sys, re
import numpy as np
os.chdir("C:/Users/OFFICE/Study-VT_Contrast"); sys.path.insert(0, "scripts")
from segment_knowing import boot_pairs
RUNS = ["base", "lm", "lm_s2", "tsn_s1", "tsn_s2", "tsn_s3"]
PRON = re.compile(r"^(he|she|they|it|his|her|their|its|then|the same|this|that)\b", re.I)
def load(name):
    S = {}
    for l in open(f"outputs/segknow/{name}.jsonl", encoding="utf-8"):
        r = json.loads(l); s0 = r["s0"]; s3 = r[f"s{r['slot_last']}"]
        m0 = s0[0] - s0[1]; m3 = s3[0] - s3[1]          # margin for first event
        S[r["qid"]] = dict(pair=r["pair"], dim=r["dim"], f=m0 > 0, l=m3 < 0, rel=(m0 - m3) > 0,
                           prior_first=(m0 > 0 and m3 > 0), prior_second=(m0 < 0 and m3 < 0),
                           pron2=bool(PRON.match(r["second"])), pron1=bool(PRON.match(r["first"])))
    for l in open(f"outputs/eval/{name}/vinoground_f8.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["sub"] == "text" and r["qid"] in S:
            S[r["qid"]]["use"] = int(np.argmax(r["s_orig"])) == r["gold"]
    for q in S: S[q]["know"] = S[q]["f"] and S[q]["l"]
    return S
D = {r: load(r) for r in RUNS}; qs = sorted(D["base"]); pair = {q: D["base"][q]["pair"] for q in qs}
rate = lambda d, k, sub: 100 * np.mean([d[q][k] for q in sub]) if sub else float("nan")
print("== chance-matched (rel = slot0 margin - slot3 margin moves toward the right event; chance 50%) ==")
print(f"{'run':7s} {'segavg':>6s} {'rel':>5s} {'using':>5s} {'both1st':>7s} {'both2nd':>7s}  rel-using [CI]   segavg-using [CI]")
out = {}
for r in RUNS:
    d = D[r]
    g1 = rate(d, "rel", qs) - rate(d, "use", qs); c1 = boot_pairs(qs, pair, lambda s: rate(d, "rel", s) - rate(d, "use", s))
    sa = lambda s: (rate(d, "f", s) + rate(d, "l", s)) / 2
    g2 = sa(qs) - rate(d, "use", qs); c2 = boot_pairs(qs, pair, lambda s: sa(s) - rate(d, "use", s))
    out[r] = dict(segavg=sa(qs), rel=rate(d, "rel", qs), using=rate(d, "use", qs), both_first=rate(d, "prior_first", qs),
                  both_second=rate(d, "prior_second", qs), rel_minus_using=g1, rel_ci=c1, segavg_minus_using=g2, segavg_ci=c2,
                  use_given_rel=rate(d, "use", [q for q in qs if d[q]["rel"]]), use_given_notrel=rate(d, "use", [q for q in qs if not d[q]["rel"]]))
    x = out[r]
    print(f"{r:7s} {x['segavg']:6.1f} {x['rel']:5.1f} {x['using']:5.1f} {x['both_first']:7.1f} {x['both_second']:7.1f}  {g1:+.1f} [{c1[0]:+.1f},{c1[1]:+.1f}]  {g2:+.1f} [{c2[0]:+.1f},{c2[1]:+.1f}]   P(use|rel) {x['use_given_rel']:.1f} P(use|not) {x['use_given_notrel']:.1f}")
print("\n== per dim (base and tsn mean): seg_first seg_last knowing rel using ==")
for dim in ["action", "object", "viewpoint"]:
    sub = [q for q in qs if D["base"][q]["dim"] == dim]
    b = D["base"]; row = [rate(b, k, sub) for k in ("f", "l", "know", "rel", "use")]
    t = [np.mean([rate(D[x], k, sub) for x in ("tsn_s1", "tsn_s2", "tsn_s3")]) for k in ("f", "l", "know", "rel", "use")]
    print(f"{dim:9s} n={len(sub):3d} base " + " ".join(f"{v:5.1f}" for v in row) + " | tsn " + " ".join(f"{v:5.1f}" for v in t))
    out[f"dim_{dim}"] = dict(n=len(sub), base=row, tsn_mean=t)
print("\n== pronoun-initial second fragment (base) ==")
for flag in (True, False):
    sub = [q for q in qs if D["base"][q]["pron2"] == flag]
    print(f"pron2={flag!s:5s} n={len(sub):3d} seg_first {rate(D['base'],'f',sub):.1f} seg_last {rate(D['base'],'l',sub):.1f} knowing {rate(D['base'],'know',sub):.1f}")
print("\n== TSI vs LM mean (descriptive): d_using - d_knowing, and with rel ==")
L = ("lm", "lm_s2")
for t in ("tsn_s1", "tsn_s2", "tsn_s3"):
    du = rate(D[t], "use", qs) - np.mean([rate(D[l], "use", qs) for l in L])
    dk = rate(D[t], "know", qs) - np.mean([rate(D[l], "know", qs) for l in L])
    dr = rate(D[t], "rel", qs) - np.mean([rate(D[l], "rel", qs) for l in L])
    print(f"{t}: d_using {du:+.1f} d_knowing {dk:+.1f} -> {du-dk:+.1f} | d_rel {dr:+.1f} -> d_using - d_rel {du-dr:+.1f}")
T = ("tsn_s1", "tsn_s2", "tsn_s3")
f = lambda s: np.mean([(rate(D[t], "use", s) - rate(D["base"], "use", s)) - (rate(D[t], "rel", s) - rate(D["base"], "rel", s)) for t in T])
print(f"pooled (vs base) d_using - d_rel: {f(qs):+.1f} {boot_pairs(qs, pair, f)}")
fl = lambda s: np.mean([(rate(D[t], "use", s) - np.mean([rate(D[l], "use", s) for l in L])) - (rate(D[t], "know", s) - np.mean([rate(D[l], "know", s) for l in L])) for t in T])
print(f"pooled (vs LM mean) d_using - d_knowing: {fl(qs):+.1f} {boot_pairs(qs, pair, fl)}")
json.dump(out, open("outputs/segknow/posthoc.json", "w"), indent=1)
