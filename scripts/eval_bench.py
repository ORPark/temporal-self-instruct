"""Evaluate a model (optionally + LoRA adapter) on TempCompass / Vinoground / TOMATO.
Saves per-item option log-likelihoods for each video perturbation so that decoding-time methods
(e.g. temporal contrastive decoding) and order-sensitivity diagnostics are computed offline.

usage: eval_bench.py --out outputs/eval/<name> [--adapter path] [--frames 8] [--perturb orig,rev]
                     [--benches tempcompass,vinoground,tomato] [--limit N]
"""
import argparse, json, os, random, sys, time, zlib
from collections import defaultdict
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vtc.core import VTModel, load_video, load_feats
from vtc.benchmarks import LOADERS, metrics, permute_options


def perm_for(kind, T, vid):
    if kind == "orig":
        return list(range(T))
    if kind == "rev":
        return list(range(T))[::-1]
    if kind == "shuf":  # fixed per-video random non-identity, non-reversal permutation
        rng = random.Random(zlib.crc32(vid.encode()))
        while True:
            p = list(range(T)); rng.shuffle(p)
            if p != list(range(T)) and p != list(range(T))[::-1]:
                return p
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.environ.get("VTC_MODEL", "Qwen/Qwen3.5-2B"))
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--pre_adapters", default="", help="comma list of LoRA adapters merged in order before --adapter (stage 24)")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--perturb", default="orig")
    ap.add_argument("--benches", default="tempcompass,vinoground,tomato")
    ap.add_argument("--limit", type=int, default=0, help="max videos per bench (debug)")
    ap.add_argument("--max_batch", type=int, default=16)
    ap.add_argument("--subs", default="", help="restrict to these sub-tasks, e.g. video")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(0)
    m = VTModel(a.model, vision_on_gpu=False)
    tag = a.model.split('/')[-1]
    if a.pre_adapters:
        from vtc.core import merge_adapters
        m.model = merge_adapters(m.model, a.pre_adapters)
        m.model.eval()
    if a.adapter:
        from peft import PeftModel
        m.model = PeftModel.from_pretrained(m.model, a.adapter).merge_and_unload()
        m.model.eval()
    perts = a.perturb.split(",")
    for bench in a.benches.split(","):
        path = os.path.join(a.out, f"{bench}_f{a.frames}.jsonl")
        done = set()
        if os.path.exists(path):
            done = {json.loads(l)["qid"] for l in open(path, encoding="utf-8")}
        items = [it for it in LOADERS[bench]() if it["qid"] not in done and (not a.subs or it["sub"] in a.subs.split(","))]
        byvid = defaultdict(list)
        for it in items:
            byvid[(it["store"], it["vid"])].append(it)
        keys = sorted(byvid)
        if a.limit:
            keys = keys[:a.limit]
        t0 = time.time()
        with open(path, "a", encoding="utf-8") as fo:
            for k, (store, vid) in enumerate(keys):
                its = byvid[(store, vid)]
                try:
                    enc = load_feats(tag, store, vid, a.frames)
                except FileNotFoundError:
                    print("MISSING", store, vid, flush=True)
                    continue
                T = enc["grid"][0]
                res = {}
                for p in perts:
                    qs = [it["question"] for it in its]
                    if p == "frev":   # frame-level reversal: frames reversed before the vision encoder
                        enc_p = load_feats(tag, store + "_rev", vid, a.frames); order = list(range(T))
                    elif p.startswith("feat_"):  # precomputed counterfactual store, e.g. feat_segswap
                        enc_p = load_feats(tag, store + "_" + p[5:], vid, a.frames); order = list(range(enc_p["grid"][0]))
                    elif p == "optrev":  # same video, option contents in reverse order (labels fixed)
                        enc_p = enc; order = list(range(T))
                        qs = [permute_options(q, list(range(len(it["options"])))[::-1]) or q for q, it in zip(qs, its)]
                    else:
                        enc_p = enc; order = perm_for(p, T, vid)
                    sc, first = m.score_options(enc_p, qs, [it["options"] for it in its], order=order, max_batch=a.max_batch)
                    if p == "optrev":  # map label scores back to original content order
                        sc = [s_[::-1] if permute_options(it["question"], [0] * 0 + list(range(len(it["options"])))[::-1]) else s_
                              for s_, it in zip(sc, its)]
                    res[p] = (sc, first)
                for i, it in enumerate(its):
                    rec = {kk: vv for kk, vv in it.items() if kk not in ("question", "options")}
                    rec["n_opt"] = len(it["options"])
                    rec["opt_first_ids"] = [m.ids(o[0])[0] for o in it["options"]]
                    for p in perts:
                        rec[f"s_{p}"] = res[p][0][i]
                        rec[f"first_{p}"] = res[p][1][i]
                    s = rec["s_orig"] if "s_orig" in rec else rec[f"s_{perts[0]}"]
                    rec["pred"] = max(range(len(s)), key=lambda j: s[j])
                    fo.write(json.dumps(rec) + "\n")
                if k % 50 == 0:
                    el = time.time() - t0
                    print(f"{bench} {k+1}/{len(keys)} videos  {el/60:.1f} min  eta {el/(k+1)*(len(keys)-k-1)/60:.1f} min", flush=True)
        recs = [json.loads(l) for l in open(path, encoding="utf-8")]
        print(bench, json.dumps({k: round(v, 2) for k, v in metrics(recs).items()}), flush=True)
    if a.subs:
        return
    allr = []
    for bench in a.benches.split(","):
        allr += [json.loads(l) for l in open(os.path.join(a.out, f"{bench}_f{a.frames}.jsonl"), encoding="utf-8")]
    summ = {k: round(v, 2) for k, v in metrics(allr).items()}
    json.dump(summ, open(os.path.join(a.out, f"summary_f{a.frames}.json"), "w"), indent=1)
    print("SUMMARY", json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
