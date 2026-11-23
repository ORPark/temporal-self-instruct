"""Temporal-to-Static Decomposition probes: for every event parsed from order/change options, ask the
model a static yes/no question on the first half (slots [0..T/2)) and the second half of the video:
z(E|H) = log p(yes) - log p(no). Saved per item; combined offline in analysis.

usage: tsd_probe.py --out outputs/eval/base_tsd [--adapter dir] [--frames 8] [--benches tempcompass,vinoground]"""
import argparse, json, os, re, sys, time
from collections import defaultdict
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vtc.core import VTModel, load_feats, MODEL_TAG
from vtc.benchmarks import LOADERS, _OPT_RE
from vtc.decompose import parse_pair

AUX = re.compile(r"^(does|do|did|is|are|was|were|has|have|can)\s+", re.I)


def clean_event(e):
    e = AUX.sub("", e.strip().rstrip("?"))
    e = re.sub(r"\s+in the video$", "", e, flags=re.I)
    return e.strip()


def item_pairs(it):
    """list (per option, or one for yes/no) of (early, late) event pairs or None; None if not usable."""
    q = it["question"]
    if it["sub"] == "yn":
        p = parse_pair(q.split("\n")[0].rstrip("?"))
        pairs = [p]
    else:
        opts = [m.group(2) for m in _OPT_RE.finditer(q)]
        pairs = [parse_pair(o) for o in opts]
    out = []
    for p in pairs:
        if p is None:
            out.append(None); continue
        a, b = clean_event(p[0]), clean_event(p[1])
        out.append((a, b) if len(a.split()) >= 2 and len(b.split()) >= 2 else None)
    if it["sub"] == "yn":
        return out if out[0] is not None else None
    return out if sum(x is not None for x in out) >= 2 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--benches", default="tempcompass,vinoground")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    m = VTModel(vision_on_gpu=False)
    if a.adapter:
        from peft import PeftModel
        m.model = PeftModel.from_pretrained(m.model, a.adapter).merge_and_unload(); m.model.eval()
    for bench in a.benches.split(","):
        path = os.path.join(a.out, f"{bench}_f{a.frames}.jsonl")
        done = {json.loads(l)["qid"] for l in open(path, encoding="utf-8")} if os.path.exists(path) else set()
        byvid = defaultdict(list)
        for it in LOADERS[bench]():
            if it["qid"] in done:
                continue
            pr = item_pairs(it)
            if pr is not None:
                byvid[(it["store"], it["vid"])].append((it, pr))
        t0 = time.time()
        with open(path, "a", encoding="utf-8") as fo:
            for k, ((store, vid), its) in enumerate(sorted(byvid.items())):
                enc = load_feats(MODEL_TAG, store, vid, a.frames)
                T = enc["grid"][0]
                halves = [list(range(T // 2)), list(range(T // 2, T))]
                events = sorted({e for _, pr in its for p in pr if p for e in p})
                qs = [f"Does this video show the following: {e}? Answer yes or no." for e in events]
                z = {}
                for h, order in enumerate(halves):
                    sc, _ = m.score_options(enc, qs, [[["yes", "Yes"], ["no", "No"]]] * len(qs), order=order)
                    for e, s in zip(events, sc):
                        z[(e, h)] = s[0] - s[1]
                for it, pr in its:
                    tsd = [None if p is None else (z[(p[0], 0)] - z[(p[0], 1)]) + (z[(p[1], 1)] - z[(p[1], 0)]) for p in pr]
                    fo.write(json.dumps({"qid": it["qid"], "pairs": pr, "tsd": tsd}) + "\n")
                if k % 100 == 0:
                    print(bench, k, len(byvid), f"{(time.time()-t0)/60:.1f} min", flush=True)
        print("DONE", bench, flush=True)


if __name__ == "__main__":
    main()
