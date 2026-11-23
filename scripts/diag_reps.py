"""H1/H2 diagnostic: last-slot representation r(U) for every slot permutation and every drop-one
positive. Reports cosine similarity to the anchor grouped by normalised Kendall distance and by
whether the last slot is unchanged ("history-only") or replaced ("content-changed").
usage: diag_reps.py --out outputs/diag/<name> [--adapter dir] [--store tempcompass] [--n 150]"""
import argparse, itertools, json, os, sys, glob, random
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vtc.core import VTModel, load_feats, Capture, last_slot_positions, FEATS, MODEL_TAG

def kn(p):
    K = len(p); return 2 * sum(p[i] > p[j] for i in range(K) for j in range(i + 1, K)) / (K * (K - 1))

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--adapter", default=None)
ap.add_argument("--store", default="tempcompass"); ap.add_argument("--n", type=int, default=150)
ap.add_argument("--layers", default="21-24"); ap.add_argument("--chunk", type=int, default=8)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
m = VTModel(vision_on_gpu=False)
if a.adapter:
    from peft import PeftModel
    m.model = PeftModel.from_pretrained(m.model, a.adapter).merge_and_unload(); m.model.eval()
lo, hi = map(int, a.layers.split("-"))
cap = Capture([m.model.model.language_model.layers[i - 1] for i in range(lo, hi + 1)])
vids = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(FEATS, MODEL_TAG, f"{a.store}_f8", "*.pt")))
random.Random(0).shuffle(vids); vids = vids[:a.n]
rows = []
for k, vid in enumerate(vids):
    enc = load_feats(MODEL_TAG, a.store, vid, 8)
    T, H, W = enc["grid"]; n = H * W // 4
    perms = list(itertools.permutations(range(T)))           # includes identity (anchor)
    drops = [[s for s in range(T) if s != d] for d in range(T - 1)]
    variants = [list(p) for p in perms] + drops
    reps = []
    for c0 in range(0, len(variants), a.chunk):
        ch = variants[c0:c0 + a.chunk]
        ids_l, f_l, g_l, pos_l = [], [], [], []
        for order in ch:
            feats, ts, grid = m.video_variant(enc, order)
            prefix, _ = m.split_prefix(m.prompt_text("Q", ts, n))
            ids = m.ids(prefix); ids_l.append(ids); f_l.append(feats); g_l.append(list(grid))
            pos_l.append(last_slot_positions(ids, m.video_token_id, n))
        L = max(map(len, ids_l))
        inp = torch.zeros((len(ch), L), dtype=torch.long, device=m.device); att = torch.zeros_like(inp)
        for b, x in enumerate(ids_l):
            inp[b, :len(x)] = torch.tensor(x, device=m.device); att[b, :len(x)] = 1
        cap.start(torch.tensor(pos_l, device=m.device))
        with torch.no_grad():
            m.model.model(input_ids=inp, attention_mask=att, **m.mm_kwargs(f_l, g_l, inp))
        reps.append(cap.take())
    R = F.normalize(torch.cat(reps, 0), dim=-1)
    anc = R[0]
    sims = (R @ anc).tolist()
    for i, p in enumerate(perms[1:], start=1):
        rows.append(dict(vid=vid, kind="neg", perm=p, kn=kn(p), last_fixed=p[-1] == T - 1, cos=sims[i]))
    for j, d in enumerate(range(T - 1)):
        rows.append(dict(vid=vid, kind="pos", drop=d, cos=sims[len(perms) + j]))
    if k % 25 == 0:
        print(k, flush=True)
json.dump(rows, open(os.path.join(a.out, "rows.json"), "w"))
# summary
import collections
def mean(x): return float(np.mean(x)) if x else float("nan")
neg = [r for r in rows if r["kind"] == "neg"]; pos = [r for r in rows if r["kind"] == "pos"]
summ = {"pos_1mcos": mean([1 - r["cos"] for r in pos])}
for lf in (True, False):
    for b in sorted({round(r["kn"], 3) for r in neg}):
        xs = [1 - r["cos"] for r in neg if r["last_fixed"] == lf and round(r["kn"], 3) == b]
        if xs:
            summ[f"{'hist' if lf else 'cont'}_kn{b:.3f}_1mcos(n={len(xs)})"] = mean(xs)
hard = [r for r in neg if 0 < r["kn"] <= 0.5]
summ["hard_hist_1mcos"] = mean([1 - r["cos"] for r in hard if r["last_fixed"]])
summ["hard_cont_1mcos"] = mean([1 - r["cos"] for r in hard if not r["last_fixed"]])
# per-video: fraction of hard negatives less similar to anchor than the (mean) positive
fr = collections.defaultdict(list)
for v in {r["vid"] for r in rows}:
    ps = mean([r["cos"] for r in pos if r["vid"] == v])
    for r in hard:
        if r["vid"] == v:
            fr["hist" if r["last_fixed"] else "cont"].append(r["cos"] < ps)
summ["hard_hist_frac_below_pos"] = mean(fr["hist"]); summ["hard_cont_frac_below_pos"] = mean(fr["cont"])
json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
