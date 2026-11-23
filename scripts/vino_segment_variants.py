"""Vinoground video-score only: build segment-level counterfactuals of the concatenated videos
(two clips separated by a 2-second black frame, as stated in the question) and encode them.
  segswap : second clip, black, first clip    -> answer letter flips (position-bias debiasing)
  segrev  : each clip reversed in place       -> order counterfactual for TCD that keeps clip positions
The boundary is the darkest sampled frame if it is near-black, else the midpoint.
usage: vino_segment_variants.py [N=8]"""
import glob, io, os, pickle, sys
import numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vtc.core import VTModel, FRAMES, MAX_PIX, FACTOR, feat_path, sample_idx, MODEL_TAG
import math

N = int(sys.argv[1]) if len(sys.argv) > 1 else 8
m = VTModel(llm_on_gpu=False, vision_on_gpu=True)
src = os.path.join(FRAMES, "vinoground_concat")
stats = {"black": 0, "mid": 0}
for f in sorted(glob.glob(os.path.join(src, "*.pkl"))):
    vid = os.path.splitext(os.path.basename(f))[0]
    outs = {k: feat_path(MODEL_TAG, f"vinoground_concat_{k}", vid, N) for k in ("segswap", "segrev")}
    if all(os.path.exists(p) for p in outs.values()):
        continue
    rec = pickle.load(open(f, "rb"))
    imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in rec["frames"][N]]
    lum = [np.asarray(im.convert("L")).mean() for im in imgs]
    k = int(np.argmin(lum))
    if lum[k] < 8 and 0 < k < N - 1:
        seg1, blk, seg2 = list(range(k)), [k], list(range(k + 1, N)); stats["black"] += 1
    else:
        seg1, blk, seg2 = list(range(N // 2)), [], list(range(N // 2, N)); stats["mid"] += 1
    orders = {"segswap": seg2 + blk + seg1, "segrev": seg1[::-1] + blk + seg2[::-1]}
    w, h = imgs[0].size
    sc = min(1.0, math.sqrt(MAX_PIX / (w * h)))
    hb, wb = max(FACTOR, int(h * sc // FACTOR) * FACTOR), max(FACTOR, int(w * sc // FACTOR) * FACTOR)
    arr0 = np.stack([np.asarray(im.resize((wb, hb), Image.BICUBIC)) for im in imgs])
    idx = sample_idx(rec["n_frames"], N); fps = rec.get("fps") or 30.0
    for name, order in orders.items():
        enc = m.encode(arr0[order].copy(), idx, fps)   # clock stays increasing
        os.makedirs(os.path.dirname(outs[name]), exist_ok=True)
        torch.save(enc, outs[name])
print("DONE", stats, flush=True)
