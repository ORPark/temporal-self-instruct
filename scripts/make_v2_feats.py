"""Stage 18b (TSI-V2) inputs: two clips of one TSI video laid out like the Vinoground 8-frame concat input.

Stage 18 trained V on two 4-slot clips with no separator; a Vinoground 8-frame input gives each segment 3-4 frames
(1.5-2 slots) and catches the black separator frame in 60% of videos (position 3: 36%, 4: 17%, measured 12-03).
Here each clip is rebuilt from the video's own 8 sampled frames (TSI halves = frames 0-3 and 4-7):
  4-frame clip: original [0, 2, 4, 6], swapped [4, 6, 0, 2]
  3-frame clip: original [1, 4, 6] or [0, 2, 5] (fixed per video by crc32), swapped = second-half frames first
Layouts (8 frames, ViT temporal patch 2 -> 4 slots):
  mid : clipA(4) + clipB(4)
  k3  : clipA(3) + black + clipB(4)
  k4  : clipA(4) + black + clipB(3)
  k3g, k4g: as k3, k4 with a mid-gray (128) separator (stage 18c, layout-randomized TSI-V)
Each layout is encoded with the first clip original (_t) and with the first clip swapped (_s): 10 inputs per video.
The clock is the video's original sample clock (increasing), as for the Vinoground concat features.
Output: data/feats/<model>/nextqa_v2_f8/<vid>__<layout>_<t|s>.pt
usage: make_v2_feats.py [--limit N] [--store nextqa_v2] [--cpu]"""
import argparse, os, sys, time, zlib
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vtc.core import VTModel, load_video, feat_path, MODEL_TAG
from probe_v import tsi_pool

LAYOUTS = {"mid": (4, None, 4), "k3": (3, "black", 4), "k4": (4, "black", 3),
           "k3g": (3, "gray", 4), "k4g": (4, "gray", 3)}
SEP = {"black": 0, "gray": 128}


def clip(n, original, vid):
    if n == 4:
        h1, h2 = [0, 2], [4, 6]
    else:
        h1, h2 = ([1], [4, 6]) if zlib.crc32(vid.encode()) % 2 == 0 else ([0, 2], [5])
    return h1 + h2 if original else h2 + h1


def frame_order(layout, first_original, vid):
    nA, sep, nB = LAYOUTS[layout]
    A = clip(nA, first_original, vid)
    B = clip(nB, not first_original, vid)
    return A + ([sep] if sep else []) + B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--store", default="nextqa_v2")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    vids = sorted(tsi_pool())
    if a.limit:
        vids = vids[:a.limit]
    m = VTModel(llm_on_gpu=False, vision_on_gpu=not a.cpu)
    os.makedirs(os.path.dirname(feat_path(MODEL_TAG, a.store, "x", 8)), exist_ok=True)
    t0, n_new = time.time(), 0
    for i, vid in enumerate(vids):
        outs = {(lay, ft): feat_path(MODEL_TAG, a.store, f"{vid}__{lay}_{'t' if ft else 's'}", 8)
                for lay in LAYOUTS for ft in (True, False)}
        if all(os.path.exists(p) for p in outs.values()):
            continue
        arr, idx, fps = load_video("nextqa", vid, 8)
        for (lay, ft), p in outs.items():
            if os.path.exists(p):
                continue
            order = frame_order(lay, ft, vid)
            assert len(order) == 8, (lay, order)
            seq = np.stack([np.full_like(arr[0], SEP[k]) if isinstance(k, str) else arr[k] for k in order])
            torch.save(m.encode(seq, idx, fps), p)
            n_new += 1
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(vids)} videos, {n_new} inputs, {time.time() - t0:.0f}s", flush=True)
    print("DONE", len(vids), "videos", n_new, "new inputs", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
