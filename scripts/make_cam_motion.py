"""Stage 15 arm M (synthetic camera motion): for every training-pool video, a camera move is simulated by
cropping a window that changes position (pan, tilt) or size (zoom) from slot to slot, then the frames
are encoded with the frozen vision encoder like any other video.

Design (fixed before any training result):
  - The window is constant inside a slot (both frames of a 2-frame slot use the same crop) and changes
    only between slots, so the motion exists only in the slot order. LoRA trains the LLM only; this is
    the signal it can learn to read. Under slot reversal the move reverses exactly.
  - One family per video (pan / tilt / zoom, chosen by a hash of the video id), and both directions of
    that family are encoded from the same frames, so the two classes share all static content.
  - Window geometry (frames are loaded with a 2x pixel budget, but NExT-QA frames were stored at 360^2, so in
    practice the window is cut from the usual-size frame and upscaled back; same processing for both directions):
      pan / tilt: window 0.7 x 0.7 of the frame, offset moving linearly 0 -> 0.3 of the frame over the
                  4 slots (pan right: window moves right = camera turns right; tilt down: window moves down);
      zoom: centred window, side 1.0 -> 0.6 of the frame over the 4 slots (zoom in), reversed for zoom out.
  - Timestamps are the video's own; content keeps its own forward time in both directions.
Output: features in data/feats/<model>/nextqa_cam_f8/<vid>__<variant>.pt, metadata outputs/tsi/cam_motion.jsonl
usage: make_cam_motion.py [--limit N]"""
import argparse, json, os, sys, time, zlib
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vtc.core import VTModel, load_video, feat_path, MAX_PIX, MODEL_TAG

FAMILIES = {"pan": ("pan_left", "pan_right"), "tilt": ("tilt_up", "tilt_down"), "zoom": ("zoom_in", "zoom_out")}
STORE = "nextqa_cam"


def pool_videos():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from train import load_nextqa
    seen, out = set(), []
    for v, _, _ in load_nextqa(1234)[:1200]:      # the TSI caption pool = complement of nextqa_dev
        if v not in seen:
            seen.add(v); out.append(v)
    return sorted(out)


def windows(variant, T=4):
    """per-slot crop windows (x0, y0, w, h) as fractions of the large frame"""
    t = np.linspace(0.0, 1.0, T)
    if variant.startswith("pan") or variant.startswith("tilt"):
        off = 0.3 * t
        if variant in ("pan_left", "tilt_up"):
            off = off[::-1]
        if variant.startswith("pan"):
            return [(o, 0.15, 0.7, 0.7) for o in off]
        return [(0.15, o, 0.7, 0.7) for o in off]
    side = 1.0 - 0.4 * t
    if variant == "zoom_out":
        side = side[::-1]
    return [((1 - s) / 2, (1 - s) / 2, s, s) for s in side]


def render(big, std_hw, variant):
    N, H, W, _ = big.shape
    hb, wb = std_hw
    win = windows(variant, N // 2)
    out = []
    for f in range(N):
        x0, y0, w, h = win[f // 2]
        box = (int(round(x0 * W)), int(round(y0 * H)), int(round((x0 + w) * W)), int(round((y0 + h) * H)))
        out.append(np.asarray(Image.fromarray(big[f]).crop(box).resize((wb, hb), Image.BICUBIC)))
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--meta", default="outputs/tsi/cam_motion.jsonl")
    ap.add_argument("--pool", choices=("train", "dev"), default="train", help="dev = nextqa_dev videos (stage 30 validation, never trained on)")
    a = ap.parse_args()
    vids = pool_videos()
    if a.pool == "dev":
        from vtc import benchmarks as BM
        dev = sorted({it["vid"] for it in BM.nextqa_dev()})
        assert not set(dev) & set(vids)
        vids = dev
    if a.limit:
        vids = vids[:a.limit]
    done = {json.loads(l)["vid"] for l in open(a.meta, encoding="utf-8")} if os.path.exists(a.meta) else set()
    m = VTModel(llm_on_gpu=False, vision_on_gpu=True)
    os.makedirs(os.path.dirname(feat_path(MODEL_TAG, STORE, "x", 8)), exist_ok=True)
    t0 = time.time()
    with open(a.meta, "a", encoding="utf-8") as fo:
        for k, v in enumerate(vids):
            if v in done:
                continue
            fam = sorted(FAMILIES)[zlib.crc32(v.encode()) % 3]
            std, idx, fps = load_video("nextqa", v, 8)
            big, idx2, _ = load_video("nextqa", v, 8, max_pix=2 * MAX_PIX)
            assert list(idx) == list(idx2)
            for var in FAMILIES[fam]:
                arr = render(big, std.shape[1:3], var)
                enc = m.encode(arr, idx, fps)
                torch.save(enc, feat_path(MODEL_TAG, STORE, f"{v}__{var}", 8))
            fo.write(json.dumps({"vid": v, "family": fam, "variants": list(FAMILIES[fam])}) + "\n")
            if k % 100 == 0:
                fo.flush(); print(k, len(vids), f"{(time.time() - t0) / 60:.1f} min", fam, flush=True)
    print("DONE", f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
