"""Precompute frozen vision-encoder features (per temporal slot) for every video in a frame store.
LoRA is applied to the LLM only, so these features are shared by every model variant we compare.
usage: encode_feats.py <store> <N> [--list ids.txt]"""
import argparse, os, sys, glob, time, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vtc.core import VTModel, load_video, feat_path, FRAMES
ap = argparse.ArgumentParser(); ap.add_argument("store"); ap.add_argument("N", type=int)
ap.add_argument("--list", default=None); ap.add_argument("--model", default=os.environ.get("VTC_MODEL", "Qwen/Qwen3.5-2B"))
ap.add_argument("--reverse", type=int, default=0, help="frame-level reversal (also reverses order inside each 2-frame slot); clock stays increasing")
a = ap.parse_args()
tag = a.model.split("/")[-1]
store_out = a.store + ("_rev" if a.reverse else "")
vids = [os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(FRAMES, a.store, "*.pkl"))]
if a.list:
    keep = set(open(a.list, encoding="utf-8").read().split()); vids = [v for v in vids if v in keep]
todo = [v for v in sorted(vids) if not os.path.exists(feat_path(tag, store_out, v, a.N))]
print(a.store, a.N, "todo", len(todo), "of", len(vids), flush=True)
m = VTModel(a.model, llm_on_gpu=False, vision_on_gpu=True)
os.makedirs(os.path.dirname(feat_path(tag, store_out, "x", a.N)), exist_ok=True)
t0 = time.time()
for k, v in enumerate(todo):
    arr, idx, fps = load_video(a.store, v, a.N)
    if a.reverse:
        arr = arr[::-1].copy()
    enc = m.encode(arr, idx, fps)
    torch.save(enc, feat_path(tag, store_out, v, a.N))
    if k % 200 == 0:
        print(k, f"{(time.time()-t0)/60:.1f} min", flush=True)
print("DONE", a.store, a.N, flush=True)
