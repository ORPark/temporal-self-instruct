"""Stage 15 arm O (synthetic object motion): a coloured shape is drawn onto every training-pool video and moved,
scaled or rotated from slot to slot; the frames are then encoded with the frozen vision encoder like any video.

Design (fixed before any training result; follows arm M, but the motion belongs to one object, not the view):
  - The object's state is constant inside a slot (both frames of a 2-frame slot) and changes only between
    slots, so the motion exists only in the slot order. Under slot reversal the move reverses exactly.
  - One family per video (crc32 of the id mod 4): horiz (move_left / move_right), vert (move_up / move_down),
    scale (grow / shrink), rot (rot_cw / rot_ccw). Both directions and a time-even `still` variant (the
    object frozen at the path's midpoint state) are drawn on the same frames, so all three share the static
    content. The background is the original video playing forward in every variant.
  - Object appearance comes from a second hash of the id: colour in {red, blue, green, yellow}; shape in
    {circle, square, arrow} (rot always uses the arrow, the only shape whose turn direction is visible).
  - Geometry (fractions of the frame; m = min(H, W)):
      horiz: centre x 0.2 -> 0.8 of W over the 4 slots, y fixed in U(0.3, 0.7) H, size U(0.16, 0.22) m
      vert : centre y 0.2 -> 0.8 of H, x fixed in U(0.3, 0.7) W, size U(0.16, 0.22) m
      scale: size 0.12 -> 0.36 m (grow), centre fixed in U(0.35, 0.65) of each side
      rot  : arrow of size 0.30 m, start angle U(0, 360), +45 degrees per slot (135 in all; clockwise on screen)
  - Drawn at 4x resolution and downsampled (anti-aliasing), solid colour with a black outline.
  - The frames are not cropped or rescaled (unlike arm M), so no blur cue separates synthetic from real.
Output: features data/feats/<model>/nextqa_obj_f8/<vid>__<variant>.pt, metadata outputs/tsi/obj_motion.jsonl
usage: make_obj_motion.py [--limit N] [--preview DIR] [--store NAME --vids a,b --meta PATH]  (--preview writes PNG strips and encodes nothing)"""
import argparse, json, math, os, random, sys, time, zlib
import numpy as np
import torch
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

FAMILIES = {"horiz": ("move_left", "move_right"), "vert": ("move_up", "move_down"),
            "scale": ("grow", "shrink"), "rot": ("rot_cw", "rot_ccw")}
COLORS = {"red": (220, 35, 35), "blue": (35, 85, 230), "green": (35, 170, 70), "yellow": (240, 210, 25)}
SHAPES = ("circle", "square", "arrow")
STORE = "nextqa_obj"
SS = 4   # supersampling factor


def pool_videos():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from train import load_nextqa
    seen, out = set(), []
    for v, _, _ in load_nextqa(1234)[:1200]:      # the TSI caption pool = complement of nextqa_dev
        if v not in seen:
            seen.add(v); out.append(v)
    return sorted(out)


def spec(vid):
    fam = sorted(FAMILIES)[zlib.crc32(vid.encode()) % 4]
    r = random.Random(zlib.crc32((vid + "#obj").encode()))
    color = sorted(COLORS)[r.randrange(len(COLORS))]
    shape = "arrow" if fam == "rot" else SHAPES[r.randrange(len(SHAPES))]
    return {"family": fam, "color": color, "shape": shape, "name": f"{color} {shape}",
            "u": r.uniform(0.3, 0.7), "c": (r.uniform(0.35, 0.65), r.uniform(0.35, 0.65)),
            "size": r.uniform(0.16, 0.22), "a0": r.uniform(0.0, 360.0)}


def states(sp, variant, T=4):
    """per-slot (cx, cy, size, angle): cx, cy as fractions of W, H; size as a fraction of min(H, W)."""
    t = np.linspace(0.0, 1.0, T)
    fam = sp["family"]
    if variant == "still":
        t = np.full(T, 0.5)
    elif variant in ("move_left", "move_up", "shrink", "rot_ccw"):
        t = t[::-1]
    if fam == "horiz":
        return [(0.2 + 0.6 * x, sp["u"], sp["size"], 0.0) for x in t]
    if fam == "vert":
        return [(sp["u"], 0.2 + 0.6 * x, sp["size"], 0.0) for x in t]
    if fam == "scale":
        return [(sp["c"][0], sp["c"][1], 0.12 + 0.24 * x, 0.0) for x in t]
    return [(sp["c"][0], sp["c"][1], 0.30, sp["a0"] + 135.0 * x) for x in t]


ARROW = [(-0.5, -0.1), (0.1, -0.1), (0.1, -0.25), (0.5, 0.0), (0.1, 0.25), (0.1, 0.1), (-0.5, 0.1)]


def draw(frame, shape, color, cx, cy, size, angle):
    H, W, _ = frame.shape
    m = min(H, W)
    ov = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    X, Y, S = cx * W * SS, cy * H * SS, size * m * SS
    lw = max(2 * SS, int(round(0.06 * S)))
    fill = COLORS[color] + (255,)
    if shape == "circle":
        d.ellipse([X - S / 2, Y - S / 2, X + S / 2, Y + S / 2], fill=fill, outline=(0, 0, 0, 255), width=lw)
    else:
        pts = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] if shape == "square" else ARROW
        th = math.radians(angle)       # image y points down, so a positive angle turns clockwise on screen
        P = [(X + S * (x * math.cos(th) - y * math.sin(th)), Y + S * (x * math.sin(th) + y * math.cos(th))) for x, y in pts]
        d.polygon(P, fill=fill, outline=(0, 0, 0, 255), width=lw)
    ov = ov.resize((W, H), Image.LANCZOS)
    img = Image.fromarray(frame).convert("RGBA")
    img.alpha_composite(ov)
    return np.asarray(img.convert("RGB"))


def render(arr, sp, variant):
    N = arr.shape[0]
    st = states(sp, variant, N // 2)
    return np.stack([draw(arr[f], sp["shape"], sp["color"], *st[f // 2]) for f in range(N)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--meta", default="outputs/tsi/obj_motion.jsonl")
    ap.add_argument("--preview", default="", help="write one PNG strip per variant (slot frames side by side) and stop")
    ap.add_argument("--store", default=STORE, help="feature store name (smoke tests use a separate one)")
    ap.add_argument("--vids", default="", help="comma-separated video ids instead of the pool (smoke tests)")
    a = ap.parse_args()
    from vtc.core import load_video, feat_path, MODEL_TAG
    vids = a.vids.split(",") if a.vids else pool_videos()
    if a.limit:
        vids = vids[:a.limit]
    if a.preview:
        os.makedirs(a.preview, exist_ok=True)
        for v in vids:
            sp = spec(v)
            arr, _, _ = load_video("nextqa", v, 8)
            for var in FAMILIES[sp["family"]] + ("still",):
                fr = render(arr, sp, var)[0::2]                 # first frame of each slot
                Image.fromarray(np.concatenate(list(fr), 1)).save(os.path.join(a.preview, f"{v}__{var}.png"))
            print(v, sp, flush=True)
        return
    from vtc.core import VTModel
    done = {json.loads(l)["vid"] for l in open(a.meta, encoding="utf-8")} if os.path.exists(a.meta) else set()
    m = VTModel(llm_on_gpu=False, vision_on_gpu=True)
    os.makedirs(os.path.dirname(feat_path(MODEL_TAG, a.store, "x", 8)), exist_ok=True)
    t0 = time.time()
    with open(a.meta, "a", encoding="utf-8") as fo:
        for k, v in enumerate(vids):
            if v in done:
                continue
            sp = spec(v)
            arr, idx, fps = load_video("nextqa", v, 8)
            variants = FAMILIES[sp["family"]] + ("still",)
            for var in variants:
                enc = m.encode(render(arr, sp, var), idx, fps)
                torch.save(enc, feat_path(MODEL_TAG, a.store, f"{v}__{var}", 8))
            fo.write(json.dumps({"vid": v, "family": sp["family"], "name": sp["name"], "variants": list(variants)}) + "\n")
            if k % 100 == 0:
                fo.flush(); print(k, len(vids), f"{(time.time() - t0) / 60:.1f} min", sp["family"], sp["name"], flush=True)
    print("DONE", f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
