"""Stage 17 arm A: a re-implementation of the ORDO curriculum (arXiv 2611.28097, Sec. 3.3 and App. S2) for an
F-frame model. The paper's generator is not released; this follows its written description and marks every
change forced by the frame budget.

Order necessity (paper Def. 1): for every question, the unordered set of frames has the same distribution under
competing labels. Three constructions, as in the paper:
  - time-reversal pairs: speeding up <-> slowing down, left <-> right, approach <-> recede, A starts first <->
    B starts first. The partner clip is the time reverse of the other (directions, spins and starts are drawn
    symmetrically), so the pair satisfies the definition exactly;
  - matched extent: labels without a partner (constant speed, one-way motion, simultaneous start) keep the
    endpoints and the covered interval of the paired labels, so only the spacing of sampled positions differs;
  - uniform coverage: counting clips last 30-32 s whatever the count and use a constant-speed triangle wave.
Appearance, distractors and frame times are drawn independently of the label.

Primitives and shares (paper): speed change 34%, oscillation count 16%, direction 13%, out-and-back trend 13%,
start order 12%, number of movers 12%. Backgrounds: half stills, half procedural textures (paper: Video-MME
stills or textures; here stills come from the NExT-QA training-pool videos, split by video 75/12.5/12.5).
Objects: named coloured balls, regular polygons, textured discs; arrows for spins (the paper does not name the
spinning shape; an arrow avoids rotational symmetry). In 30% of speed, direction, trend and count clips the
target is among 1-3 other balls moving at constant speed; 30% of start-order clips add 1-2 static balls.
Durations 4-12 s (30-32 s for counting); frames are taken at the centre of F equal intervals.
Frame-budget changes: counts run 1..floor(F/5) (the paper: 1..12 at 60-64 frames), so every cycle spans at
least five frames; oscillation-speed clips use max(1, round(F/16)) cycles.
Questions: one multiple-choice question per clip, options in random order, the instruction used by all our
benchmarks ("Answer with the option's letter from the given choices directly."). Three training templates and
one held-out template per type (the paper: 2-5 and 1-3; its wording is not published).
Mode R (stage 17 arm B, real footage; not in the paper): the same order-necessity rules on real NExT-QA pool
footage (F consecutive frames of a 64-frame dense sampling, about 2 fps), played forwards or backwards
independently of the label (as the paper does for its real-footage set):
  - composite (50%): the six primitives drawn over the playing clip instead of a still (no camera items);
  - camera (25%): a crop window moving over the playing clip, speed-change (half) or direction (half) labels;
  - retime (25%): the footage itself re-timed with the speed profiles (speeds up / slows down / constant) or
    played back and forth N times over a fixed span (counting), the paper's real-footage construction.
Output: features data/feats/<model>/<store>_f<F>/<id>.pt, metadata <meta> (one JSON line per clip).
usage: make_ordo.py --mode A|R --frames 16 --n 4000 --split train [--preview DIR] [--store NAME --meta PATH]"""
import argparse, json, math, os, random, sys, time, zlib
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

PRIMS = [("speed", 0.34), ("count", 0.16), ("direction", 0.13), ("trend", 0.13), ("start", 0.12), ("movers", 0.12)]
COLORS = {"red": (215, 40, 40), "blue": (40, 90, 225), "green": (40, 165, 70), "yellow": (240, 205, 30),
          "orange": (245, 135, 30), "purple": (140, 60, 190), "white": (245, 245, 245), "black": (25, 25, 25)}
POLY = {3: "triangle", 4: "square", 5: "pentagon", 6: "hexagon"}
SIZES = [(448, 448), (252, 448), (448, 252), (336, 448)]           # paper frame sizes (H, W)
MAX_PIX, FACTOR, SS = 360 * 360, 32, 3
MC_TAIL = "Answer with the option's letter from the given choices directly."
ARROW = [(-0.5, -0.12), (0.1, -0.12), (0.1, -0.28), (0.5, 0.0), (0.1, 0.28), (0.1, 0.12), (-0.5, 0.12)]

T = {  # (training templates, held-out template); {o} = object name, {a}/{b} = the two objects of start order
    "speed": (["How does the speed of {o} change during the video?", "Over the course of the video, how does {o} move?",
               "Which statement describes the speed of {o}?"], "Describe the change in the speed of {o} across the video."),
    "count": (["How many times does {o} move back and forth?", "How many round trips does {o} make?",
               "Count the back-and-forth cycles of {o}. How many are there?"], "How many complete back-and-forth movements does {o} perform?"),
    "direction": (["In which direction does {o} move?", "Which way is {o} moving?", "What is the direction of the motion of {o}?"],
                  "Where is {o} heading in this video?"),
    "trend": (["Which option describes the motion of {o}?", "How does {o} move over time?", "What path does {o} follow?"],
              "Describe the movement pattern of {o}."),
    "start": (["Which object starts moving first?", "Which of the two objects begins to move earlier?",
               "Which one starts its motion first?"], "Between {a} and {b}, which starts moving first?"),
    "movers": (["How many objects move in this video?", "How many of the objects move at some point?",
                "Count the objects that move. How many are there?"], "How many objects change position during the video?"),
}


def canvas(hw):
    h, w = hw
    sc = min(1.0, math.sqrt(MAX_PIX / (w * h)))
    return max(FACTOR, int(h * sc // FACTOR) * FACTOR), max(FACTOR, int(w * sc // FACTOR) * FACTOR)


def split_of(vid):
    u = zlib.crc32((vid + "#ordo").encode()) % 8
    return "train" if u < 6 else ("heldout" if u == 6 else "test")


def pool_videos():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from train import load_nextqa
    return sorted({v for v, _, _ in load_nextqa(1234)[:1200]})


# ---------------------------------------------------------------- objects and drawing
def new_obj(r, kind=None, avoid=()):
    color = r.choice([c for c in COLORS if c not in avoid])
    kind = kind or r.choices(["ball", "poly", "disc"], [0.5, 0.25, 0.25])[0]
    o = {"kind": kind, "color": color, "size": r.uniform(0.11, 0.16), "angle": r.uniform(0, 360)}
    if kind == "poly":
        o["sides"] = r.choice(list(POLY))
    if kind == "disc":
        o["color2"] = r.choice([c for c in COLORS if c != color])
    if kind == "arrow":
        o["size"] = r.uniform(0.24, 0.32)
    o["name"] = "the " + color + " " + {"ball": "ball", "disc": "disc", "arrow": "arrow"}.get(kind, POLY.get(o.get("sides"), ""))
    return o


def draw_obj(d, o, X, Y, S, ang):
    fill = COLORS[o["color"]] + (255,)
    lw = max(SS, int(0.05 * S))
    if o["kind"] in ("ball", "disc"):
        d.ellipse([X - S / 2, Y - S / 2, X + S / 2, Y + S / 2], fill=fill, outline=(0, 0, 0, 255), width=lw)
        if o["kind"] == "disc":                       # two inner rings in a second colour
            for k, rr in enumerate((0.33, 0.17)):
                c = (COLORS[o["color2"]] if k == 0 else COLORS[o["color"]]) + (255,)
                d.ellipse([X - S * rr, Y - S * rr, X + S * rr, Y + S * rr], fill=c)
        else:                                         # highlight
            d.ellipse([X - S * 0.28, Y - S * 0.32, X - S * 0.08, Y - S * 0.12], fill=(255, 255, 255, 150))
        return
    if o["kind"] == "arrow":
        pts = ARROW
    else:
        n = o["sides"]
        pts = [(0.5 * math.cos(2 * math.pi * k / n - math.pi / 2), 0.5 * math.sin(2 * math.pi * k / n - math.pi / 2)) for k in range(n)]
    th = math.radians(ang)                            # image y points down: positive angle = clockwise on screen
    P = [(X + S * (x * math.cos(th) - y * math.sin(th)), Y + S * (x * math.sin(th) + y * math.cos(th))) for x, y in pts]
    d.polygon(P, fill=fill, outline=(0, 0, 0, 255), width=lw)


def render_frame(bg, objs_states, cam=None):
    """bg: HxWx3 uint8 (or a larger still when cam is a window); objs_states: [(obj, x, y, size, angle)] with x, y
    as fractions of the frame and size as a fraction of min(H, W); cam: (x0, y0, w, h) fractions of the still."""
    H, W = bg.shape[:2] if cam is None else cam[4]
    if cam is not None:
        big = Image.fromarray(bg)
        bw, bh = big.size
        x0, y0, cw, ch = cam[:4]
        img = big.crop((int(x0 * bw), int(y0 * bh), int((x0 + cw) * bw), int((y0 + ch) * bh))).resize((W, H), Image.BICUBIC)
    else:
        img = Image.fromarray(bg)
    if not objs_states:
        return np.asarray(img.convert("RGB"))
    m = min(H, W)
    ov = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for o, x, y, s, a in objs_states:
        draw_obj(d, o, x * W * SS, y * H * SS, s * m * SS, a)
    ov = ov.resize((W, H), Image.LANCZOS)
    img = img.convert("RGBA")
    img.alpha_composite(ov)
    return np.asarray(img.convert("RGB"))


def texture(r, H, W):
    base = np.array(COLORS[r.choice(list(COLORS))], float)
    k = r.choice([4, 6, 8, 12])
    rs = np.random.RandomState(r.randrange(2 ** 31))
    noise = rs.rand(k, k, 3) * 255
    img = Image.fromarray(noise.astype(np.uint8)).resize((W, H), Image.BICUBIC).filter(ImageFilter.GaussianBlur(3))
    a = np.asarray(img, float)
    out = 0.55 * a + 0.45 * base
    if r.random() < 0.4:                              # stripes
        yy, xx = np.mgrid[0:H, 0:W]
        th = r.uniform(0, math.pi)
        out = out * (0.85 + 0.15 * np.sign(np.sin((xx * math.cos(th) + yy * math.sin(th)) / r.uniform(8, 24))))[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def still(r, vids, H, W, scale=1.0):
    from vtc.core import FRAMES
    import pickle, io
    v = r.choice(vids)
    with open(os.path.join(FRAMES, "nextqa", f"{v}.pkl"), "rb") as f:
        rec = pickle.load(f)
    im = Image.open(io.BytesIO(r.choice(rec["frames"][16]))).convert("RGB")
    tw, th = int(W * scale), int(H * scale)
    sw, sh = im.size                                  # cover-crop to the target aspect
    s = max(tw / sw, th / sh)
    im = im.resize((max(tw, int(sw * s + 1)), max(th, int(sh * s + 1))), Image.BICUBIC)
    x0, y0 = (im.size[0] - tw) // 2, (im.size[1] - th) // 2
    return np.asarray(im.crop((x0, y0, x0 + tw, y0 + th))), v


def real_clip(r, vids, H, W, F, scale=1.0, dense=None):
    """F consecutive frames (or the given dense indices) of a 64-frame dense sampling of a pool video, played
    forwards or backwards (50/50, independent of the label), cover-cropped to (H*scale, W*scale)."""
    from vtc.core import FRAMES
    import pickle, io
    v = r.choice(vids)
    with open(os.path.join(FRAMES, "nextqa64", f"{v}.pkl"), "rb") as f:
        rec = pickle.load(f)
    fr = rec["frames"][64]
    if dense is None:
        s0 = r.randint(0, len(fr) - F)
        sel = list(range(s0, s0 + F))
    else:
        sel = dense
    back = r.random() < 0.5
    if back and dense is None:
        sel = sel[::-1]
    tw, th = int(W * scale), int(H * scale)
    out = []
    for i in sel:
        im = Image.open(io.BytesIO(fr[i])).convert("RGB")
        sw, sh = im.size
        sc = max(tw / sw, th / sh)
        im = im.resize((max(tw, int(sw * sc + 1)), max(th, int(sh * sc + 1))), Image.BICUBIC)
        x0, y0 = (im.size[0] - tw) // 2, (im.size[1] - th) // 2
        out.append(np.asarray(im.crop((x0, y0, x0 + tw, y0 + th))))
    return out, v, back, fr


def backgrounds(r, mode, vids, H, W, F, scale=1.0):
    """per-frame backgrounds: mode A = one still or texture for all frames; mode R = a playing real clip."""
    if mode == "R":
        out, v, back, _ = real_clip(r, vids, H, W, F, scale)
        return out, {"bg": v, "bg_dir": "backward" if back else "forward"}
    if scale != 1.0 or r.random() < 0.5:
        img, v = still(r, vids, H, W, scale)
        return [img] * F, {"bg": v}
    return [texture(r, H, W)] * F, {"bg": "texture"}


# ---------------------------------------------------------------- motion helpers
def prof(label, t, g):
    return {"up": t ** g, "down": 1 - (1 - t) ** g, "const": t}[label]


def tri(x):
    f = x - np.floor(x)
    return 1 - np.abs(2 * f - 1)


def line(r, length, margin=0.12, ang=None):
    """start and end points (fractions) of a straight path of the given length (fraction of min side, applied
    per axis), centred at a random point that keeps both ends inside the margin."""
    ang = r.uniform(0, 2 * math.pi) if ang is None else ang
    ux, uy = math.cos(ang) * length / 2, math.sin(ang) * length / 2
    lo_x, hi_x = margin + abs(ux), 1 - margin - abs(ux)
    lo_y, hi_y = margin + abs(uy), 1 - margin - abs(uy)
    cx = r.uniform(lo_x, hi_x) if lo_x < hi_x else 0.5
    cy = r.uniform(lo_y, hi_y) if lo_y < hi_y else 0.5
    return (cx - ux, cy - uy), (cx + ux, cy + uy)


def distractors(r, target, n, t):
    out = []
    avoid = {target["color"]}
    for _ in range(n):
        o = new_obj(r, "ball", avoid); avoid.add(o["color"])
        (x0, y0), (x1, y1) = line(r, r.uniform(0.3, 0.6))
        out.append([(o, x0 + (x1 - x0) * tk, y0 + (y1 - y0) * tk, o["size"], 0.0) for tk in t])
    return out


DIR_ANG = {"right": 0.0, "down": math.pi / 2, "left": math.pi, "up": -math.pi / 2}
DIR_TXT = {"left": "It moves to the left.", "right": "It moves to the right.", "up": "It moves up.", "down": "It moves down."}
CAM_DIR_TXT = {"left": "The camera moves to the left.", "right": "The camera moves to the right.",
               "up": "The camera moves up.", "down": "The camera moves down."}


# ---------------------------------------------------------------- items
def make_item(r, prim, F, split, vids, mode="A", sub=None):
    """Returns (frames uint8 [F, H, W, 3], meta dict). mode A: still or texture backgrounds (the paper);
    mode R: a playing real clip (composite) or a window moving over it (sub="pan", camera items)."""
    H, W = canvas(r.choice(SIZES))
    t = (np.arange(F) + 0.5) / F
    dur = r.uniform(30, 32) if prim == "count" else r.uniform(4, 12)
    info = {}

    def bgs(scale=1.0):
        b, i = backgrounds(r, mode, vids, H, W, F, scale); info.update(i); return b

    def compose(bg_list, tracks):
        return [render_frame(bg_list[k], [tr[k] for tr in tracks]) for k in range(F)]

    def pan_frames(pk_list, ang):
        big = bgs(1.6); L = 0.375
        ux, uy = math.cos(ang) * L / 2, math.sin(ang) * L / 2
        return [render_frame(big[k], [], cam=(0.1875 - ux + 2 * ux * pk, 0.1875 - uy + 2 * uy * pk, 0.625, 0.625, (H, W)))
                for k, pk in enumerate(pk_list)]

    if prim == "speed":
        if sub is None:
            sub = r.choices(["translate", "rotate", "oscillate", "pan"], [0.4, 0.2, 0.2, 0.2 if mode == "A" else 0.0])[0]
        label = r.choice(["up", "down", "const"])
        p = prof(label, t, r.uniform(2.0, 3.0))
        if sub == "pan":
            frames = pan_frames(p, r.uniform(0, 2 * math.pi))
            q_obj = {"o": "the camera"}
            opts = {"up": "The camera speeds up.", "down": "The camera slows down.", "const": "The camera moves at a constant speed."}
        else:
            bg = bgs()
            o = new_obj(r, "arrow" if sub == "rotate" else None)
            q_obj = {"o": o["name"]}
            if sub == "translate":
                (x0, y0), (x1, y1) = line(r, r.uniform(0.5, 0.7))
                st = [(o, x0 + (x1 - x0) * pk, y0 + (y1 - y0) * pk, o["size"], o["angle"]) for pk in p]
            elif sub == "rotate":
                sgn = r.choice([1, -1]); Th = r.uniform(180, 300)
                cx, cy = r.uniform(0.35, 0.65), r.uniform(0.35, 0.65)
                st = [(o, cx, cy, o["size"], o["angle"] + sgn * Th * pk) for pk in p]
            else:                                     # oscillation whose rate follows the profile
                K = max(1, round(F / 16)); horiz = r.random() < 0.5
                a0 = r.uniform(0.25, 0.35); a1 = a0 + r.uniform(0.35, 0.45); c = r.uniform(0.3, 0.7)
                pos = a0 + (a1 - a0) * tri(K * p + r.choice([0.0, 0.5]))
                st = [(o, (pk if horiz else c), (c if horiz else pk), o["size"], o["angle"]) for pk in pos]
            others = distractors(r, o, r.randint(1, 3), t) if (sub == "translate" and r.random() < 0.3) else []
            frames = compose(bg, [st] + others)
            opts = {"up": "It speeds up.", "down": "It slows down.", "const": "It moves at a constant speed."}

    elif prim == "count":
        bg = bgs()
        N = r.randint(1, max(2, F // 5))
        o = new_obj(r); q_obj = {"o": o["name"]}
        horiz = r.random() < 0.5
        a0 = r.uniform(0.15, 0.3); a1 = a0 + r.uniform(0.4, 0.55); c = r.uniform(0.3, 0.7)
        pos = a0 + (a1 - a0) * tri(N * t + r.choice([0.0, 0.5]))
        st = [(o, (pk if horiz else c), (c if horiz else pk), o["size"], o["angle"]) for pk in pos]
        others = distractors(r, o, r.randint(1, 3), t) if r.random() < 0.3 else []
        frames = compose(bg, [st] + others)
        k = r.randint(4, 6); lo = r.randint(max(1, N - k + 1), N)
        opts = {str(v): str(v) for v in range(lo, lo + k)}
        label = str(N); sub = "triangle_wave"

    elif prim == "direction":
        if sub is None:
            sub = r.choices(["translate", "pan", "scale"], [0.5, 0.25 if mode == "A" else 0.0, 0.25])[0]
        if sub == "pan":
            label = r.choice(list(DIR_ANG))
            frames = pan_frames(t, DIR_ANG[label])
            opts = dict(CAM_DIR_TXT); q_obj = {"o": "the camera"}
        else:
            bg = bgs()
            o = new_obj(r); q_obj = {"o": o["name"]}
            if sub == "translate":
                label = r.choice(list(DIR_ANG))
                (x0, y0), (x1, y1) = line(r, r.uniform(0.4, 0.6), ang=DIR_ANG[label])
                st = [(o, x0 + (x1 - x0) * tk, y0 + (y1 - y0) * tk, o["size"], o["angle"]) for tk in t]
                opts = dict(DIR_TXT)
            else:
                label = r.choice(["closer", "away"])
                s0, s1 = (0.08, 0.34) if label == "closer" else (0.34, 0.08)
                cx, cy = r.uniform(0.35, 0.65), r.uniform(0.35, 0.65)
                st = [(o, cx, cy, s0 + (s1 - s0) * tk, o["angle"]) for tk in t]
                opts = {"closer": "It moves toward the camera.", "away": "It moves away from the camera."}
            others = distractors(r, o, r.randint(1, 3), t) if r.random() < 0.3 else []
            frames = compose(bg, [st] + others)

    elif prim == "trend":
        bg = bgs()
        o = new_obj(r); q_obj = {"o": o["name"]}
        horiz = r.random() < 0.5
        a0 = r.uniform(0.15, 0.3); a1 = a0 + r.uniform(0.4, 0.55); c = r.uniform(0.3, 0.7)
        neg, pos_ = ("left", "right") if horiz else ("up", "down")
        label = r.choice([f"{neg}_back", f"{pos_}_back", f"only_{neg}", f"only_{pos_}"])
        path = {f"{neg}_back": a1 - (a1 - a0) * tri(t), f"{pos_}_back": a0 + (a1 - a0) * tri(t),
                f"only_{neg}": a1 - (a1 - a0) * t, f"only_{pos_}": a0 + (a1 - a0) * t}[label]
        st = [(o, (pk if horiz else c), (c if horiz else pk), o["size"], o["angle"]) for pk in path]
        others = distractors(r, o, r.randint(1, 3), t) if r.random() < 0.3 else []
        frames = compose(bg, [st] + others)
        verb = {"left": "to the left", "right": "to the right", "up": "up", "down": "down"}
        opts = {f"{neg}_back": f"It moves {verb[neg]}, then back {verb[pos_]}.",
                f"{pos_}_back": f"It moves {verb[pos_]}, then back {verb[neg]}.",
                f"only_{neg}": f"It moves only {verb[neg]}.", f"only_{pos_}": f"It moves only {verb[pos_]}."}
        sub = "horizontal" if horiz else "vertical"

    elif prim == "start":
        bg = bgs()
        A = new_obj(r, "ball"); B = new_obj(r, "ball", {A["color"]})
        label = r.choice(["A", "B", "same"])
        Dm = r.uniform(0.25, 0.35); gap = r.uniform(0.2, 0.3)
        if label == "same":
            sA = sB = r.uniform(0.05, 0.95 - Dm)
        else:
            s_first = r.uniform(0.05, 0.95 - Dm - gap)
            sA, sB = (s_first, s_first + gap) if label == "A" else (s_first + gap, s_first)
        tracks = []
        for o, s0 in ((A, sA), (B, sB)):
            (x0, y0), (x1, y1) = line(r, r.uniform(0.25, 0.35))
            u = np.clip((t - s0) / Dm, 0, 1)
            tracks.append([(o, x0 + (x1 - x0) * uk, y0 + (y1 - y0) * uk, o["size"], o["angle"]) for uk in u])
        if r.random() < 0.3:
            avoid = {A["color"], B["color"]}
            for _ in range(r.randint(1, 2)):
                s_ = new_obj(r, "ball", avoid); avoid.add(s_["color"])
                tracks.append([(s_, r.uniform(0.15, 0.85), r.uniform(0.15, 0.85), s_["size"], 0.0)] * F)
                tracks[-1] = [tracks[-1][0]] * F
        frames = compose(bg, tracks)
        cap = lambda n: n[0].upper() + n[1:]
        opts = {"A": f"{cap(A['name'])} starts moving first.", "B": f"{cap(B['name'])} starts moving first.",
                "same": "They start moving at the same time."}
        sub = "two_balls"; q_obj = {"a": A["name"], "b": B["name"]}

    else:                                              # movers
        bg = bgs()
        n = r.randint(2, 8); k = r.randint(0, min(4, n))
        avoid, tracks = set(), []
        for j in range(n):
            o = new_obj(r, None, avoid if len(avoid) < len(COLORS) - 1 else ()); avoid.add(o["color"])
            if j < k:
                s0, s1 = {"throughout": (0.0, 1.0), "start": (0.0, 0.4), "end": (0.6, 1.0)}[r.choice(["throughout", "start", "end"])]
                (x0, y0), (x1, y1) = line(r, r.uniform(0.2, 0.35))
                u = np.clip((t - s0) / (s1 - s0), 0, 1)
                tracks.append([(o, x0 + (x1 - x0) * uk, y0 + (y1 - y0) * uk, o["size"] * 0.8, o["angle"]) for uk in u])
            else:
                x, y = r.uniform(0.12, 0.88), r.uniform(0.12, 0.88)
                tracks.append([(o, x, y, o["size"] * 0.8, o["angle"])] * F)
        frames = compose(bg, tracks)
        label = str(k); opts = {str(v): str(v) for v in range(5)}; sub = f"{n}_objects"; q_obj = {}

    return frames, finish(r, prim, sub, label, opts, q_obj, split, F, H, W, dur, t, info, mode)


RT = {  # re-timed real footage (mode R): templates as in T
    "retime_speed": (["How does the speed of the motion in this video change?",
                      "Does the motion in this video speed up, slow down, or keep a constant pace?",
                      "Which statement describes the pace of the motion in the video?"],
                     "Describe how the pace of the motion changes over the video."),
    "retime_count": (["How many times does the scene play back and forth?",
                      "How many back-and-forth repetitions does the footage show?",
                      "Count the back-and-forth cycles of the motion in the video. How many are there?"],
                     "How many times does the motion reverse and return to where it started?"),
}


def make_retime(r, prim, F, split, vids):
    """Real footage re-timed with a speed profile, or played back and forth N times over a fixed span. The
    span is the half of the 64-frame dense sampling whose frame-difference energy is most even, among the
    clips tried; playback direction is drawn independently of the label."""
    H, W = canvas(r.choice(SIZES))
    t = (np.arange(F) + 0.5) / F
    from vtc.core import FRAMES
    import pickle, io
    best = None
    for _ in range(4):                                 # pick steadily moving footage
        v = r.choice(vids)
        with open(os.path.join(FRAMES, "nextqa64", f"{v}.pkl"), "rb") as f:
            fr = pickle.load(f)["frames"][64]
        small = [np.asarray(Image.open(io.BytesIO(b)).convert("L").resize((64, 48)), float) for b in fr]
        diff = np.array([np.abs(small[i + 1] - small[i]).mean() for i in range(len(small) - 1)])
        for w0 in (0, 16, 32):
            d = diff[w0:w0 + 31]
            score = d.mean() / (d.std() + 1e-6) if d.mean() > 2.0 else 0.0
            if best is None or score > best[0]:
                best = (score, v, w0)
    _, v, w0 = best
    span = 31
    if prim == "retime_speed":
        label = r.choice(["up", "down", "const"])
        pos = prof(label, t, r.uniform(2.0, 3.0))
        opts = {"up": "The motion speeds up.", "down": "The motion slows down.", "const": "The motion keeps a constant speed."}
        sub = "profile"
    else:
        N = r.randint(1, max(2, F // 5))
        pos = tri(N * t)                               # out and back N times over the same span
        k = r.randint(4, 6); lo = r.randint(max(1, N - k + 1), N)
        opts = {str(x): str(x) for x in range(lo, lo + k)}
        label = str(N); sub = "back_and_forth"
    back = r.random() < 0.5
    if back:
        pos = 1 - pos
    dense = [int(round(w0 + span * pk)) for pk in pos]
    frames, _, _, _ = real_clip(random.Random(0), [v], H, W, F, dense=dense)
    dur = r.uniform(30, 32) if prim == "retime_count" else r.uniform(4, 12)
    info = {"bg": v, "bg_dir": "backward" if back else "forward", "span": [w0, w0 + span]}
    return frames, finish(r, prim, sub, label, opts, {}, split, F, H, W, dur, t, info, "R", templates=RT[prim])


def finish(r, prim, sub, label, opts, q_obj, split, F, H, W, dur, t, info, mode, templates=None):
    tmpl_train, tmpl_held = templates or T[prim]
    tmpl = tmpl_held if split == "heldout" else r.choice(tmpl_train)
    q_head = tmpl.format(**{"o": "", "a": "", "b": "", **q_obj})
    keys = list(opts)
    r.shuffle(keys)
    q = q_head + "\n" + "".join(f"{'ABCDEFGH'[i]}. {opts[kk]}\n" for i, kk in enumerate(keys)) + MC_TAIL
    return {"prim": prim, "sub": sub, "label": label, "question": q, "answer": "ABCDEFGH"[keys.index(label)],
            "n_opt": len(keys), "dur": round(dur, 2), "F": F, "hw": [H, W], "mode": mode, **info,
            "idx": [int(round(tk * dur * 30)) for tk in t]}


R_PLAN = [("composite", 0.50), ("camera", 0.25), ("retime", 0.25)]


def plan_items(mode, n, r):
    """list of (prim, sub) with the stated shares, shuffled."""
    out = []
    if mode == "A":
        for p, w in PRIMS:
            out += [(p, None)] * int(round(w * n))
    else:
        nc, ncam, nrt = (int(round(w * n)) for _, w in R_PLAN)
        for p, w in PRIMS:
            out += [(p, None)] * int(round(w * nc))
        out += [("speed", "pan")] * (ncam // 2) + [("direction", "pan")] * (ncam - ncam // 2)
        out += [("retime_speed", None)] * int(round(nrt * 0.68)) + [("retime_count", None)] * (nrt - int(round(nrt * 0.68)))
    out = (out + [out[0]] * n)[:n]
    r.shuffle(out)
    return out


def build(r, prim, sub, F, split, vids, mode):
    if prim.startswith("retime"):
        return make_retime(r, prim, F, split, vids)
    return make_item(r, prim, F, split, vids, mode, sub)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="A", choices=["A", "R"])
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--split", default="train", choices=["train", "heldout"])
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--store", default="")
    ap.add_argument("--meta", default="")
    ap.add_argument("--preview", default="", help="write PNG strips (every other frame) and stop; no encoding")
    a = ap.parse_args()
    store = a.store or f"ordo{a.mode}"
    meta_path = a.meta or f"outputs/ordo/{store}_{a.split}_f{a.frames}.jsonl"
    vids = [v for v in pool_videos() if split_of(v) == a.split]
    r = random.Random(a.seed * 1000 + (0 if a.split == "train" else 1) + (0 if a.mode == "A" else 500))
    plan = plan_items(a.mode, a.n, r)
    if a.preview:
        os.makedirs(a.preview, exist_ok=True)
        seen = {}
        for i, (prim, sub) in enumerate(plan):
            key = (prim, sub)
            if seen.get(key, 0) >= 2:
                continue
            seen[key] = seen.get(key, 0) + 1
            fr, mt = build(r, prim, sub, a.frames, a.split, vids, a.mode)
            Image.fromarray(np.concatenate(list(np.stack(fr)[0::2]), 1)).save(
                os.path.join(a.preview, f"{a.mode}_{i:04d}_{prim}_{mt['sub']}_{mt['label']}.png"))
            print(i, json.dumps({k: mt.get(k) for k in ("prim", "sub", "label", "answer", "dur", "hw", "bg", "bg_dir")}),
                  "\n   ", mt["question"].replace("\n", " | "), flush=True)
        return
    from vtc.core import VTModel, feat_path, MODEL_TAG
    import torch
    os.makedirs(os.path.dirname(meta_path), exist_ok=True)
    done = {json.loads(l)["id"] for l in open(meta_path, encoding="utf-8")} if os.path.exists(meta_path) else set()
    m = VTModel(llm_on_gpu=False, vision_on_gpu=True)
    os.makedirs(os.path.dirname(feat_path(MODEL_TAG, store, "x", a.frames)), exist_ok=True)
    t0 = time.time()
    with open(meta_path, "a", encoding="utf-8") as fo:
        for i, (prim, sub) in enumerate(plan):
            fr, mt = build(r, prim, sub, a.frames, a.split, vids, a.mode)   # always draw: ids stay stable on resume
            iid = f"{a.split}_{i:05d}"
            if iid in done:
                continue
            enc = m.encode(np.stack(fr), mt["idx"], 30.0)
            torch.save(enc, feat_path(MODEL_TAG, store, iid, a.frames))
            fo.write(json.dumps({"id": iid, **mt}) + "\n")
            if i % 200 == 0:
                fo.flush(); print(i, a.n, f"{(time.time() - t0) / 60:.1f} min", prim, flush=True)
    print("DONE", f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
