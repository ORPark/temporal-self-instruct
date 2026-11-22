"""Decode videos straight from zip / tar.gz archives (no extraction to disk), sample N frames
uniformly (segment centres), resize so H*W <= MAXPIX, store JPEG bytes per video as a pickle.

usage: extract_frames.py <archive> <out_dir> <budgets e.g. 8,16> [--filter substr] [--list file_with_member_names]
"""
import argparse, io, os, pickle, sys, tarfile, zipfile, math
from multiprocessing import Pool
import av
from PIL import Image

MAXPIX = int(os.environ.get("VTC_MAXPIX", 460 * 460))
IDMODE = os.environ.get("VTC_IDMODE", "basename")

def sample_idx(n, N):
    return [min(n - 1, int((i + 0.5) * n / N)) for i in range(N)]

def vid_of(name):
    if IDMODE == "relpath":
        rel = name.split("videos/", 1)[-1]
        return os.path.splitext(rel)[0].replace("/", "__")
    return os.path.splitext(os.path.basename(name))[0]

def process(args):
    name, data, budgets, out_dir = args
    vid = vid_of(name)
    out = os.path.join(out_dir, vid + ".pkl")
    if os.path.exists(out):
        return vid, "skip"
    try:
        c = av.open(io.BytesIO(data))
        s = c.streams.video[0]
        n = s.frames
        if not n or n <= 0:
            n = sum(1 for p in c.demux(s) if p.pts is not None)
            c.close(); c = av.open(io.BytesIO(data)); s = c.streams.video[0]
        s.thread_type = "AUTO"
        want = {N: sample_idx(n, N) for N in budgets}
        need = sorted(set(i for v in want.values() for i in v))
        got, last = {}, None
        ptr = 0
        for i, fr in enumerate(c.decode(s)):
            last = fr
            if ptr < len(need) and i == need[ptr]:
                got[i] = enc(fr)
                while ptr < len(need) and need[ptr] == i:
                    ptr += 1
            if ptr >= len(need):
                break
        real_n = i + 1
        if ptr < len(need):  # metadata over-counted frames: re-map onto real count
            c.close()
            return process_fallback(name, data, budgets, out_dir)
        fps = float(s.average_rate) if s.average_rate else None
        c.close()
        rec = {"n_frames": n, "fps": fps, "frames": {N: [got[i] for i in want[N]] for N in budgets}}
        with open(out, "wb") as f:
            pickle.dump(rec, f)
        return vid, "ok"
    except Exception as e:
        return vid, f"ERR {type(e).__name__}: {e}"

def process_fallback(name, data, budgets, out_dir):
    vid = vid_of(name)
    c = av.open(io.BytesIO(data)); s = c.streams.video[0]
    fps = float(s.average_rate) if s.average_rate else None
    frames = [enc(fr) for fr in c.decode(s)]
    n = len(frames)
    rec = {"n_frames": n, "fps": fps, "frames": {N: [frames[i] for i in sample_idx(n, N)] for N in budgets}}
    with open(os.path.join(out_dir, vid + ".pkl"), "wb") as f:
        pickle.dump(rec, f)
    return vid, "ok(fallback)"

def enc(fr):
    im = fr.to_image()
    w, h = im.size
    if w * h > MAXPIX:
        sc = math.sqrt(MAXPIX / (w * h))
        im = im.resize((max(1, round(w * sc)), max(1, round(h * sc))), Image.BICUBIC)
    b = io.BytesIO(); im.convert("RGB").save(b, format="JPEG", quality=92)
    return b.getvalue()

def iter_members(archive, flt, allow):
    exts = (".mp4", ".webm", ".mkv", ".avi", ".mov")
    ok = lambda n: n.lower().endswith(exts) and "__MACOSX" not in n and (not flt or flt in n) and (allow is None or n in allow or os.path.basename(n) in allow)
    if archive.endswith(".zip"):
        z = zipfile.ZipFile(archive)
        for n in z.namelist():
            if ok(n):
                yield n, z.read(n)
    else:
        with tarfile.open(archive, "r|gz") as t:
            for m in t:
                if m.isfile() and ok(m.name):
                    yield m.name, t.extractfile(m).read()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("archive"); ap.add_argument("out_dir"); ap.add_argument("budgets")
    ap.add_argument("--filter", default=None); ap.add_argument("--list", default=None)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    budgets = [int(x) for x in a.budgets.split(",")]
    allow = set(open(a.list, encoding="utf-8").read().split()) if a.list else None
    gen = ((n, d, budgets, a.out_dir) for n, d in iter_members(a.archive, a.filter, allow))
    cnt = {"ok": 0, "skip": 0, "err": 0}
    with Pool(a.workers) as p:
        for k, (vid, st) in enumerate(p.imap_unordered(process, gen, chunksize=1)):
            key = "ok" if st.startswith("ok") else ("skip" if st == "skip" else "err")
            cnt[key] += 1
            if key == "err":
                print(vid, st, flush=True)
            if k % 200 == 0:
                print(k, cnt, flush=True)
    print("FINAL", cnt, flush=True)
