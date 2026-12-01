"""Stage 17: frames for TVBench (9 tasks; Action Antonym has no public videos and is left out, as in ORDO).
Videos are decoded straight from the downloaded zips. One pickle per item in data/frames/tvbench named
<task>__<index in the task json>, same format as extract_frames.py. N uniformly sampled frames (segment
centres) over [start, end] seconds when the item has them (action_localization, action_sequence; the MVBench
convention TVBench inherits), else over the whole video. Prints counts only (stage-17 blind rule).
usage: extract_tvbench.py [--budgets 8,16] [--workers 4]"""
import argparse, glob, io, json, math, os, pickle, zipfile
from multiprocessing import Pool
import av
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW = os.path.join(ROOT, "data", "raw", "tvbench")
OUT = os.path.join(ROOT, "data", "frames", "tvbench")
TASKS = ["action_count", "action_localization", "action_sequence", "egocentric_sequence", "moving_direction",
         "object_count", "object_shuffle", "scene_transition", "unexpected_action"]
MAXPIX = 460 * 460


def sample_idx(n, N):
    return [min(n - 1, int((i + 0.5) * n / N)) for i in range(N)]


def enc(fr):
    im = fr.to_image()
    w, h = im.size
    if w * h > MAXPIX:
        sc = math.sqrt(MAXPIX / (w * h))
        im = im.resize((max(1, round(w * sc)), max(1, round(h * sc))), Image.BICUBIC)
    b = io.BytesIO(); im.convert("RGB").save(b, format="JPEG", quality=92)
    return b.getvalue()


def index():
    """(task, video path as in the json) -> (zip file, member name), matched by path suffix."""
    idx = {}
    for t in TASKS:
        zips = sorted(glob.glob(os.path.join(RAW, "video", t + ".zip")) + glob.glob(os.path.join(RAW, "video", t, "*.zip")))
        for zp in zips:
            for mname in zipfile.ZipFile(zp).namelist():
                if mname.lower().endswith((".mp4", ".webm", ".mkv", ".avi", ".mov")) and "__MACOSX" not in mname:
                    parts = mname.replace("\\", "/").split("/")
                    for k in range(len(parts)):        # every suffix of the member path
                        idx.setdefault((t, "/".join(parts[k:])), (zp, mname))
    return idx


def job(args):
    key, zp, mname, start, end, budgets = args
    out = os.path.join(OUT, f"{key}.pkl")
    if os.path.exists(out):
        return "skip"
    try:
        data = zipfile.ZipFile(zp).read(mname)
        c = av.open(io.BytesIO(data)); s = c.streams.video[0]; s.thread_type = "AUTO"
        fps = float(s.average_rate) if s.average_rate else 30.0
        frames = [fr for fr in c.decode(s)]
        c.close()
        if start is not None and end is not None:
            i0 = max(0, min(len(frames) - 1, int(math.floor(float(start) * fps))))
            i1 = max(i0 + 1, min(len(frames), int(math.ceil(float(end) * fps))))
            frames = frames[i0:i1]
        n = len(frames)
        rec = {"n_frames": n, "fps": fps, "frames": {N: [enc(frames[i]) for i in sample_idx(n, N)] for N in budgets}}
        with open(out, "wb") as f:
            pickle.dump(rec, f)
        return "ok"
    except Exception as e:
        return f"ERR {type(e).__name__}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", default="8,16")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    budgets = [int(x) for x in a.budgets.split(",")]
    os.makedirs(OUT, exist_ok=True)
    idx = index()
    jobs, miss = [], {}
    for t in TASKS:
        rows = json.load(open(os.path.join(RAW, "json", f"{t}.json"), encoding="utf-8"))
        for i, r in enumerate(rows):
            hit = idx.get((t, r["video"])) or idx.get((t, os.path.basename(r["video"])))
            if hit is None:
                miss[t] = miss.get(t, 0) + 1; continue
            jobs.append((f"{t}__{i}", hit[0], hit[1], r.get("start"), r.get("end"), budgets))
    print(f"jobs {len(jobs)}, missing per task {miss}", flush=True)
    from collections import Counter
    res = Counter()
    with Pool(a.workers) as pool:
        for k, r_ in enumerate(pool.imap_unordered(job, jobs, chunksize=2)):
            res[r_.split()[0]] += 1
            if k % 300 == 0:
                print(k, dict(res), flush=True)
    print("DONE", dict(res), flush=True)


if __name__ == "__main__":
    main()
