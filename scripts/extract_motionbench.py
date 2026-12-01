"""Stage 17: frames for MotionBench dev (QA with public answers). One pickle per QA uid in data/frames/motionbench,
same format as extract_frames.py ({n_frames, fps, frames: {N: [jpeg bytes]}}), N uniformly sampled frames
(segment centres) over the QA's [start, end] window in seconds when it has one (a window shorter than 1 s is
widened to 1 s around its centre), else over the whole video. n_frames counts the frames of the window, so the
model's timestamps start at the window start. Prints counts only (stage-17 blind rule).
usage: extract_motionbench.py [--budgets 8,16] [--workers 4]"""
import argparse, glob, io, json, math, os, pickle, sys
from multiprocessing import Pool
import av
from PIL import Image

RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw", "motionbench")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "frames", "motionbench")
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


def job(args):
    uid, path, start, end, budgets = args
    out = os.path.join(OUT, f"{uid}.pkl")
    if os.path.exists(out):
        return "skip"
    try:
        c = av.open(path); s = c.streams.video[0]; s.thread_type = "AUTO"
        fps = float(s.average_rate) if s.average_rate else 30.0
        frames = [fr for fr in c.decode(s)]
        c.close()
        n_all = len(frames)
        if start is not None and end is not None:
            a, b = float(start), float(end)
            if b - a < 1.0:
                mid = (a + b) / 2; a, b = mid - 0.5, mid + 0.5
            i0 = max(0, min(n_all - 1, int(math.floor(a * fps))))
            i1 = max(i0 + 1, min(n_all, int(math.ceil(b * fps))))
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
    files = {os.path.basename(p): p for p in glob.glob(os.path.join(RAW, "MotionBench", "*", "*"))}
    rows = [json.loads(l) for l in open(os.path.join(RAW, "MotionBench", "video_info.meta.jsonl"), encoding="utf-8")]
    jobs, miss = [], 0
    for r in rows:
        for q in r.get("qa") or []:
            if q.get("answer") in (None, "", "NA"):
                continue
            p = files.get(os.path.basename(r["video_path"]))
            if p is None:
                miss += 1; continue
            jobs.append((q["uid"], p, q.get("start"), q.get("end"), budgets))
    print(f"jobs {len(jobs)}, missing videos {miss}", flush=True)
    from collections import Counter
    res = Counter()
    with Pool(a.workers) as pool:
        for k, r_ in enumerate(pool.imap_unordered(job, jobs, chunksize=4)):
            res[r_.split()[0]] += 1
            if k % 500 == 0:
                print(k, dict(res), flush=True)
    print("DONE", dict(res), flush=True)


if __name__ == "__main__":
    main()
