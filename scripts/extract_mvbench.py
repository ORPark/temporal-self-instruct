"""Stage 33: frames for MVBench (OpenGVLab/MVBench), 19 of 20 tasks (fine_grained_pose needs the NTU RGB+D
licence and is left out). Videos are decoded straight from the downloaded zips in --raw. One pickle per item in
data/frames/mvbench19 named <task>__<index in the task json>, same format as extract_tvbench.py. N uniformly
sampled frames (segment centres) over [start, end] seconds when the item has them (the MVBench "bound" tasks),
else over the whole video. episodic_reasoning (TVQA) is stored as 3 fps frame folders, as in MVBench.
Only the needed frames are decoded and kept (long Perception Test videos). Prints counts only (blind rule).
usage: extract_mvbench.py [--raw C:/Users/OFFICE/data_ext/mvbench] [--budgets 8] [--workers 4] [--tasks a,b]"""
import argparse, glob, io, json, math, os, pickle, zipfile
from collections import Counter, defaultdict
from multiprocessing import Pool
import av
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "data", "frames", "mvbench19")
# task -> (zip stem, member prefix as in the official MVBench data_list, frame folder?)
TASKS = {
    "action_sequence": ("star", "star/Charades_v1_480/", False),
    "action_prediction": ("star", "star/Charades_v1_480/", False),
    "action_antonym": ("ssv2_video", "ssv2_video/", False),
    "fine_grained_action": ("Moments_in_Time_Raw", "Moments_in_Time_Raw/videos/", False),
    "unexpected_action": ("FunQA_test", "FunQA_test/test/", False),
    "object_existence": ("clevrer", "clevrer/video_validation/", False),
    "object_interaction": ("star", "star/Charades_v1_480/", False),
    "object_shuffle": ("perception", "perception/videos/", False),
    "moving_direction": ("clevrer", "clevrer/video_validation/", False),
    "action_localization": ("sta", "sta/sta_video/", False),
    "scene_transition": ("scene_qa", "scene_qa/video/", False),
    "action_count": ("perception", "perception/videos/", False),
    "moving_count": ("clevrer", "clevrer/video_validation/", False),
    "moving_attribute": ("clevrer", "clevrer/video_validation/", False),
    "state_change": ("perception", "perception/videos/", False),
    "character_order": ("perception", "perception/videos/", False),
    "egocentric_navigation": ("vlnqa", "vlnqa/", False),
    "episodic_reasoning": ("tvqa", "tvqa/frames_fps3_hq/", True),
    "counterfactual_inference": ("clevrer", "clevrer/video_validation/", False),
}
VID_EXT = (".mp4", ".webm", ".mkv", ".avi", ".mov", ".gif")
MAXPIX = 460 * 460
TVQA_FPS = 3.0


def sample_idx(n, N):
    return [min(n - 1, int((i + 0.5) * n / N)) for i in range(N)]


def enc_img(im):
    w, h = im.size
    if w * h > MAXPIX:
        sc = math.sqrt(MAXPIX / (w * h))
        im = im.resize((max(1, round(w * sc)), max(1, round(h * sc))), Image.BICUBIC)
    b = io.BytesIO(); im.convert("RGB").save(b, format="JPEG", quality=92)
    return b.getvalue()


def zips_for(raw, stem):
    return sorted(glob.glob(os.path.join(raw, "video", stem + ".zip")) + glob.glob(os.path.join(raw, "video", stem, "*.zip")))


def index(raw, tasks):
    """(zip stem, path suffix) -> (zip file, member) for videos; (stem, folder suffix) -> (zip, sorted jpg members)
    for frame folders. Every suffix of the member path is a key, so json paths match with or without prefixes."""
    vids, folders = {}, defaultdict(list)
    for stem in sorted({TASKS[t][0] for t in tasks}):
        for zp in zips_for(raw, stem):
            for m in zipfile.ZipFile(zp).namelist():
                if "__MACOSX" in m:
                    continue
                parts = m.replace("\\", "/").split("/")
                if m.lower().endswith(VID_EXT):
                    for k in range(len(parts)):
                        vids.setdefault((stem, "/".join(parts[k:])), (zp, m))
                elif m.lower().endswith((".jpg", ".jpeg", ".png")) and len(parts) >= 2:
                    for k in range(len(parts) - 1):
                        folders[(stem, "/".join(parts[k:-1]))].append((zp, m))
    return vids, {k: (v[0][0], sorted(x[1] for x in v)) for k, v in folders.items()}


def frames_from_video(data, start, end, budgets):
    c = av.open(io.BytesIO(data)); s = c.streams.video[0]; s.thread_type = "AUTO"
    fps = float(s.average_rate) if s.average_rate else 30.0
    n_all = s.frames or sum(1 for p in c.demux(s) if p.size)
    c.close()
    i0, i1 = 0, n_all
    if start is not None and end is not None:
        i0 = max(0, min(n_all - 1, int(math.floor(float(start) * fps))))
        i1 = max(i0 + 1, min(n_all, int(math.ceil(float(end) * fps))))
    n = i1 - i0
    want = {N: [i0 + j for j in sample_idx(n, N)] for N in budgets}
    need = set(x for v in want.values() for x in v)
    got, last, k = {}, None, -1
    c = av.open(io.BytesIO(data)); s = c.streams.video[0]; s.thread_type = "AUTO"
    for k, fr in enumerate(c.decode(s)):
        if k in need:
            got[k] = enc_img(fr.to_image())
        last = fr
        if k >= max(need):
            break
    c.close()
    if k < max(need):                                  # metadata overcounted frames: reuse the last decoded one
        tail = enc_img(last.to_image())
        for x in need:
            got.setdefault(x, tail)
    return {"n_frames": n, "fps": fps, "frames": {N: [got[x] for x in v] for N, v in want.items()}}


def frames_from_folder(zp, members, start, end, budgets):
    n_all = len(members)
    i0, i1 = 0, n_all
    if start is not None and end is not None:
        i0 = max(0, min(n_all - 1, int(math.floor(float(start) * TVQA_FPS))))
        i1 = max(i0 + 1, min(n_all, int(math.ceil(float(end) * TVQA_FPS))))
    n = i1 - i0
    z = zipfile.ZipFile(zp)
    fr = {}
    for N in budgets:
        fr[N] = [enc_img(Image.open(io.BytesIO(z.read(members[i0 + j])))) for j in sample_idx(n, N)]
    return {"n_frames": n, "fps": TVQA_FPS, "frames": fr}


def job(args):
    key, kind, src, start, end, budgets = args
    out = os.path.join(OUT, f"{key}.pkl")
    if os.path.exists(out):
        return "skip"
    try:
        if kind == "video":
            zp, m = src
            rec = frames_from_video(zipfile.ZipFile(zp).read(m), start, end, budgets)
        else:
            zp, members = src
            rec = frames_from_folder(zp, members, start, end, budgets)
        with open(out, "wb") as f:
            pickle.dump(rec, f)
        return "ok"
    except Exception as e:
        return f"ERR {type(e).__name__}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="C:/Users/OFFICE/data_ext/mvbench")
    ap.add_argument("--budgets", default="8")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--limit", type=int, default=0, help="items per task (smoke test)")
    a = ap.parse_args()
    budgets = [int(x) for x in a.budgets.split(",")]
    tasks = [t for t in TASKS if not a.tasks or t in a.tasks.split(",")]
    os.makedirs(OUT, exist_ok=True)
    vids, folders = index(a.raw, tasks)
    jobs, miss = [], Counter()
    for t in tasks:
        stem, prefix, is_folder = TASKS[t]
        rows = json.load(open(os.path.join(a.raw, "json", f"{t}.json"), encoding="utf-8"))
        for i, r in enumerate(rows[:a.limit or None]):
            v = r["video"].strip("/")
            if is_folder:
                hit = folders.get((stem, (prefix + v).strip("/"))) or folders.get((stem, v))
                kind = "folder"
            else:
                hit = vids.get((stem, prefix + v)) or vids.get((stem, v)) or vids.get((stem, os.path.basename(v)))
                kind = "video"
            if hit is None:
                miss[t] += 1; continue
            jobs.append((f"{t}__{i}", kind, hit, r.get("start"), r.get("end"), budgets))
    print(f"jobs {len(jobs)}, missing per task {dict(miss)}", flush=True)
    res = Counter()
    with Pool(a.workers) as pool:
        for k, r_ in enumerate(pool.imap_unordered(job, jobs, chunksize=2)):
            res[r_.split()[0]] += 1
            if r_.startswith("ERR"):
                res[r_] += 1
            if k % 300 == 0:
                print(k, dict(res), flush=True)
    print("DONE", dict(res), flush=True)


if __name__ == "__main__":
    main()
