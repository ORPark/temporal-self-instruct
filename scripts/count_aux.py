"""Exact per-run counts of auxiliary samples (TSI event QA vs motion QA), by replaying train.py's sampling
stream offline (no model, no GPU). Valid for runs whose only rng consumers are the TSI / motion branches
(lam = 0, ans_lam = 0, swap_lam = 0, aot_lam = 0); refuses otherwise.
Consistency check: for every logged window in log.jsonl, the replay must have >= 1 motion (tsi) sample
exactly when the window logged a "motion" ("tsi") key.

Also prints the sample-weighted decision-token loss per training phase (steps 1-50 / 51-100 / 101-150):
window mean x answer tokens (3 = "<answer><|im_end|>" + newline), weighted by the replayed sample count.
Chance for the binary decision is ln 2 = 0.693.

usage: count_aux.py outputs/train/comp [outputs/train/comp_clean ...]"""
import importlib.util, json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from vtc.motion_qa import valid_label  # noqa: E402

spec = importlib.util.spec_from_file_location("vt_train", os.path.join(HERE, "train.py"))
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)


def norm(t):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", t.lower()).split())


def replay(run):
    a = json.load(open(os.path.join(run, "args.json"), encoding="utf-8"))
    for k in ("lam", "ans_lam", "swap_lam", "aot_lam"):
        if a.get(k, 0) > 0:
            raise SystemExit(f"{run}: {k}={a[k]} also consumes the rng stream; replay not implemented")
    rows = T.load_nextqa(a["seed"])
    if a.get("exclude_dev"):
        pool = {v for v, _, _ in T.load_nextqa(1234)[:1200]}
        rows = [r for r in rows if r[0] in pool]
    rng = random.Random(a["seed"] + 1)
    cam_rng, sp_rng = random.Random(a["seed"] + 101), random.Random(a["seed"] + 202)
    cam = {json.loads(l)["vid"] for l in open(a["cam_meta"], encoding="utf-8")} if a.get("cam_lam", 0) > 0 else set()
    sp = set()
    if a.get("sp_lam", 0) > 0:
        for l in open(a["sp_path"], encoding="utf-8"):
            x = json.loads(l)
            if x["bind"] or x["move"]:
                sp.add(x["vid"])
    tsi = set()
    if a.get("tsi_lam", 0) > 0:
        gm = a.get("tsi_ground_min")
        for l in open(a["tsi_path"], encoding="utf-8"):
            x = json.loads(l)
            if a.get("tsi_unit", "half") == "slot":
                if T.tsi_slot_pairs(x, gm):
                    tsi.add(x["vid"])
                continue
            if gm is not None:
                if x["g1"] > gm and x["g2"] > gm:
                    tsi.add(x["vid"])
                continue
            w1, w2 = set(norm(x["c1"]).split()), set(norm(x["c2"]).split())
            if w1 and w2 and len(w1 & w2) / len(w1 | w2) < 0.6:
                tsi.add(x["vid"])
    motion = set()
    if a.get("motion_path"):
        for l in open(a["motion_path"], encoding="utf-8"):
            x = json.loads(l)
            if valid_label([s.lower() for s in x["dirs"]]) and x.get("subject"):
                motion.add(x["vid"])
    it, per_step = 0, []
    for step in range(a["steps"]):
        c = {"motion": 0, "tsi": 0, "tsi_vids": [], "cam": 0, "sp": 0}
        for _ in range(a["accum"]):
            vid = rows[it % len(rows)][0]; it += 1
            aux = a["tsi_lam"] > 0 and vid in tsi and rng.random() < a["tsi_frac"]
            use_m = aux and bool(motion) and vid in motion and rng.random() < a["motion_share"]
            if use_m:
                rng.random(); rng.random()          # motion_qa: format draw + answer-side draw
                c["motion"] += 1
            elif aux:
                if a.get("tsi_unit", "half") == "slot":
                    rng.random()                          # arm F: slot-pair pick
                rng.random(); rng.random(); rng.random()  # rev, format, answer-side
                c["tsi"] += 1; c["tsi_vids"].append(vid)
            if vid in cam and cam_rng.random() < a["cam_frac"]:
                cam_rng.random(); cam_rng.random(); cam_rng.random()
                c["cam"] += 1
            if vid in sp and sp_rng.random() < a["sp_frac"]:
                sp_rng.random(); sp_rng.random(); sp_rng.random()
                c["sp"] += 1
        per_step.append(c)
    return a, tsi, motion, per_step


def check(run, a, per_step):
    p = os.path.join(run, "log.jsonl")
    if not os.path.exists(p):
        return "no log.jsonl yet"
    logs = [json.loads(l) for l in open(p, encoding="utf-8")]
    bad, prev = 0, 0
    for r in logs:
        s = r["step"]
        win = per_step[prev:s]; prev = s
        for k in ("motion", "tsi", "cam", "sp"):
            if (sum(c[k] for c in win) > 0) != (k in r):
                bad += 1
    return f"{len(logs)} logged windows, {bad} presence mismatches"


def phases(run, per_step, k_tokens=3, bounds=((1, 50), (51, 100), (101, 150))):
    p = os.path.join(run, "log.jsonl")
    if not os.path.exists(p):
        return []
    logs = [json.loads(l) for l in open(p, encoding="utf-8")]
    out, prev, wins = [], 0, []
    for r in logs:
        s = r["step"]; wins.append((s, r, per_step[prev:s])); prev = s
    for key in ("motion", "tsi", "cam", "sp"):
        cells = []
        for lo, hi in bounds:
            num = den = 0
            for s, r, win in wins:
                n = sum(c[key] for c in win)
                if key in r and n and lo <= s <= hi:
                    num += r[key] * k_tokens * n; den += n
            cells.append(f"{num / den:.3f} (n={den})" if den else "-")
        if any(c != "-" for c in cells):
            out.append(f"  {key:6s} decision loss " + " | ".join(f"{lo}-{hi}: {c}" for (lo, hi), c in zip(bounds, cells)) + "  (chance 0.693)")
    return out


for run in sys.argv[1:]:
    a, tsi, motion, per_step = replay(run)
    nm = sum(c["motion"] for c in per_step); nt = sum(c["tsi"] for c in per_step)
    nc = sum(c["cam"] for c in per_step); ns = sum(c["sp"] for c in per_step)
    n = a["steps"] * a["accum"]
    print(f"{run}: samples {n} | motion QA {nm} | TSI event QA {nt} | aux total {nm + nt} | "
          f"labels {len(motion)}, overlap with TSI {len(motion & tsi)} | steps with motion {sum(c['motion'] > 0 for c in per_step)}/{a['steps']}"
          f" | camera QA {nc} | spatial QA {ns} | check: {check(run, a, per_step)}")
    for line in phases(run, per_step):
        print(line)
