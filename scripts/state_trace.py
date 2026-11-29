"""Stage 16 ST-0 (state trace, no training): does the LLM compose its own per-frame position reads when
they are written into the prompt as text?

Background: the same Qwen3.5-2B reads where the moving thing is in each frame alone (box grounding,
sister repo unified/read_positions.py), and a fixed operator on those reads beats the direct answer by
+22 (KTH), +33 (TOMATO direction), +27.5 (MVBench moving_direction). Training the composition into one
forward pass failed (comp_v2, stage 14 G). ST-0 asks the step in between: the reads are written as text
between the video and the question, and the model itself must connect them.

Trace (fixed before any result, 2026-11-29):
  Positions of the {subject} in each frame (x: 0 = left edge, 1 = right edge; y: 0 = top edge, 1 = bottom edge; size: box side relative to the image):
  Frame 1: x=0.97, y=0.64, size=0.02
  ...
  Frame 8: not visible
  - centre and sqrt(area) of the base model's box on each frame alone (0-1000 boxes / 1000)
  - no box, an empty box, or a box covering >= 90% of the image (the model's "not found" answer,
    motion_labels v2 rule) -> "not visible"; no interpolation (the model sees exactly what it read)
Conditions (same items, same option log-likelihood scoring, no system prompt, thinking off, 8 frames):
  D      video + question                         (recomputed; must match the stored direct answer)
  T      video + trace + question                 main condition
  Trev   video + trace with rows reversed         (frame labels stay 1..8) -> sigma response
  Tshuf  video + trace with rows permuted, 3 fixed non-identity perms per item (crc32(qid) seed)
  Tonly  trace + question, no video (text-only)
  O      fixed operator on the same reads (sister repo preds, recorded; reference only)
Benches: MoDirect real KTH 899 + TOMATO direction 403 (primary, pooled), MVBench moving_direction 200
(independent replication).

usage: python scripts/state_trace.py run --bench modirect|mvbench [--limit N]
       python scripts/state_trace.py analyze --out outputs/judge/stage16_st0.json
"""
import argparse, json, math, os, random, sys, time, zlib
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SP = os.environ.get("SPARSE_ROOT", os.path.join(os.path.expanduser("~"), "sparse-motion-research"))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(SP, "unified"))

HEAD = ("Positions of the {} in each frame (x: 0 = left edge, 1 = right edge; "
        "y: 0 = top edge, 1 = bottom edge; size: box side relative to the image):")
FULL_AREA = 0.9
N_SHUF = 3
OUT = os.environ.get("ST0_OUT", os.path.join(ROOT, "outputs", "st0"))
READS = {"modirect": os.path.join(SP, "outputs", "unified", "base", "modirect_ground8.jsonl"),
         "mvbench": os.path.join(SP, "outputs", "unified", "phase6", "base", "mvbench_ground8.jsonl")}
OPS = {"modirect": os.path.join(SP, "outputs", "unified", "base", "modirect_ground8_preds.jsonl"),
       "mvbench": os.path.join(SP, "outputs", "unified", "phase6", "base", "mvbench_ground8_preds.jsonl")}
DIRECT = {"modirect": os.path.join(ROOT, "outputs", "eval", "base_modirect", "modirect_f8.jsonl"),
          "mvbench": os.path.join(ROOT, "outputs", "eval", "base_mvbench", "mvbench_f8.jsonl")}
CONDS = ["D", "T", "Trev"] + [f"Tshuf{k}" for k in range(N_SHUF)]


def items_of(bench):
    if bench == "modirect":
        from modirect import modirect_real
        return [it for it in modirect_real() if it["sub"] in ("KTH", "TOMATO")]
    from mvbench import mvbench_present
    return mvbench_present("moving_direction")


def rows_of(boxes):
    out = []
    for b in boxes:
        if b is None or b[2] <= b[0] or b[3] <= b[1] or (b[2] - b[0]) * (b[3] - b[1]) / 1e6 >= FULL_AREA:
            out.append(None)
        else:
            out.append(((b[0] + b[2]) / 2000, (b[1] + b[3]) / 2000, math.sqrt((b[2] - b[0]) * (b[3] - b[1])) / 1000))
    return out


def trace_text(subj, rows):
    lines = [HEAD.format(subj)]
    for k, r in enumerate(rows):
        lines.append(f"Frame {k + 1}: " + ("not visible" if r is None else f"x={r[0]:.2f}, y={r[1]:.2f}, size={r[2]:.2f}"))
    return "\n".join(lines)


def perms(qid, T):
    rng = random.Random(zlib.crc32(qid.encode()))
    seen = []
    while len(seen) < N_SHUF:
        p = list(range(T)); rng.shuffle(p)
        if p != list(range(T)) and p not in seen:
            seen.append(p)
    return seen


def questions(it, rd):
    subj = rd["subject"]
    rows = rows_of(rd["boxes"])
    T = len(rows)
    qs = {"D": it["question"],
          "T": trace_text(subj, rows) + "\n" + it["question"],
          "Trev": trace_text(subj, rows[::-1]) + "\n" + it["question"]}
    for k, p in enumerate(perms(it["qid"], T)):
        qs[f"Tshuf{k}"] = trace_text(subj, [rows[i] for i in p]) + "\n" + it["question"]
    return qs


@torch.no_grad()
def text_only_scores(m, question, options):
    msgs = [{"role": "user", "content": [{"type": "text", "text": question}]}]
    text = m.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = torch.tensor([m.ids(text)], device=m.device)
    h = m.model.model(input_ids=ids).last_hidden_state[0, -1]
    lp = F.log_softmax((h @ m.model.lm_head.weight.T).float(), -1)
    out = []
    for o in options:
        var = [o] if isinstance(o, str) else o
        toks = [m.ids(v) for v in var]
        assert all(len(t) == 1 for t in toks), "text-only scorer expects single-token options"
        out.append(float(torch.logsumexp(lp[[t[0] for t in toks]], 0)))
    return out


def run(a):
    from vtc.core import VTModel, load_feats, MODEL_TAG
    items = items_of(a.bench)
    reads = {(r["vid"], r["subject"]): r for r in map(json.loads, open(READS[a.bench], encoding="utf-8"))}
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{a.bench}_trace8.jsonl")
    done = {json.loads(l)["qid"] for l in open(path, encoding="utf-8")} if os.path.exists(path) else set()
    todo = [it for it in items if it["qid"] not in done]
    if a.limit:
        todo = todo[:a.limit]
    by_vid = defaultdict(list)
    for it in todo:
        by_vid[(it["store"], it["vid"])].append(it)
    m = VTModel(vision_on_gpu=False, llm_on_gpu=(os.environ.get("VTC_DEVICE", "cuda") == "cuda"))
    print(a.bench, "todo", len(todo), "done", len(done), flush=True)
    t0 = time.time(); n = 0; last = 0
    with open(path, "a", encoding="utf-8") as fo:
        for (store, vid), its in by_vid.items():
            enc = load_feats(MODEL_TAG, store, vid, 8)
            for it in its:
                rd = reads[(vid, it["subject"].replace("person's ", ""))]
                qs = questions(it, rd)
                sc, _ = m.score_options(enc, [qs[c] for c in CONDS], [it["options"]] * len(CONDS), max_batch=a.max_batch)
                rec = {"qid": it["qid"], "sub": it["sub"], "vid": vid, "gold": it["gold"], "texts": it["texts"],
                       "n_visible": sum(r is not None for r in rows_of(rd["boxes"])),
                       "s": {c: s for c, s in zip(CONDS, sc)}}
                rec["s"]["Tonly"] = text_only_scores(m, qs["T"], it["options"])
                rec["pred"] = {c: int(np.argmax(v)) for c, v in rec["s"].items()}
                fo.write(json.dumps(rec) + "\n"); n += 1
            if n - last >= 100:
                fo.flush(); last = n
                print(n, len(todo), f"{(time.time() - t0) / 60:.1f} min", flush=True)
    print("DONE", a.bench, f"{(time.time() - t0) / 60:.1f} min", flush=True)


def analyze(a):
    from modirect import parse_motion
    from analyze_motion import sigma_map
    from analyze import boot
    out = {"rules": "pre-registered in docs/01_log.md stage 16 (2026-11-29)"}
    pooled = {}
    for bench in ("modirect", "mvbench"):
        path = os.path.join(OUT, f"{bench}_trace8.jsonl")
        if not os.path.exists(path):
            continue
        recs = [json.loads(l) for l in open(path, encoding="utf-8")]
        direct = {r["qid"]: r for r in map(json.loads, open(DIRECT[bench], encoding="utf-8"))}
        ops = {r["qid"]: r for r in map(json.loads, open(OPS[bench], encoding="utf-8"))}
        for r in recs:
            g = r["gold"]
            r["acc"] = {c: float(p == g) for c, p in r["pred"].items()}
            r["acc"]["Tshuf"] = float(np.mean([r["acc"][f"Tshuf{k}"] for k in range(N_SHUF)]))
            r["acc"]["O"] = float(ops[r["qid"]]["op"] == g)
            r["acc"]["Dstored"] = float(int(np.argmax(direct[r["qid"]]["s_orig"])) == g)
            r["d_match"] = r["pred"]["D"] == int(np.argmax(direct[r["qid"]]["s_orig"]))
            r["sigma"] = {int(k): v for k, v in sigma_map([parse_motion(t) for t in r["texts"]]).items()}
        groups = defaultdict(list)
        for r in recs:
            groups[r["sub"]].append(r)
        if bench == "modirect":
            groups["KTH+TOMATO"] = recs
            pooled = groups
        for name, rs in groups.items():
            row = {"n": len(rs), "D_matches_stored": round(100 * np.mean([r["d_match"] for r in rs]), 2),
                   "mean_visible_frames": round(float(np.mean([r["n_visible"] for r in rs])), 2)}
            for c in ("D", "T", "Trev", "Tshuf", "Tonly", "O"):
                row[c] = round(100 * np.mean([r["acc"][c] for r in rs]), 2)
            vids = [r["vid"] for r in rs]
            for x, y in (("T", "D"), ("T", "Tshuf"), ("Tonly", "D"), ("T", "Tonly"), ("O", "D")):
                row[f"{x}-{y}"] = round(row[x] - row[y], 2)
                row[f"ci_{x}-{y}"] = [round(v, 2) for v in boot([r["acc"][x] - r["acc"][y] for r in rs], vids)]
            row["gap_recovered_(T-D)/(O-D)"] = round((row["T"] - row["D"]) / (row["O"] - row["D"]), 3) if row["O"] != row["D"] else None
            odd = [r for r in rs if r["gold"] in r["sigma"]]
            if odd:
                row["sigma_n"] = len(odd)
                row["sigma_T_vs_Trev"] = round(100 * np.mean([r["pred"]["Trev"] == r["sigma"].get(r["pred"]["T"], -1) for r in odd]), 2)
                row["Trev_same_answer_as_T"] = round(100 * np.mean([r["pred"]["Trev"] == r["pred"]["T"] for r in odd]), 2)
            out[f"{bench}/{name}"] = row
    v = {}
    p = out.get("modirect/KTH+TOMATO")
    if p:
        v["H16a_primary_pass"] = p["ci_T-D"][0] > 0 and p["ci_T-Tshuf"][0] > 0
        v["H16c_text_only_beats_direct"] = p["ci_Tonly-D"][0] > 0
        v["branch"] = "ST-1a (learn to write the trace)" if p["T"] >= p["O"] - 5 else "ST-1b (learn to compose from the trace)"
    q = out.get("mvbench/moving_direction")
    if q:
        v["H16b_mvbench_pass"] = q["ci_T-D"][0] > 0
    out["verdict"] = v
    js = json.dumps(out, indent=1)
    print(js)
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        open(a.out, "w", encoding="utf-8").write(js)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--bench", choices=["modirect", "mvbench"], required=True)
    r.add_argument("--limit", type=int, default=0); r.add_argument("--max_batch", type=int, default=16)
    z = sub.add_parser("analyze"); z.add_argument("--out", default=None)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else analyze(a)


if __name__ == "__main__":
    main()
