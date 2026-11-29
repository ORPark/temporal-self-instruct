"""Stage 16 ST-0b (diagnostic, no training): ST-0 forced an immediate letter answer. The user's idea also
has the model *say* how the thing moved before answering. Here the model writes one reasoning sentence
(greedy, thinking off), then the option letter is scored after "\nAnswer:".

Conditions (fixed before any result, 2026-11-29):
  R     video + trace + question, reasoning instruction                      main
  Rrev  video + trace with rows reversed (frame labels stay 1..8), same       order check
  R0    video + question (no trace), plain reasoning instruction             CoT without the trace
  D     immediate letter answer (from ST-0 records)                          baseline
The question's last line "Answer with the option's letter from the given choices directly." is replaced by
  with trace: "First, use the positions above to say in one sentence how the {s} moves (compare the first
              and last visible frames, and check whether the direction changes in between). Then answer
              with the option's letter."
  no trace:   "First, say in one sentence how the {s} moves in the video. Then answer with the option's letter."
Generation: greedy, at most 64 new tokens, stops at <|im_end|>; then "\nAnswer:" is appended and each option
letter is scored as logsumexp over {"A", " A"}.
Items: KTH 120 and TOMATO 120 drawn with random.Random(16) from the qid-sorted lists, all 200 MVBench MD.

usage: python scripts/state_trace_reason.py run --bench modirect|mvbench
       python scripts/state_trace_reason.py analyze --out outputs/judge/stage16_st0b.json
"""
import argparse, json, os, random, sys, time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import state_trace as ST  # noqa: E402

TAIL_OLD = "Answer with the option's letter from the given choices directly."
R_TRACE = ("First, use the positions above to say in one sentence how the {} moves (compare the first and last "
           "visible frames, and check whether the direction changes in between). Then answer with the option's letter.")
R_PLAIN = "First, say in one sentence how the {} moves in the video. Then answer with the option's letter."
CONDS = ["R", "Rrev", "R0"]
N_SUB = 120


def subsample(items, bench):
    if bench == "mvbench":
        return items
    out = []
    for dom in ("KTH", "TOMATO"):
        its = sorted([it for it in items if it["sub"] == dom], key=lambda x: x["qid"])
        out += random.Random(16).sample(its, N_SUB)
    return out


def prompts(it, rd):
    s = rd["subject"]
    rows = ST.rows_of(rd["boxes"])
    q = it["question"]
    assert q.endswith(TAIL_OLD)
    body = q[: -len(TAIL_OLD)]
    return {"R": ST.trace_text(s, rows) + "\n" + body + R_TRACE.format(s),
            "Rrev": ST.trace_text(s, rows[::-1]) + "\n" + body + R_TRACE.format(s),
            "R0": body + R_PLAIN.format(s)}


@torch.no_grad()
def reason_and_score(m, enc, question, letters, max_new=64):
    cache, rope_delta, P, ts, n = m.prefix_cache(enc)
    _, suffix = m.split_prefix(m.prompt_text(question, ts, n))
    W = m.model.lm_head.weight
    eos = {m.tok.convert_tokens_to_ids("<|im_end|>"), m.tok.eos_token_id}
    cur, pos, out = torch.tensor([m.ids(suffix)], device=m.device), P, []

    def step(x, pos):
        L = x.shape[1]
        p = torch.arange(pos, pos + L, device=m.device).view(1, 1, L).expand(3, 1, L) + rope_delta.view(1, -1, 1)
        h = m.model.model(input_ids=x, past_key_values=cache, position_ids=p, use_cache=True).last_hidden_state
        return h[0, -1], pos + L

    for _ in range(max_new):
        h, pos = step(cur, pos)
        nxt = int((h @ W.T).argmax())
        if nxt in eos:
            break
        out.append(nxt)
        cur = torch.tensor([[nxt]], device=m.device)
    else:
        h, pos = step(cur, pos)          # feed the last generated token
    tail = torch.tensor([m.ids("\nAnswer:")], device=m.device)
    h, pos = step(tail, pos)
    lp = F.log_softmax((h @ W.T).float(), -1)
    sc = []
    for L_ in letters:
        ids = [m.ids(v) for v in (L_, " " + L_)]
        assert all(len(t) == 1 for t in ids)
        sc.append(float(torch.logsumexp(lp[[t[0] for t in ids]], 0)))
    return m.tok.decode(out).strip(), sc


def run(a):
    from vtc.core import VTModel, load_feats, MODEL_TAG
    items = subsample(ST.items_of(a.bench), a.bench)
    reads = {(r["vid"], r["subject"]): r for r in map(json.loads, open(ST.READS[a.bench], encoding="utf-8"))}
    path = os.path.join(ST.OUT, f"{a.bench}_reason8.jsonl")
    done = {json.loads(l)["qid"] for l in open(path, encoding="utf-8")} if os.path.exists(path) else set()
    todo = [it for it in items if it["qid"] not in done][: a.limit or None]
    m = VTModel(vision_on_gpu=False, llm_on_gpu=(os.environ.get("VTC_DEVICE", "cuda") == "cuda"))
    print(a.bench, "todo", len(todo), "done", len(done), flush=True)
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as fo:
        for k, it in enumerate(todo):
            enc = load_feats(MODEL_TAG, it["store"], it["vid"], 8)
            rd = reads[(it["vid"], it["subject"].replace("person's ", ""))]
            ps = prompts(it, rd)
            letters = [o[0] for o in it["options"]]
            rec = {"qid": it["qid"], "sub": it["sub"], "vid": it["vid"], "gold": it["gold"], "texts": it["texts"], "gen": {}, "s": {}}
            for c in CONDS:
                rec["gen"][c], rec["s"][c] = reason_and_score(m, enc, ps[c], letters)
            rec["pred"] = {c: int(np.argmax(v)) for c, v in rec["s"].items()}
            fo.write(json.dumps(rec) + "\n")
            if k % 20 == 0:
                fo.flush(); print(k, len(todo), f"{(time.time() - t0) / 60:.1f} min", flush=True)
    print("DONE", a.bench, f"{(time.time() - t0) / 60:.1f} min", flush=True)


def analyze(a):
    from modirect import parse_motion
    from analyze_motion import sigma_map
    from analyze import boot
    out = {"rules": "pre-registered in docs/01_log.md stage 16 ST-0b (2026-11-29)"}
    for bench in ("modirect", "mvbench"):
        path = os.path.join(ST.OUT, f"{bench}_reason8.jsonl")
        if not os.path.exists(path):
            continue
        recs = [json.loads(l) for l in open(path, encoding="utf-8")]
        st0 = {r["qid"]: r for r in map(json.loads, open(os.path.join(ST.OUT, f"{bench}_trace8.jsonl"), encoding="utf-8"))}
        ops = {r["qid"]: r for r in map(json.loads, open(ST.OPS[bench], encoding="utf-8"))}
        for r in recs:
            g = r["gold"]
            r["acc"] = {c: float(p == g) for c, p in r["pred"].items()}
            for c in ("D", "T"):
                r["acc"][c] = float(st0[r["qid"]]["pred"][c] == g)
            r["acc"]["O"] = float(ops[r["qid"]]["op"] == g)
            r["sigma"] = {int(k): v for k, v in sigma_map([parse_motion(t) for t in r["texts"]]).items()}
        groups = defaultdict(list)
        for r in recs:
            groups[r["sub"]].append(r)
        if bench == "modirect":
            groups["KTH+TOMATO"] = recs
        for name, rs in groups.items():
            row = {"n": len(rs)}
            for c in ("D", "T", "R", "Rrev", "R0", "O"):
                row[c] = round(100 * np.mean([r["acc"][c] for r in rs]), 2)
            vids = [r["vid"] for r in rs]
            for x, y in (("R", "D"), ("R", "Rrev"), ("R", "R0"), ("R0", "D"), ("R", "T")):
                row[f"{x}-{y}"] = round(row[x] - row[y], 2)
                row[f"ci_{x}-{y}"] = [round(v, 2) for v in boot([r["acc"][x] - r["acc"][y] for r in rs], vids)]
            odd = [r for r in rs if r["gold"] in r["sigma"]]
            if odd:
                row["sigma_n"] = len(odd)
                row["sigma_R_vs_Rrev"] = round(100 * np.mean([r["pred"]["Rrev"] == r["sigma"].get(r["pred"]["R"], -1) for r in odd]), 2)
                row["Rrev_same_answer_as_R"] = round(100 * np.mean([r["pred"]["Rrev"] == r["pred"]["R"] for r in odd]), 2)
            out[f"{bench}/{name}"] = row
    v = {}
    p = out.get("modirect/KTH+TOMATO")
    if p:
        v["H16d_reasoning_composes"] = p["ci_R-D"][0] > 0 and p["ci_R-Rrev"][0] > 0
        v["H16e_trace_beyond_cot"] = p["ci_R-R0"][0] > 0
        v["next"] = "ST-1a' (learn to write trace + reasoning)" if v["H16d_reasoning_composes"] else "ST-1b (learn to compose from the trace)"
    q = out.get("mvbench/moving_direction")
    if q:
        v["mvbench_R-D_ci_above_0"] = q["ci_R-D"][0] > 0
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
    r.add_argument("--limit", type=int, default=0)
    sub.add_parser("analyze").add_argument("--out", default=None)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else analyze(a)


if __name__ == "__main__":
    main()
