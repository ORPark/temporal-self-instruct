"""Stage 16 ST-1a' evaluation on the ST-0b items (KTH 120 + TOMATO 120 drawn with random.Random(16), all 200
MVBench moving_direction). Fixed before any ST-1 result (2026-11-29).

Modes (8 frames = 4 slots, no system prompt, thinking off):
  D        benchmark question unchanged (ends "Answer with the option's letter from the given choices
           directly."); option letters scored by log-likelihood (score_options, batch 16)
  D_rev    D on the slot-reversed video (displayed clock stays increasing)
  self     the last question line is replaced by vtc.state_trace_fmt.ST_TAIL; the model writes its own
           trace + change line + conclusion (greedy, <= 200 new tokens) and stops once it has written
           "Answer:"; the letter is then scored as logsumexp over {"A", " A"}. If "Answer:" never comes,
           "\nAnswer:" is appended and the letter scored the same way.
  self_rev self on the slot-reversed video
  forced   as self, but the assistant turn starts with the trace built from the model's own per-frame box
           reads (sparse-motion-research ground8 files, slot rule vtc.state_trace_fmt.slot_states, slot
           timestamps) + "\n"; the model continues with the change line, conclusion and answer (<= 96 tokens)
Output: outputs/st1/<run>/<bench>_<mode>.jsonl
usage: state_trace_eval.py --run st_s1 --adapter outputs/train/st_s1/adapter --bench modirect --modes D,D_rev,self,self_rev,forced
"""
import argparse, json, os, sys, time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import state_trace as ST  # noqa: E402  (sets sys.path for vtc and the sister repo)
import state_trace_reason as SR  # noqa: E402
from vtc import state_trace_fmt as SF  # noqa: E402

MAX_NEW = {"self": 200, "self_rev": 200, "forced": 96}
OUT = os.environ.get("ST1_OUT", os.path.join(ST.ROOT, "outputs", "st1"))


def letter_scores(m, h, letters):
    lp = F.log_softmax((h @ m.model.lm_head.weight.T).float(), -1)
    sc = []
    for L_ in letters:
        ids = [m.ids(v) for v in (L_, " " + L_)]
        assert all(len(t) == 1 for t in ids)
        sc.append(float(torch.logsumexp(lp[[t[0] for t in ids]], 0)))
    return sc


@torch.no_grad()
def generate_and_score(m, enc, question, letters, order=None, assistant_prefix="", max_new=200):
    cache, rope_delta, P, ts, n = m.prefix_cache(enc, order)
    _, suffix = m.split_prefix(m.prompt_text(question, ts, n))
    W = m.model.lm_head.weight
    eos = {m.tok.convert_tokens_to_ids("<|im_end|>"), m.tok.eos_token_id}

    def step(ids, pos):
        x = torch.tensor([ids], device=m.device)
        L = x.shape[1]
        p = torch.arange(pos, pos + L, device=m.device).view(1, 1, L).expand(3, 1, L) + rope_delta.view(1, -1, 1)
        h = m.model.model(input_ids=x, past_key_values=cache, position_ids=p, use_cache=True).last_hidden_state
        return h[0, -1], pos + L

    h, pos = step(m.ids(suffix + assistant_prefix), P)
    out, reached = [], False
    for _ in range(max_new):
        nxt = int((h @ W.T).argmax())
        if nxt in eos:
            break
        out.append(nxt)
        h, pos = step([nxt], pos)
        if m.tok.decode(out[-8:]).rstrip().endswith("Answer:"):
            reached = True
            break
    if not reached:
        h, pos = step(m.ids("\nAnswer:"), pos)
    return m.tok.decode(out), letter_scores(m, h, letters), reached, len(out), ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--bench", choices=["modirect", "mvbench"], required=True)
    ap.add_argument("--modes", default="D,D_rev,self,self_rev,forced")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from vtc.core import VTModel, load_feats, MODEL_TAG
    items = SR.subsample(ST.items_of(a.bench), a.bench)
    reads = {(r["vid"], r["subject"]): r for r in map(json.loads, open(ST.READS[a.bench], encoding="utf-8"))}
    m = VTModel(vision_on_gpu=False, llm_on_gpu=(os.environ.get("VTC_DEVICE", "cuda") == "cuda"))
    if a.adapter:
        from peft import PeftModel
        m.model = PeftModel.from_pretrained(m.model, a.adapter).merge_and_unload()
    m.model.eval()
    od = os.path.join(OUT, a.run)
    os.makedirs(od, exist_ok=True)
    for mode in a.modes.split(","):
        path = os.path.join(od, f"{a.bench}_{mode}.jsonl")
        done = {json.loads(l)["qid"] for l in open(path, encoding="utf-8")} if os.path.exists(path) else set()
        todo = [it for it in items if it["qid"] not in done][: a.limit or None]
        print(a.run, a.bench, mode, "todo", len(todo), "done", len(done), flush=True)
        t0 = time.time()
        with open(path, "a", encoding="utf-8") as fo:
            for k, it in enumerate(todo):
                enc = load_feats(MODEL_TAG, it["store"], it["vid"], 8)
                T = enc["grid"][0]
                order = list(range(T))[::-1] if mode.endswith("_rev") else None
                rd = reads[(it["vid"], it["subject"].replace("person's ", ""))]
                subj = rd["subject"]
                letters = [o[0] for o in it["options"]]
                rec = {"qid": it["qid"], "sub": it["sub"], "vid": it["vid"], "gold": it["gold"], "texts": it["texts"], "mode": mode}
                if mode in ("D", "D_rev"):
                    sc, _ = m.score_options(enc, [it["question"]], [it["options"]], order=order, max_batch=16)
                    rec["s"] = sc[0]
                else:
                    q = it["question"]
                    assert q.endswith(SF.MC_TAIL)
                    q = q[: -len(SF.MC_TAIL)] + SF.ST_TAIL.format(subj)
                    pre = ""
                    if mode == "forced":
                        S = SF.slot_states(rd["boxes"], T)
                        ts = m.video_variant(enc)[1]
                        pre = SF.trace_block(subj, S, ts) + "\n"
                        rec["trace"] = S
                    gen, sc, reached, ntok, _ = generate_and_score(m, enc, q, letters, order, pre, MAX_NEW[mode])
                    rec.update(s=sc, gen=gen, reached=reached, ntok=ntok)
                rec["pred"] = int(np.argmax(rec["s"]))
                fo.write(json.dumps(rec) + "\n")
                if k % 40 == 0:
                    fo.flush(); print(k, len(todo), f"{(time.time() - t0) / 60:.1f} min", flush=True)
        print("DONE", a.run, a.bench, mode, f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
