"""Stage 17: replay targets for ORDO-style training (paper Sec. 3.4, eq. 3).

Replay items are the multiple-choice NExT-QA questions on training-pool videos (3,560 questions, 806 videos;
the gold answers are not used). For each item the frozen base model's distribution over the option letters
(softmax over the letter logits at the answer position, restricted to the options) is computed once at F
frames and stored; training then minimises KL(target || model) over the same letters.
(The paper uses Video-MME and LVBench questions; we have no local copy, and these benchmarks are not in our
evaluation either way.)
usage: make_replay.py --frames 16 --out outputs/ordo/replay_f16.jsonl"""
import argparse, json, os, re, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vtc.core import VTModel, load_feats, MODEL_TAG

MC_TAIL = "Answer with the option's letter from the given choices directly."


def replay_rows():
    from train import load_nextqa
    rows = load_nextqa(1234)
    pool = {v for v, _, _ in rows[:1200]}
    out = []
    for v, q, _ in rows:                               # the gold answer (third field) is never read
        if v in pool and re.search(r"\nA\. ", q):
            letters = re.findall(r"\n([A-E])\. ", q)
            out.append((v, q.strip() + "\n" + MC_TAIL, letters))
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    out = a.out or f"outputs/ordo/replay_f{a.frames}.jsonl"
    rows = replay_rows()
    print("replay items", len(rows), "videos", len({v for v, _, _ in rows}), flush=True)
    m = VTModel(vision_on_gpu=False)
    lm, W = m.model.model, m.model.lm_head.weight
    os.makedirs(os.path.dirname(out), exist_ok=True)
    t0 = time.time()
    with open(out, "w", encoding="utf-8") as fo:
        for k, (v, q, letters) in enumerate(rows):
            enc = load_feats(MODEL_TAG, "nextqa", v, a.frames)
            b = m.build(enc, q)
            ids = torch.tensor([b["input_ids"]], device=m.device)
            kw = m.mm_kwargs([b["feats"]], [list(b["grid"])], ids)
            h = lm(input_ids=ids, use_cache=False, **kw).last_hidden_state[0, -1]
            lid = [m.ids(L)[0] for L in letters]
            p = torch.softmax((h @ W[lid].T).float(), -1).tolist()
            fo.write(json.dumps({"vid": v, "question": q, "letters": letters, "target": [round(x, 6) for x in p]}) + "\n")
            if k % 500 == 0:
                print(k, len(rows), f"{(time.time() - t0) / 60:.1f} min", flush=True)
    print("DONE", out, f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
