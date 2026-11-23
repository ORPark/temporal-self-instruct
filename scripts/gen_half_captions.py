"""Temporal Self-Instruct, step 1: the model describes the first half (slots [0, T/2)) and the second half
of each NExT-QA *training* video in one short sentence (greedy). NExT-QA dev videos are excluded.
usage: gen_half_captions.py --out outputs/tsi/half_captions.jsonl [--max_new 24]"""
import argparse, glob, json, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vtc.core import VTModel, load_feats, FEATS, MODEL_TAG
from vtc.benchmarks import nextqa_dev

PROMPT = "Describe the main action in this video in one short sentence."


@torch.no_grad()
def greedy(m, enc, order, max_new):
    cache, rope_delta, P, ts, n = m.prefix_cache(enc, order)
    _, suffix = m.split_prefix(m.prompt_text(PROMPT, ts, n))
    ids = m.ids(suffix)
    W = m.model.lm_head.weight
    out, pos = [], P
    eos = {m.tok.convert_tokens_to_ids("<|im_end|>"), m.tok.eos_token_id}
    cur = torch.tensor([ids], device=m.device)
    for _ in range(max_new):
        L = cur.shape[1]
        p = torch.arange(pos, pos + L, device=m.device).view(1, 1, L).expand(3, 1, L) + rope_delta.view(1, -1, 1)
        h = m.model.model(input_ids=cur, past_key_values=cache, position_ids=p, use_cache=True).last_hidden_state
        nxt = int((h[0, -1] @ W.T).argmax())
        pos += L
        if nxt in eos:
            break
        out.append(nxt)
        cur = torch.tensor([[nxt]], device=m.device)
    return m.tok.decode(out).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_new", type=int, default=24)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    dev_vids = {it["vid"] for it in nextqa_dev()}
    vids = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(FEATS, MODEL_TAG, "nextqa_f8", "*.pt")))
    vids = [v for v in vids if v not in dev_vids]
    done = {json.loads(l)["vid"] for l in open(a.out, encoding="utf-8")} if os.path.exists(a.out) else set()
    m = VTModel(vision_on_gpu=False)
    t0 = time.time()
    with open(a.out, "a", encoding="utf-8") as fo:
        for k, v in enumerate(vids):
            if v in done:
                continue
            enc = load_feats(MODEL_TAG, "nextqa", v, 8)
            T = enc["grid"][0]
            c1 = greedy(m, enc, list(range(T // 2)), a.max_new)
            c2 = greedy(m, enc, list(range(T // 2, T)), a.max_new)
            fo.write(json.dumps({"vid": v, "c1": c1, "c2": c2}) + "\n")
            if k % 50 == 0:
                fo.flush(); print(k, len(vids), f"{(time.time()-t0)/60:.1f} min | {c1} || {c2}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
