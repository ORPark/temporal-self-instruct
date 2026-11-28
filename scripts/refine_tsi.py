"""TSI label refinement (stage 14, arm R): is each half caption grounded in its own half?

For every video in the half-caption file, the frozen base model scores each caption under each half with
the same prompt that generated it (gen_half_captions.PROMPT). lp(c|H) = mean token log-prob of the caption
tokens (the closing <|im_end|> is not counted). Grounding margins:
  g1 = lp(c1|H1) - lp(c1|H2)   (c1 is better explained by the first half than by the second)
  g2 = lp(c2|H2) - lp(c2|H1)
A pair is a usable order label only if both margins are > 0: otherwise at least one caption describes
content the other half shows equally well, and "c1 before c2" is not decidable from the video.
Both captions came from greedy decoding on their own half, so lp(c|own half) is favoured by construction;
the test is whether the other half explains the caption as well.

Slot mode (arm F, --unit slot): the source holds one caption per slot (gen_slot_captions.py); writes the
matrix lp[i][j] = lp(caption of slot i | slot j alone, same prompt). A slot pair (i, j) is grounded at tau
iff lp[i][i] - lp[i][j] > tau and lp[j][j] - lp[j][i] > tau (applied in train.py, --tsi_unit slot).

usage: refine_tsi.py --src outputs/tsi/half_captions.jsonl --out outputs/tsi/half_captions_grounded.jsonl
       refine_tsi.py --unit slot --src outputs/tsi/slot_captions.jsonl --out outputs/tsi/slot_captions_grounded.jsonl"""
import argparse, json, os, sys, time
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vtc.core import VTModel, load_feats, MODEL_TAG
from gen_half_captions import PROMPT


@torch.no_grad()
def cap_lp(m, enc, order, cap):
    b = m.build(enc, PROMPT, order=order, answer=cap)
    ids = b["input_ids"]; pl = b["prompt_len"]
    n_cap = len(m.ids(cap))
    inp = torch.tensor([ids], device=m.device)
    kw = m.mm_kwargs([b["feats"]], [list(b["grid"])], inp)
    h = m.model.model(input_ids=inp, use_cache=False, **kw).last_hidden_state
    logits = (h[0, pl - 1:pl - 1 + n_cap] @ m.model.lm_head.weight.T).float()
    return float(-F.cross_entropy(logits, inp[0, pl:pl + n_cap]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="outputs/tsi/half_captions.jsonl")
    ap.add_argument("--out", default="outputs/tsi/half_captions_grounded.jsonl")
    ap.add_argument("--unit", default="half", choices=["half", "slot"])
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.src, encoding="utf-8")]
    done = {json.loads(l)["vid"] for l in open(a.out, encoding="utf-8")} if os.path.exists(a.out) else set()
    m = VTModel(vision_on_gpu=False)
    t0 = time.time()
    with open(a.out, "a", encoding="utf-8") as fo:
        for k, x in enumerate(rows):
            if x["vid"] in done:
                continue
            enc = load_feats(MODEL_TAG, "nextqa", x["vid"], 8)
            T = enc["grid"][0]
            if a.unit == "slot":
                caps = [c.strip() for c in x["caps"]]
                r = dict(x)
                r["lp"] = [[cap_lp(m, enc, [j], caps[i]) for j in range(T)] for i in range(T)]
                fo.write(json.dumps(r) + "\n")
                if k % 100 == 0:
                    fo.flush(); print(k, len(rows), f"{(time.time() - t0) / 60:.1f} min", flush=True)
                continue
            h1, h2 = list(range(T // 2)), list(range(T // 2, T))
            c1, c2 = x["c1"].strip(), x["c2"].strip()
            r = dict(x)
            r["lp11"], r["lp12"] = cap_lp(m, enc, h1, c1), cap_lp(m, enc, h2, c1)
            r["lp21"], r["lp22"] = cap_lp(m, enc, h1, c2), cap_lp(m, enc, h2, c2)
            r["g1"], r["g2"] = r["lp11"] - r["lp12"], r["lp22"] - r["lp21"]
            fo.write(json.dumps(r) + "\n")
            if k % 100 == 0:
                fo.flush(); print(k, len(rows), f"{(time.time() - t0) / 60:.1f} min  g1 {r['g1']:+.3f} g2 {r['g2']:+.3f}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
