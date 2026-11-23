"""Divide-and-Verify for Vinoground video-score questions (input = the concatenated video only).
Split the concatenated video at its black frame (detected from the sampled frames; midpoint if none),
then verify the caption on each segment separately with a yes/no question, on the segment and on the
segment played backwards (slot reversal within the segment). z = log p(yes) - log p(no).
Uses 16-frame features (8 slots) so that each segment keeps ~4 slots.

usage: vino_dnv.py --out outputs/eval/base_dnv [--adapter dir] [--frames 16]"""
import argparse, io, json, os, pickle, re, sys, time
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vtc.core import VTModel, load_feats, FRAMES, MODEL_TAG
from vtc.benchmarks import vinoground


def segments(vid, N, T):
    rec = pickle.load(open(os.path.join(FRAMES, "vinoground_concat", f"{vid}.pkl"), "rb"))
    lum = [np.asarray(Image.open(io.BytesIO(b)).convert("L")).mean() for b in rec["frames"][N]]
    k = int(np.argmin(lum))
    per = N // T  # frames per slot (2)
    if lum[k] < 8 and 0 < k < N - 1:
        s1 = [s for s in range(T) if (s + 1) * per - 1 < k]
        s2 = [s for s in range(T) if s * per > k]
        how = "black"
    else:
        s1, s2, how = list(range(T // 2)), list(range(T // 2, T)), "mid"
    if not s1 or not s2:
        s1, s2, how = list(range(T // 2)), list(range(T // 2, T)), "mid"
    return s1, s2, how


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--frames", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    m = VTModel(vision_on_gpu=False)
    if a.adapter:
        from peft import PeftModel
        m.model = PeftModel.from_pretrained(m.model, a.adapter).merge_and_unload(); m.model.eval()
    path = os.path.join(a.out, f"vino_dnv_f{a.frames}.jsonl")
    done = {json.loads(l)["qid"] for l in open(path, encoding="utf-8")} if os.path.exists(path) else set()
    items = [it for it in vinoground() if it["sub"] == "video" and it["qid"] not in done]
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as fo:
        for k, it in enumerate(items):
            cap = re.search(r"Caption:\s*(.+?)\n", it["question"]).group(1).strip()
            enc = load_feats(MODEL_TAG, it["store"], it["vid"], a.frames)
            T = enc["grid"][0]
            s1, s2, how = segments(it["vid"], a.frames, T)
            q = f"Does the following caption describe this video? Caption: {cap}\nAnswer yes or no."
            z = {}
            for name, order in (("s1", s1), ("s1r", s1[::-1]), ("s2", s2), ("s2r", s2[::-1])):
                sc, _ = m.score_options(enc, [q], [[["yes", "Yes"], ["no", "No"]]], order=order)
                z[name] = sc[0][0] - sc[0][1]
            fo.write(json.dumps({"qid": it["qid"], "gold": it["gold"], "split": how, "seg": [s1, s2], "z": z}) + "\n")
            if k % 100 == 0:
                fo.flush(); print(k, len(items), f"{(time.time()-t0)/60:.1f} min", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
