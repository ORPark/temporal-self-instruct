"""Stage-14 arm F (fine-grained TSI), step 1: the model describes each slot of each TSI video on its own
(one slot = 2 frames, a quarter of the 8-frame clip) in one short sentence, greedy, with the same prompt and
decoder as the half captions (gen_half_captions.PROMPT / greedy). Videos: exactly those of the half-caption
file (NExT-QA training videos, dev excluded), so arms F and tsi_norev draw from the same video set.
usage: gen_slot_captions.py --src outputs/tsi/half_captions.jsonl --out outputs/tsi/slot_captions.jsonl"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vtc.core import VTModel, load_feats, MODEL_TAG
from gen_half_captions import greedy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="outputs/tsi/half_captions.jsonl")
    ap.add_argument("--out", default="outputs/tsi/slot_captions.jsonl")
    ap.add_argument("--max_new", type=int, default=24)
    a = ap.parse_args()
    vids = [json.loads(l)["vid"] for l in open(a.src, encoding="utf-8")]
    done = {json.loads(l)["vid"] for l in open(a.out, encoding="utf-8")} if os.path.exists(a.out) else set()
    m = VTModel(vision_on_gpu=False)
    t0 = time.time()
    with open(a.out, "a", encoding="utf-8") as fo:
        for k, v in enumerate(vids):
            if v in done:
                continue
            enc = load_feats(MODEL_TAG, "nextqa", v, 8)
            T = enc["grid"][0]
            caps = [greedy(m, enc, [i], a.max_new) for i in range(T)]
            fo.write(json.dumps({"vid": v, "caps": caps}) + "\n")
            if k % 50 == 0:
                fo.flush(); print(k, len(vids), f"{(time.time() - t0) / 60:.1f} min | " + " || ".join(caps), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
