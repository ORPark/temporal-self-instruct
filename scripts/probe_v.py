"""Stage 18 amendment probe: does the TSI-V training item have a continuity shortcut?

The TSI-V item (train.py, stage 18) shows two clips of one video: the original order and the halves-swapped one,
and asks which clip shows "c1, then c2". The answer is always the original clip, which is the only clip without
an internal jump cut, so a model can answer from continuity without reading the captions.
This probe scores the MC item (option log-likelihood, A/B) with the original statement and with the reversed
statement "c2, then c1" (answer = the swapped clip), both clip positions, on a fixed sample of TSI videos.
  acc_fwd: statement c1->c2.  acc_rev: statement c2->c1.  p_cont: share of answers picking the continuous clip.
Reading: acc_fwd high and acc_rev low = the model picks the continuous clip whatever the statement says.
Descriptive only; the amendment (--v_rev_prob 0.5) does not depend on it.
usage: probe_v.py --out outputs/judge/stage18_probe_v.json [--adapter A --tag name] [--n 150]"""
import argparse, json, os, random, re, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vtc.core import VTModel, load_feats, MODEL_TAG

MC_TAIL = "Answer with the option's letter from the given choices directly."
HEAD = "This video shows two clips, one after the other. "


def tsi_pool(path="outputs/tsi/half_captions.jsonl"):
    norm = lambda t: " ".join(re.sub(r"[^a-z0-9 ]", " ", t.lower()).split())
    out = {}
    for l in open(path, encoding="utf-8"):
        x = json.loads(l)
        w1, w2 = set(norm(x["c1"]).split()), set(norm(x["c2"]).split())
        if w1 and w2 and len(w1 & w2) / len(w1 | w2) < 0.6:
            out[x["vid"]] = (x["c1"].strip().rstrip("."), x["c2"].strip().rstrip("."))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", action="append", default=[], help="tag=path; base is always scored")
    ap.add_argument("--n", type=int, default=150)
    a = ap.parse_args()
    tsi = tsi_pool()
    vids = sorted(tsi); random.Random(0).shuffle(vids); vids = vids[:a.n]
    lo_ = lambda t: t[0].lower() + t[1:] if t else t
    models = [("base", None)] + [tuple(x.split("=", 1)) for x in a.adapter]
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for tag, path in models:
        m = VTModel(vision_on_gpu=False)
        if path:
            from peft import PeftModel
            m.model = PeftModel.from_pretrained(m.model, path).merge_and_unload()
        m.model.eval()
        rows = []
        for vid in vids:
            enc = load_feats(MODEL_TAG, "nextqa", vid, 8)
            T = enc["grid"][0]; hT = T // 2
            o_true, o_swap = list(range(T)), list(range(hT, T)) + list(range(hT))
            ts0 = list(enc["ts"][:T]); dts = ts0[1] - ts0[0]
            v_ts = ts0 + [ts0[-1] + dts * (k + 1) for k in range(T)]
            c1, c2 = tsi[vid]
            qs = [HEAD + f'Which clip shows "{lo_(x)}, then {lo_(y)}"?\nA. The first clip\nB. The second clip\n' + MC_TAIL
                  for x, y in ((c1, c2), (c2, c1))]
            for first_true in (True, False):
                order = (o_true + o_swap) if first_true else (o_swap + o_true)
                sc, _ = m.score_options(enc, qs, [["A", "B"], ["A", "B"]], order=order, ts=v_ts)
                for stmt, s in zip(("fwd", "rev"), sc):
                    pick_first = s[0] > s[1]
                    gold_first = first_true if stmt == "fwd" else not first_true
                    rows.append({"vid": vid, "stmt": stmt, "first_true": first_true,
                                 "ok": float(pick_first == gold_first), "cont": float(pick_first == first_true),
                                 "first": float(pick_first)})
        mean = lambda k, f: 100 * sum(r[k] for r in rows if f(r)) / max(1, sum(1 for r in rows if f(r)))
        out = {"n_videos": len(vids),
               "acc_fwd": mean("ok", lambda r: r["stmt"] == "fwd"), "acc_rev": mean("ok", lambda r: r["stmt"] == "rev"),
               "p_cont": mean("cont", lambda r: True), "p_first": mean("first", lambda r: True),
               "both_ok_per_video_position": 100 * sum(
                   1 for v in vids for ft in (True, False)
                   if all(r["ok"] for r in rows if r["vid"] == v and r["first_true"] == ft)) / (2 * len(vids))}
        res[tag] = out
        print(tag, json.dumps({k: round(v, 1) if isinstance(v, float) else v for k, v in out.items()}), flush=True)
        del m; torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
