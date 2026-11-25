"""Direct probe: does an adapter prefer the labelled motion over its time reversal sigma(label)?
Same question templates as train.py's motion branch (vtc.motion_qa.mc_question / yn_question), original
slot order, 8-frame cached features, option log-likelihood.

Per video and adapter:
  MC: "In which direction does <subject> move ...? A. <x> B. <y>" scored twice (label as A, then as B);
      ll_true / ll_sigma = log-softmax over {A, B}, averaged over the two letter orders.
  YN (auxiliary): z_true = log p(yes) - log p(no) for "Does <subject> move <label> ...?", z_sigma likewise
      for the sigma sequence.
split = train121 if the video is a TSI video (eligible for motion QA in training), else heldout40
(never shown as motion QA). Split uses the same TSI filter as train.py (Jaccard of half captions < 0.6).

Output (resumable): <out>/motion_qa_<name>.jsonl per adapter, and <out>/motion_qa_merged.jsonl
(one line per video: vid, split, subject, dirs, sigma, and {adapter: {ll_true, ll_sigma, z_true, z_sigma}}).
usage: eval_motion_qa.py --labels <motion_labels_clean.jsonl> --out outputs/motion_qa
       --adapters base tsi_norev=outputs/train/tsi_norev/adapter comp=... [--limit N]"""
import argparse, gc, json, os, re, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vtc.core import VTModel, load_feats, MODEL_TAG
from vtc.motion_qa import valid_label, sigma_dirs, dir_phrase, subject_np, mc_question, yn_question


def norm(t):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", t.lower()).split())


def tsi_videos(path):
    out = set()
    for l in open(path, encoding="utf-8"):
        x = json.loads(l)
        w1, w2 = set(norm(x["c1"]).split()), set(norm(x["c2"]).split())
        if w1 and w2 and len(w1 & w2) / len(w1 | w2) < 0.6:
            out.add(x["vid"])
    return out


def lsm(v):
    v = np.asarray(v, dtype=np.float64)
    return v - np.logaddexp.reduce(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--tsi_path", default="outputs/tsi/half_captions.jsonl")
    ap.add_argument("--out", default="outputs/motion_qa")
    ap.add_argument("--adapters", nargs="+", required=True, help="base | name=adapter_dir")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tsi = tsi_videos(a.tsi_path)
    labels = []
    for l in open(a.labels, encoding="utf-8"):
        x = json.loads(l)
        d = [s.lower() for s in x["dirs"]]
        if valid_label(d) and x.get("subject"):
            labels.append({"vid": x["vid"], "subject": x["subject"], "dirs": d, "sigma": sigma_dirs(d),
                           "split": "train121" if x["vid"] in tsi else "heldout40"})
    if a.limit:
        labels = labels[:a.limit]
    print(f"labels {len(labels)}: " + ", ".join(f"{s} {sum(x['split'] == s for x in labels)}" for s in ("train121", "heldout40")), flush=True)
    for spec in a.adapters:
        name, path = (spec.split("=", 1) + [None])[:2] if "=" in spec else (spec, None)
        fpath = os.path.join(a.out, f"motion_qa_{name}.jsonl")
        done = {json.loads(l)["vid"] for l in open(fpath, encoding="utf-8")} if os.path.exists(fpath) else set()
        todo = [x for x in labels if x["vid"] not in done]
        print(f"[{name}] adapter={path} todo {len(todo)} done {len(done)}", flush=True)
        if not todo:
            continue
        m = VTModel(vision_on_gpu=False)
        if path:
            from peft import PeftModel
            m.model = PeftModel.from_pretrained(m.model, path).merge_and_unload(); m.model.eval()
        t0 = time.time()
        with open(fpath, "a", encoding="utf-8") as fo:
            for k, x in enumerate(todo):
                enc = load_feats(MODEL_TAG, "nextqa", x["vid"], 8)
                T = enc["grid"][0]
                sb = subject_np(x["subject"])
                pt, ps = dir_phrase(x["dirs"], True), dir_phrase(x["sigma"], True)
                qs = [mc_question(sb, pt, ps), mc_question(sb, ps, pt), yn_question(sb, x["dirs"]), yn_question(sb, x["sigma"])]
                opts = [["A", "B"], ["A", "B"], [["yes", "Yes"], ["no", "No"]], [["yes", "Yes"], ["no", "No"]]]
                sc, _ = m.score_options(enc, qs, opts, order=list(range(T)))
                l1, l2 = lsm(sc[0]), lsm(sc[1])
                rec = {"vid": x["vid"], "split": x["split"], "adapter": name,
                       "ll_true": float((l1[0] + l2[1]) / 2), "ll_sigma": float((l1[1] + l2[0]) / 2),
                       "z_true": float(sc[2][0] - sc[2][1]), "z_sigma": float(sc[3][0] - sc[3][1]),
                       "raw_mc": [list(map(float, sc[0])), list(map(float, sc[1]))]}
                fo.write(json.dumps(rec) + "\n")
                if k % 40 == 0:
                    fo.flush(); print(f"[{name}] {k}/{len(todo)} {(time.time() - t0) / 60:.1f} min", flush=True)
        del m; gc.collect()
        try:
            import torch; torch.cuda.empty_cache()
        except Exception:
            pass
    # merge + summary
    merged = {x["vid"]: dict(x, scores={}) for x in labels}
    for spec in a.adapters:
        name = spec.split("=", 1)[0]
        fpath = os.path.join(a.out, f"motion_qa_{name}.jsonl")
        if not os.path.exists(fpath):
            continue
        for l in open(fpath, encoding="utf-8"):
            r = json.loads(l)
            if r["vid"] in merged:
                merged[r["vid"]]["scores"][name] = {k: r[k] for k in ("ll_true", "ll_sigma", "z_true", "z_sigma")}
    with open(os.path.join(a.out, "motion_qa_merged.jsonl"), "w", encoding="utf-8") as fo:
        for v in merged.values():
            fo.write(json.dumps(v) + "\n")
    for spec in a.adapters:
        name = spec.split("=", 1)[0]
        for split in ("all", "train121", "heldout40"):
            rs = [v["scores"][name] for v in merged.values() if name in v["scores"] and (split == "all" or v["split"] == split)]
            if rs:
                mc = 100 * np.mean([r["ll_true"] > r["ll_sigma"] for r in rs])
                yn = 100 * np.mean([r["z_true"] > r["z_sigma"] for r in rs])
                print(f"{name:12s} {split:9s} n={len(rs):3d}  MC acc {mc:5.1f}  YN acc {yn:5.1f}  "
                      f"mean (ll_true - ll_sigma) {np.mean([r['ll_true'] - r['ll_sigma'] for r in rs]):+.3f}", flush=True)


if __name__ == "__main__":
    main()
