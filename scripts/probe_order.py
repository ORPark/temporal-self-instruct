"""Stage-14 diagnostic: does a model's order preference in the TSI training formats come from the video's
order, or from order-free cues (text prior, caption content, memorised video identity)?

For each probe video (half captions c1 = first half, c2 = second half) and each orientation
V in {orig = slots 0..T-1, rev = slots T-1..0 with the clock kept increasing, as in the benchmark rev
perturbation}, two order margins in the exact training formats:
  D (P / G format)  q_D = "Describe what happens in this video, in order."
                    m_D(V) = S(y_w | V) - S(y_l | V),  y_w = "First, c1. Then, c2.", y_l = "First, c2. Then, c1."
                    S = summed log-prob of every token after the prompt (answer + <|im_end|> + newline),
                    the same quantity the DPO term in train.py uses.
  Q (TSI yes/no)    q(x, y) = 'Does "x" happen before "y" in this video?\\nAnswer yes or no.'
                    s(x, y | V) = lp(first token "yes") - lp(first token "no") at the answer position
                    m_Q(V) = s(c1, c2 | V) - s(c2, c1 | V)      (symmetrised: a yes-bias cancels)
Reversing the slots flips which caption the video shows first and leaves every order-free cue unchanged, so
  video part v = (m(orig) - m(rev)) / 2,   order-free part t = (m(orig) + m(rev)) / 2.
A model that reads order from the video has v > 0 and m(rev) < 0; a text / content shortcut has v ~ 0.

Probe set: videos of the seed-1234 Jaccard pool (617), split by whether the TSI branch actually drew the
video during tsi_norev / tsip_p / tsip_g training (count_aux replay; same draws for all three):
"seen" vs "unseen" (eligible, never drawn). 120 random videos from each (random.Random(0)).

usage: probe_order.py --runs base,lm,tsi_norev,tsip_p            (score; resumable, one file per run)
       probe_order.py --summary base,lm,tsi_norev,tsip_p         (tables + paired bootstrap vs the first run)"""
import argparse, json, os, random, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
OUT = "outputs/probe"
QD = "Describe what happens in this video, in order."


def lo(t):
    return t[0].lower() + t[1:] if t else t


def probe_set(n_each=120):
    p = os.path.join(OUT, "probe_set.json")
    if os.path.exists(p):
        return json.load(open(p, encoding="utf-8"))
    argv, sys.argv = sys.argv, [sys.argv[0]]
    import count_aux as CA                     # runs its CLI loop over argv on import
    sys.argv = argv
    _, pool, _, per = CA.replay("outputs/train/tsi_norev")
    seen = {v for c in per for v in c["tsi_vids"]}
    caps = {}
    for l in open("outputs/tsi/half_captions.jsonl", encoding="utf-8"):
        x = json.loads(l); caps[x["vid"]] = (x["c1"].strip().rstrip("."), x["c2"].strip().rstrip("."))
    rnd = random.Random(0)
    S, U = sorted(pool & seen), sorted(pool - seen)
    rnd.shuffle(S); rnd.shuffle(U)
    out = [dict(vid=v, split="seen", c1=caps[v][0], c2=caps[v][1]) for v in S[:n_each]] + \
          [dict(vid=v, split="unseen", c1=caps[v][0], c2=caps[v][1]) for v in U[:n_each]]
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(p, "w", encoding="utf-8"), indent=0)
    print(f"pool {len(pool)} | seen {len(S)} | unseen {len(U)} | probe {len(out)}", flush=True)
    return out


def score(run, items):
    import torch
    import torch.nn.functional as F
    from vtc.core import VTModel, load_feats, MODEL_TAG
    path = os.path.join(OUT, f"order_{run}.jsonl")
    done = {json.loads(l)["vid"] for l in open(path, encoding="utf-8")} if os.path.exists(path) else set()
    if len(done) >= len(items):
        print(f"{run}: already complete", flush=True); return
    m = VTModel(vision_on_gpu=False)
    if run != "base":
        from peft import PeftModel
        m.model = PeftModel.from_pretrained(m.model, f"outputs/train/{run}/adapter").merge_and_unload()
    m.model.eval()
    W = m.model.lm_head.weight
    yes_id, no_id = m.ids("yes")[0], m.ids("no")[0]

    @torch.no_grad()
    def hidden(enc, q, order, ans):
        b = m.build(enc, q, order=order, answer=ans)
        ids, pl = b["input_ids"], b["prompt_len"]
        inp = torch.tensor([ids], device=m.device)
        kw = m.mm_kwargs([b["feats"]], [list(b["grid"])], inp)
        return m.model.model(input_ids=inp, use_cache=False, **kw).last_hidden_state[0], ids, pl, inp

    def seq_lp(enc, q, order, ans):
        h, ids, pl, inp = hidden(enc, q, order, ans)
        lg = (h[pl - 1:len(ids) - 1] @ W.T).float()
        return float(-F.cross_entropy(lg, inp[0, pl:], reduction="sum"))

    def yes_no(enc, q, order):
        h, ids, pl, inp = hidden(enc, q, order, "yes")
        lp = F.log_softmax((h[pl - 1] @ W.T).float(), -1)
        return float(lp[yes_id] - lp[no_id])

    t0 = time.time()
    with open(path, "a", encoding="utf-8") as fo:
        for k, it in enumerate(items):
            if it["vid"] in done:
                continue
            enc = load_feats(MODEL_TAG, "nextqa", it["vid"], 8)
            T = enc["grid"][0]
            c1, c2 = it["c1"], it["c2"]
            yw, yl = f"First, {lo(c1)}. Then, {lo(c2)}.", f"First, {lo(c2)}. Then, {lo(c1)}."
            q12 = f'Does "{lo(c1)}" happen before "{lo(c2)}" in this video?' + chr(10) + "Answer yes or no."
            q21 = f'Does "{lo(c2)}" happen before "{lo(c1)}" in this video?' + chr(10) + "Answer yes or no."
            r = dict(vid=it["vid"], split=it["split"])
            for tag, order in (("o", list(range(T))), ("r", list(range(T))[::-1])):
                r[f"Dw_{tag}"], r[f"Dl_{tag}"] = seq_lp(enc, QD, order, yw), seq_lp(enc, QD, order, yl)
                r[f"Q12_{tag}"], r[f"Q21_{tag}"] = yes_no(enc, q12, order), yes_no(enc, q21, order)
            fo.write(json.dumps(r) + "\n")
            if k % 40 == 0:
                fo.flush(); print(f"{run} {k}/{len(items)} {(time.time() - t0) / 60:.1f} min", flush=True)
    del m
    torch.cuda.empty_cache()
    print(f"{run} DONE {(time.time() - t0) / 60:.1f} min", flush=True)


def margins(run):
    rows = {}
    for l in open(os.path.join(OUT, f"order_{run}.jsonl"), encoding="utf-8"):
        x = json.loads(l)
        d = {}
        for f, (a_o, b_o, a_r, b_r) in (("D", ("Dw_o", "Dl_o", "Dw_r", "Dl_r")), ("Q", ("Q12_o", "Q21_o", "Q12_r", "Q21_r"))):
            mo, mr = x[a_o] - x[b_o], x[a_r] - x[b_r]
            d[f] = dict(mo=mo, mr=mr, v=(mo - mr) / 2, t=(mo + mr) / 2, acc_o=mo > 0, acc_r=mr < 0, cons=mo > 0 and mr < 0)
        rows[x["vid"]] = (x["split"], d)
    return rows


def boot(x, n=2000, seed=0):
    x = np.asarray(x, float)
    idx = np.random.default_rng(seed).integers(0, len(x), size=(n, len(x)))
    b = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def summary(runs):
    R = {r: margins(r) for r in runs}
    vids = sorted(set.intersection(*[set(R[r]) for r in runs]))
    print(f"videos scored by all runs: {len(vids)}")
    keys = (("mo", "m(orig)"), ("mr", "m(rev)"), ("v", "video part v"), ("t", "order-free t"))
    res = {}
    for f, unit in (("D", "nats, summed"), ("Q", "logit yes-no, symmetrised")):
        print(f"\n=== format {f} ({unit})")
        for split in ("seen", "unseen", "all"):
            vs = [v for v in vids if split == "all" or R[runs[0]][v][0] == split]
            print(f"-- {split} (n={len(vs)})")
            print(f"{'run':12s} " + " ".join(f"{lab:>22s}" for _, lab in keys) + f" {'acc_o':>6s} {'acc_r':>6s} {'cons':>6s}")
            for r in runs:
                cells = []
                for k, _ in keys:
                    mu, l_, h_ = boot([R[r][v][1][f][k] for v in vs])
                    cells.append(f"{mu:+7.2f} [{l_:+6.2f},{h_:+6.2f}]")
                acc = [100 * np.mean([R[r][v][1][f][k] for v in vs]) for k in ("acc_o", "acc_r", "cons")]
                print(f"{r:12s} " + " ".join(f"{c:>22s}" for c in cells) + " " + " ".join(f"{a:6.1f}" for a in acc))
                res[f"{f}/{split}/{r}"] = {k: boot([R[r][v][1][f][k] for v in vs]) for k, _ in keys} | \
                    {k: float(np.mean([R[r][v][1][f][k] for v in vs])) for k in ("acc_o", "acc_r", "cons")}
            for r in runs[1:]:
                for k in ("v", "t"):
                    mu, l_, h_ = boot([R[r][v][1][f][k] - R[runs[0]][v][1][f][k] for v in vs])
                    print(f"   paired {r} - {runs[0]}  {k}: {mu:+.2f} [{l_:+.2f}, {h_:+.2f}]")
                    res[f"{f}/{split}/{r}-{runs[0]}/{k}"] = (mu, l_, h_)
    out = os.path.join(OUT, f"summary_{'_'.join(runs)}.json")
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=None)
    ap.add_argument("--summary", default=None)
    a = ap.parse_args()
    items = probe_set()
    if a.runs:
        for r in a.runs.split(","):
            score(r, items)
    if a.summary:
        summary(a.summary.split(","))


if __name__ == "__main__":
    main()
