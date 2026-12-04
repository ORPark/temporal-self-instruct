"""Stage 20: knowing vs using on the SAME model and the SAME items, and the TAI inference baseline on our scoring.

Position (2026-12-04, user): the model already has the temporal information (knowing) and does not use it in its
answer (using); self-instruct (TSI) turns it into use. Prior work shows the signal in visual tokens (T3, ICLR 2025)
and in mid-layer activations (Before It Fades / TAI, NeurIPS 2026), never on our model and items. This script
measures both quantities on one item set, and re-implements TAI so the tool and the trained model are compared
on the same backbone, items and scoring.

Items (probe mode): TempCompass yes/no items whose gold answer flips under slot reversal (rules_v2 sigma == [1, 0],
valid): 1,170 items, 307 videos. Each item is shown in the original slot order and in the reversed one (clock kept
increasing, as the benchmark rev perturbation), so the label flips while the question text stays the same: a
probe that reads only the question is at 50 % by construction.

modes
  probe  For orig and rev: the last prompt token's output of every decoder layer (fp16), the yes/no option scores;
         plus a video-irrelevant control question per video (TAI's control).  -> outputs/knowing/<name>/probe.npz
  tai    TAI (Before It Fades): tau = h_Lsrc(input) - h_Lsrc(reversed input) at the last prompt token; for every
         layer l > Lsrc the last prompt token gets h_l += beta * w_l * tau, w_l = tauhat_l / tauhat_Lsrc, with
         Lsrc and tauhat from the model's own profile (knowing_analyze.py, 50 fixed items as in TAI). Applied to
         both orientations (the reversed input's own contrast is -tau), so the output is a normal eval dir:
         s_orig / s_rev are TAI scores, s_plain_orig / s_plain_rev the plain ones.  -> outputs/eval/<name>/
usage: knowing_tai.py probe --name base [--adapter dir] [--limit N]
       knowing_tai.py tai --name base_tai_b0.7 --profile outputs/knowing/base/profile.json --beta 0.7 [--adapter dir]"""
import argparse, json, os, sys, time
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vtc.core import VTModel, load_feats, expand_cache, MODEL_TAG
from vtc.benchmarks import LOADERS, metrics

CTRL_Q = "Does a week have seven days?\nPlease answer yes or no:"
YN = [["yes", "Yes"], ["no", "No"]]


@torch.no_grad()
def score_hooked(m, enc, questions, options_list, order, max_batch=16, cap=(), inj=None):
    """VTModel.score_options with forward hooks on decoder layers at each question's last prompt token.
    cap: 0-based layer indices whose output is captured -> caps[li][qi] (float32, cpu).
    inj: ({li: coef}, {qi: vec}) adds coef * vec[qi] to the output of layer li at that position."""
    cache, rope_delta, P, ts, n = m.prefix_cache(enc, order)
    flat = []
    for qi, (q, opts) in enumerate(zip(questions, options_list)):
        _, suffix = m.split_prefix(m.prompt_text(q, ts, n))
        sids = m.ids(suffix)
        var = [(oj, m.ids(v)) for oj, o in enumerate(opts) for v in ([o] if isinstance(o, str) else o)]
        if all(len(c) == 1 for _, c in var):
            flat.append((qi, sids, [(oj, len(sids) - 1, c) for oj, c in var]))
        else:
            for oj, c in var:
                flat.append((qi, sids + c, [(oj, len(sids) - 1, c)]))
    layers = m.model.model.language_model.layers
    st = {}
    caps = defaultdict(dict)

    def cap_hook(li):
        def f(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            hs = h[st["rows"], st["cols"]].float().cpu()
            for r, qi in enumerate(st["qis"]):
                caps[li].setdefault(qi, hs[r])
        return f

    def inj_hook(coef):
        def f(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            sel = [r for r, qi in enumerate(st["qis"]) if qi in inj[1]]
            if not sel:
                return None
            h = h.clone()
            rr, cc = st["rows"][sel], st["cols"][sel]
            vec = torch.stack([inj[1][st["qis"][r]] for r in sel]).to(h.device, torch.float32)
            h[rr, cc] = (h[rr, cc].float() + coef * vec).to(h.dtype)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return f

    hs_ = [layers[li].register_forward_hook(cap_hook(li)) for li in cap]
    if inj:
        hs_ += [layers[li].register_forward_hook(inj_hook(c)) for li, c in inj[0].items() if c != 0]
    raw = [[[] for _ in opts] for opts in options_list]
    first = [None] * len(questions)
    W = m.model.lm_head.weight
    try:
        for b0 in range(0, len(flat), max_batch):
            chunk = flat[b0:b0 + max_batch]
            B, L = len(chunk), max(len(x[1]) for x in chunk)
            inp = torch.zeros((B, L), dtype=torch.long, device=m.device)
            for b, x in enumerate(chunk):
                inp[b, :len(x[1])] = torch.tensor(x[1], device=m.device)
            st["rows"] = torch.arange(B, device=m.device)
            st["cols"] = torch.tensor([x[2][0][1] for x in chunk], device=m.device)
            st["qis"] = [x[0] for x in chunk]
            c2 = expand_cache(cache, B)
            pos = torch.arange(P, P + L, device=m.device).view(1, 1, L).expand(3, B, L) + rope_delta.view(1, -1, 1)
            h = m.model.model(input_ids=inp, past_key_values=c2, position_ids=pos, use_cache=True).last_hidden_state
            rows, cols, meta = [], [], []
            for b, (qi, seq, tl) in enumerate(chunk):
                for oj, s0, c in tl:
                    for t in range(len(c)):
                        rows.append(b); cols.append(s0 + t); meta.append((qi, oj, t, c[t], len(c)))
            hh = h[torch.tensor(rows, device=m.device), torch.tensor(cols, device=m.device)]
            lp = F.log_softmax((hh @ W.T).float(), -1)
            tg = torch.tensor([x[3] for x in meta], device=m.device)
            tok_lp = lp.gather(-1, tg[:, None])[:, 0].tolist()
            am = lp.argmax(-1).tolist()
            acc = {}
            for (qi, oj, t, _, cl), v, a_ in zip(meta, tok_lp, am):
                acc.setdefault((qi, oj), 0.0)
                acc[(qi, oj)] += v
                if t == cl - 1:
                    raw[qi][oj].append(acc.pop((qi, oj)))
                if t == 0 and first[qi] is None:
                    first[qi] = a_
            del c2, h, hh, lp
    finally:
        for x in hs_:
            x.remove()
    scores = [[float(torch.logsumexp(torch.tensor(v), 0)) for v in r] for r in raw]
    return scores, first, caps


def odd_yn_items():
    sig = {}
    for l in open("outputs/sigma/rules_v2.jsonl", encoding="utf-8"):
        r = json.loads(l); sig[r["qid"]] = r
    return [it for it in LOADERS["tempcompass"]() if it["sub"] == "yn" and sig.get(it["qid"], {}).get("valid")
            and sig[it["qid"]]["sigma"] == [1, 0]]


def load_model(a):
    m = VTModel(vision_on_gpu=False)
    if a.adapter:
        from peft import PeftModel
        m.model = PeftModel.from_pretrained(m.model, a.adapter).merge_and_unload(); m.model.eval()
    return m


def run_probe(a):
    m = load_model(a)
    nL = m.n_layers
    items = odd_yn_items()
    byvid = defaultdict(list)
    for it in items:
        byvid[it["vid"]].append(it)
    vids = sorted(byvid)[:a.limit] if a.limit else sorted(byvid)
    out = {k: [] for k in ("H_orig", "H_rev", "S_orig", "S_rev", "gold", "qid", "vid", "dim",
                           "Hc_orig", "Hc_rev", "Sc_orig", "Sc_rev", "cvid")}
    t0 = time.time()
    for k, vid in enumerate(vids):
        its = byvid[vid]
        enc = load_feats(MODEL_TAG, "tempcompass", vid, 8)
        T = enc["grid"][0]
        qs = [it["question"] for it in its] + [CTRL_Q]
        opts = [it["options"] for it in its] + [YN]
        for p, order in (("orig", list(range(T))), ("rev", list(range(T))[::-1])):
            sc, _, caps = score_hooked(m, enc, qs, opts, order, max_batch=a.max_batch, cap=range(nL))
            H = torch.stack([torch.stack([caps[li][qi] for li in range(nL)]) for qi in range(len(qs))]).half().numpy()
            out[f"H_{p}"].append(H[:-1]); out[f"Hc_{p}"].append(H[-1:])
            out[f"S_{p}"] += sc[:-1]; out[f"Sc_{p}"] += sc[-1:]
        out["gold"] += [it["gold"] for it in its]; out["qid"] += [it["qid"] for it in its]
        out["vid"] += [vid] * len(its); out["dim"] += [it["dim"] for it in its]; out["cvid"].append(vid)
        if k % 25 == 0:
            el = time.time() - t0
            print(f"{k + 1}/{len(vids)} videos {el / 60:.1f} min eta {el / (k + 1) * (len(vids) - k - 1) / 60:.1f} min", flush=True)
    od = os.path.join("outputs/knowing", a.name); os.makedirs(od, exist_ok=True)
    np.savez(os.path.join(od, "probe.npz"),
             **{k: (np.concatenate(v) if k.startswith("H") else np.array(v)) for k, v in out.items()})
    print("DONE probe", a.name, len(out["gold"]), "items", len(vids), "videos", f"{(time.time() - t0) / 60:.1f} min", flush=True)


def run_tai(a):
    prof = json.load(open(a.profile))
    Ls = prof["L_src"]                                  # 1-indexed layer (output of layers[Ls - 1])
    w = prof["tau_hat"]                                 # w[l - 1] = tauhat of layer l
    coef = {l - 1: a.beta * w[l - 1] / w[Ls - 1] for l in range(Ls + 1, len(w) + 1)}
    m = load_model(a)
    od = os.path.join("outputs/eval", a.name); os.makedirs(od, exist_ok=True)
    json.dump({"profile": a.profile, "L_src": Ls, "beta": a.beta, "coef": coef, "adapter": a.adapter},
              open(os.path.join(od, "tai_args.json"), "w"), indent=1)
    for bench in a.benches.split(","):
        path = os.path.join(od, f"{bench}_f8.jsonl")
        done = {json.loads(l)["qid"] for l in open(path, encoding="utf-8")} if os.path.exists(path) else set()
        byvid = defaultdict(list)
        for it in LOADERS[bench]():
            if it["qid"] not in done:
                byvid[(it["store"], it["vid"])].append(it)
        keys = sorted(byvid)[:a.limit] if a.limit else sorted(byvid)
        t0 = time.time()
        with open(path, "a", encoding="utf-8") as fo:
            for k, (store, vid) in enumerate(keys):
                its = byvid[(store, vid)]
                try:
                    enc = load_feats(MODEL_TAG, store, vid, 8)
                except FileNotFoundError:
                    print("MISSING", store, vid, flush=True); continue
                T = enc["grid"][0]
                qs, opts = [it["question"] for it in its], [it["options"] for it in its]
                ords = {"orig": list(range(T)), "rev": list(range(T))[::-1]}
                plain, hsrc = {}, {}
                for p, o in ords.items():
                    sc, fi, caps = score_hooked(m, enc, qs, opts, o, a.max_batch, cap=[Ls - 1])
                    plain[p] = (sc, fi); hsrc[p] = caps[Ls - 1]
                res = {}
                for p, o in ords.items():
                    q_ = "rev" if p == "orig" else "orig"
                    tau = {qi: hsrc[p][qi] - hsrc[q_][qi] for qi in range(len(qs))}
                    sc, fi, _ = score_hooked(m, enc, qs, opts, o, a.max_batch, inj=(coef, tau))
                    res[p] = (sc, fi)
                for i, it in enumerate(its):
                    rec = {kk: vv for kk, vv in it.items() if kk not in ("question", "options")}
                    rec["n_opt"] = len(it["options"])
                    rec["opt_first_ids"] = [m.ids(o[0])[0] for o in it["options"]]     # as eval_bench.py
                    for p in ords:
                        rec[f"s_{p}"], rec[f"first_{p}"] = res[p][0][i], res[p][1][i]
                        rec[f"s_plain_{p}"] = plain[p][0][i]
                    rec["pred"] = int(np.argmax(rec["s_orig"]))
                    fo.write(json.dumps(rec) + "\n")
                if k % 50 == 0:
                    el = time.time() - t0
                    print(f"{bench} {k + 1}/{len(keys)} videos {el / 60:.1f} min eta {el / (k + 1) * (len(keys) - k - 1) / 60:.1f} min", flush=True)
        recs = [json.loads(l) for l in open(path, encoding="utf-8")]
        print(bench, json.dumps({k: round(v, 2) for k, v in metrics(recs).items()}), flush=True)
    if a.limit:
        return
    allr = []
    for bench in a.benches.split(","):
        allr += [json.loads(l) for l in open(os.path.join(od, f"{bench}_f8.jsonl"), encoding="utf-8")]
    summ = {k: round(v, 2) for k, v in metrics(allr).items()}
    json.dump(summ, open(os.path.join(od, "summary_f8.json"), "w"), indent=1)
    print("SUMMARY", json.dumps(summ), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["probe", "tai"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_batch", type=int, default=16)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--beta", type=float, default=0.7)
    ap.add_argument("--benches", default="tempcompass,vinoground,tomato")
    a = ap.parse_args()
    torch.manual_seed(0)
    run_probe(a) if a.mode == "probe" else run_tai(a)


if __name__ == "__main__":
    main()
