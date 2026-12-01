"""Stage 17: ORDO-style training (paper Sec. 3.4) for arm A (re-implemented curriculum) and arm B (A mixed with
real-footage items and TSI).

Each optimisation step has `accum` micro-steps; each micro-step takes one curriculum item and one replay item
(the paper pairs every curriculum example with one replay example):
  L = CE(answer letter + <|im_end|> + newline | video, question)          (eq. 2; ours adds the end tokens)
    + rep_lam * KL(target || p_model) over the option letters             (eq. 3; target = frozen base)
The two parts are back-propagated one after the other (memory). Curriculum items come from weighted sources:
  --mix store:meta:weight[,store:meta:weight...]  (pre-rendered and encoded clips, see make_ordo.py)
  --tsi_w w                                       (TSI order questions on NExT-QA pool videos, no reversal)
A source is drawn per micro-step from a seed-specific stream; inside a source items are taken in a shuffled
order without repetition until it runs out. Same optimiser and LoRA as train.py (r16/a32, dropout 0.05, all
attention, linear-attention and MLP projections of the LLM; AdamW lr 1e-4, 5% warm-up, cosine to 0.1x, clip
1.0, fp16 GradScaler; vision encoder frozen, features precomputed).
usage: train_ordo.py --out outputs/train/ordoA_s1 --seed 1 --steps 250 --frames 16
                     --mix ordoA:outputs/ordo/ordoA_train_f16.jsonl:1.0 --replay outputs/ordo/replay_f16.jsonl"""
import argparse, json, math, os, random, sys, time
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vtc.core import VTModel, load_feats, MODEL_TAG


def tsi_items(path):
    """(vid, c1, c2) with the stage-6 filter (Jaccard of normalised words < 0.6), as train.py --tsi_unit half."""
    import re
    norm = lambda s: re.sub(r"[^a-z0-9 ]", " ", s.lower())
    out = []
    for l in open(path, encoding="utf-8"):
        x = json.loads(l)
        w1, w2 = set(norm(x["c1"]).split()), set(norm(x["c2"]).split())
        if w1 and w2 and len(w1 & w2) / len(w1 | w2) < 0.6:
            out.append((x["vid"], x["c1"].strip().rstrip("."), x["c2"].strip().rstrip(".")))
    return out


def tsi_question(c1, c2, r):
    """train.py TSI question without reversal: yes/no (half) or two-option order MC (half)."""
    lo = lambda t: t[0].lower() + t[1:] if t else t
    if r.random() < 0.5:
        x, y = (c1, c2) if r.random() < 0.5 else (c2, c1)
        return f'Does "{lo(x)}" happen before "{lo(y)}" in this video?\nAnswer yes or no.', ("yes" if (x, y) == (c1, c2) else "no")
    first = r.random() < 0.5
    oa, ob = f"{c1}, then {lo(c2)}", f"{c2}, then {lo(c1)}"
    if not first:
        oa, ob = ob, oa
    return ("Which option describes the order of events in this video?\n" + f"A. {oa}\nB. {ob}\n"
            + "Answer with the option's letter from the given choices directly."), ("A" if first else "B")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--mix", required=True)
    ap.add_argument("--tsi_w", type=float, default=0.0)
    ap.add_argument("--tsi_path", default="outputs/tsi/half_captions.jsonl")
    ap.add_argument("--replay", default="")
    ap.add_argument("--rep_lam", type=float, default=1.0)
    ap.add_argument("--gc", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    random.seed(a.seed); torch.manual_seed(a.seed)

    # ---- data
    srcs, weights = [], []
    for spec in a.mix.split(","):
        store, meta, w = spec.rsplit(":", 2)
        items = [json.loads(l) for l in open(meta, encoding="utf-8")]
        random.Random(a.seed * 7 + len(srcs)).shuffle(items)
        srcs.append({"kind": "clip", "store": store, "items": items, "ptr": 0}); weights.append(float(w))
        print(f"source {store}: {len(items)} clips, weight {w}", flush=True)
    if a.tsi_w > 0:
        ti = tsi_items(a.tsi_path)
        random.Random(a.seed * 7 + 99).shuffle(ti)
        srcs.append({"kind": "tsi", "store": "nextqa", "items": ti, "ptr": 0}); weights.append(a.tsi_w)
        print(f"source tsi: {len(ti)} videos, weight {a.tsi_w}", flush=True)
    rep = [json.loads(l) for l in open(a.replay, encoding="utf-8")] if a.replay and a.rep_lam > 0 else []
    random.Random(a.seed * 7 + 55).shuffle(rep)
    print(f"replay items {len(rep)}", flush=True)
    pick = random.Random(a.seed + 17)                  # source choice and TSI question draws

    # ---- model
    m = VTModel(vision_on_gpu=False)
    from peft import LoraConfig, get_peft_model
    if a.gc:
        m.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, bias="none",
                     target_modules=r".*language_model.*\.(in_proj_qkv|in_proj_z|out_proj|q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$")
    pm = get_peft_model(m.model, cfg)
    pm.print_trainable_parameters()
    inner = pm.base_model.model
    lm = inner.model
    m.model = inner
    W = inner.lm_head.weight
    dev = m.device
    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    warm = max(1, int(0.05 * a.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))))
    scaler = torch.amp.GradScaler("cuda", init_scale=32.0, growth_interval=100, enabled=(m.dtype == torch.float16))
    pm.train()

    def hidden(b):
        ids = torch.tensor([b["input_ids"]], device=dev)
        kw = m.mm_kwargs([b["feats"]], [list(b["grid"])], ids)
        return lm(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, **kw).last_hidden_state[0]

    def next_item(s):
        it = s["items"][s["ptr"] % len(s["items"])]; s["ptr"] += 1
        return it

    log = open(os.path.join(a.out, "log.jsonl"), "w")
    t0, rp, agg = time.time(), 0, {}
    for step in range(a.steps):
        for micro in range(a.accum):
            s = srcs[pick.choices(range(len(srcs)), weights)[0]]
            it = next_item(s)
            if s["kind"] == "clip":
                enc = load_feats(MODEL_TAG, s["store"], it["id"], a.frames)
                q, ans, fam = it["question"], it["answer"], f"{s['store']}:{it['prim']}"
            else:
                vid, c1, c2 = it
                enc = load_feats(MODEL_TAG, "nextqa", vid, a.frames)
                q, ans = tsi_question(c1, c2, pick); fam = "tsi"
            b = m.build(enc, q, order=list(range(enc["grid"][0])), answer=ans)
            h = hidden(b)
            pl, ids = b["prompt_len"], b["input_ids"]
            ce = F.cross_entropy((h[pl - 1:len(ids) - 1] @ W.T).float(), torch.tensor(ids[pl:], device=dev))
            scaler.scale(ce / a.accum).backward()
            agg.setdefault("ce", []).append(ce.item()); agg.setdefault(f"ce/{fam}", []).append(ce.item())
            if rep:
                x = rep[rp % len(rep)]; rp += 1
                br = m.build(load_feats(MODEL_TAG, "nextqa", x["vid"], a.frames), x["question"])
                hr = hidden(br)[-1]
                lid = [m.ids(L)[0] for L in x["letters"]]
                logp = torch.log_softmax((hr @ W[lid].T).float(), -1)
                tgt = torch.tensor(x["target"], device=dev).clamp_min(1e-8)
                kl = (tgt * (tgt.log() - logp)).sum()
                scaler.scale(a.rep_lam * kl / a.accum).backward()
                agg.setdefault("kl", []).append(kl.item())
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        if (step + 1) % a.log_every == 0 or step == a.steps - 1:
            el = time.time() - t0
            rec = {k: round(sum(v) / len(v), 4) for k, v in agg.items()}
            rec.update(step=step + 1, lr=round(sched.get_last_lr()[0], 7), gnorm=round(float(gn), 3), min=round(el / 60, 1),
                       eta_min=round(el / (step + 1) * (a.steps - step - 1) / 60, 1), mem=round(torch.cuda.max_memory_allocated() / 1e9, 2))
            log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
            agg = {}
    pm.save_pretrained(os.path.join(a.out, "adapter"))
    print("SAVED", flush=True)


if __name__ == "__main__":
    main()
