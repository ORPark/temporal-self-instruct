"""Stage 24: TEMPLE-style DPO stages (pre-SFT alignment), reimplemented after github.com/lscpku/TEMPLE train_scripts
(swift rlhf --rlhf_type dpo). One stage per difficulty level in curriculum order (default 4 then 2 = easiest first);
each stage is one epoch over that level's pairs (temple_data.py), and the next stage starts from the merged model
(TEMPLE merges the previous LoRA before the next stage). Reference model = the model at the start of the stage
(LoRA disabled). Loss: sigmoid DPO, beta 0.1 (ms-swift / TRL default; TEMPLE sets none), summed response log-probs,
no NLL term. LoRA r32, alpha 64, on all linear layers of the language model (our LoRA target set), vision frozen
(features are cached). lr 5e-6, warmup 5%, cosine, effective batch 16 (micro-batch 1, accumulation 16).
Input per pair: Qwen chat template, no system prompt, user = [video (4 slots, <t seconds> before each), prompt text],
enable_thinking=False; response = summary + "<|im_end|>\n", truncated to --max_resp tokens.
Output: <out>/stage_m<level>/adapter for each stage, in order (pass them to train.py / eval_bench.py --pre_adapters).
usage: train_dpo.py --pairs outputs/temple/2b/pairs.jsonl --out outputs/train/temple_dpo_s1 --seed 1"""
import argparse, json, math, os, random, sys, time
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vtc.core import VTModel, load_feats, MODEL_TAG, merge_adapters

TARGET = r".*language_model.*\.(in_proj_qkv|in_proj_z|out_proj|q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--levels", default="4,2", help="curriculum order (easiest first)")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--max_resp", type=int, default=512)
    ap.add_argument("--gc", type=int, default=1)
    ap.add_argument("--max_pairs", type=int, default=0, help="smoke: pairs per stage")
    ap.add_argument("--pre_adapters", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    random.seed(a.seed); torch.manual_seed(a.seed)
    pairs = [json.loads(l) for l in open(a.pairs, encoding="utf-8")]
    m = VTModel(vision_on_gpu=False)
    m.model = merge_adapters(m.model, a.pre_adapters)
    from peft import LoraConfig, get_peft_model
    dev = m.device
    eot = m.ids("<|im_end|>\n")
    logf = open(os.path.join(a.out, "log.jsonl"), "w")
    done_adapters = []
    for level in [int(x) for x in a.levels.split(",")]:
        P = [p for p in pairs if p["level"] == level]
        random.Random(a.seed * 100 + level).shuffle(P)
        if a.max_pairs:
            P = P[:a.max_pairs]
        if a.gc:
            m.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.05, bias="none", target_modules=TARGET)
        pm = get_peft_model(m.model, cfg)
        pm.print_trainable_parameters()
        inner = pm.base_model.model
        lm, W = inner.model, inner.lm_head.weight
        params = [p for p in pm.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
        steps = max(1, math.ceil(len(P) / a.accum))
        warm = max(1, int(0.05 * steps))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
        scaler = torch.amp.GradScaler("cuda", init_scale=32.0, growth_interval=100, enabled=(m.dtype == torch.float16))
        print(f"stage m={level}: {len(P)} pairs, {steps} optimizer steps", flush=True)

        def seq_logp(ids, plen, feats, grid):
            inp = torch.tensor([ids], device=dev)
            kw = m.mm_kwargs([feats], [list(grid)], inp)
            h = lm(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, **kw).last_hidden_state
            logits = (h[0, plen - 1:len(ids) - 1] @ W.T).float()
            return torch.log_softmax(logits, -1).gather(1, torch.tensor(ids[plen:], device=dev)[:, None]).sum()

        pm.train()
        t0, agg = time.time(), {}
        for k, p in enumerate(P):
            enc = load_feats(MODEL_TAG, "nextqa", p["vid"], 8)
            b = m.build(enc, p["prompt"])
            ids0, plen = b["input_ids"], b["prompt_len"]
            seqs = [ids0 + m.ids(r)[:a.max_resp] + eot for r in (p["chosen"], p["rejected"])]
            with torch.no_grad(), pm.disable_adapter():
                ref = [seq_logp(s, plen, b["feats"], b["grid"]).item() for s in seqs]
            pol = [seq_logp(s, plen, b["feats"], b["grid"]) for s in seqs]
            margin = (pol[0] - ref[0]) - (pol[1] - ref[1])
            loss = -F.logsigmoid(a.beta * margin)
            scaler.scale(loss / a.accum).backward()
            for key, val in (("loss", loss.item()), ("margin", margin.item()), ("acc", float(margin.item() > 0)),
                             ("ref_acc", float(ref[0] > ref[1]))):
                agg.setdefault(key, []).append(val)
            if (k + 1) % a.accum == 0 or k == len(P) - 1:
                scaler.unscale_(opt)
                gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
                st = (k + 1 + a.accum - 1) // a.accum
                if st % 5 == 0 or k == len(P) - 1:
                    rec = {"level": level, "step": st, **{kk: sum(v) / len(v) for kk, v in agg.items()}, "gnorm": gn,
                           "lr": sched.get_last_lr()[0], "min": (time.time() - t0) / 60}
                    print(rec, flush=True); logf.write(json.dumps(rec) + "\n"); logf.flush(); agg = {}
        sd = os.path.join(a.out, f"stage_m{level}", "adapter")
        pm.save_pretrained(sd)
        done_adapters.append(sd)
        pm.eval()
        m.model = pm.merge_and_unload()     # next stage starts from (and is referenced against) the merged model
        if a.gc:
            m.model.gradient_checkpointing_disable()
    json.dump({"adapters": done_adapters}, open(os.path.join(a.out, "adapters.json"), "w"), indent=1)
    print("ADAPTERS", ",".join(done_adapters), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
