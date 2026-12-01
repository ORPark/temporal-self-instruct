"""Stage 17 feasibility probe: peak GPU memory and time of one training micro-step at F frames.

Same setup as train.py (VTModel with the vision encoder off the GPU and precomputed features, LoRA r16/a32 on
the same LLM modules, gradient checkpointing, fp16 GradScaler, CE on the answer tokens). Features come from the
16-frame TOMATO store (the largest slot grid there); for F > 16 the 8 slots are tiled with increasing
timestamps, which gives the right token count for the memory measurement (content does not matter here).
Each F runs one main forward/backward plus one auxiliary forward/backward, like a train.py micro-step with an
aux QA, and reports torch.cuda.max_memory_allocated. An OOM is caught and reported.
usage: mem_probe.py --frames 16,24,32 --out outputs/probe/mem_f.json"""
import argparse, glob, json, os, sys, time
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vtc.core import VTModel, MODEL_TAG

Q = ("The red ball moves across the frame while two other balls keep moving at a constant speed in the "
     "background. How does the speed of the red ball change over the course of the whole video?\n"
     "A. It speeds up.\nB. It slows down.\nC. It keeps a constant speed.\nD. It does not move at all.\n"
     "Answer with the option's letter from the given choices directly.")


def tiled(enc, T):
    """enc with T slots: the first T slots, or the 8 slots repeated with timestamps continuing."""
    f, ts, (t0, h, w) = enc["feats"], list(enc["ts"]), enc["grid"]
    dt = ts[1] - ts[0]
    reps = -(-T // t0)
    feats = torch.cat([f] * reps, 0)[:T]
    ts_all = [ts[0] + k * dt for k in range(T)]
    return {"feats": feats, "grid": (T, h, w), "ts": ts_all}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="16,24,32")
    ap.add_argument("--out", default="outputs/probe/mem_f.json")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join("data", "feats", MODEL_TAG, "tomato_f16", "*.pt")))
    best = max(files[:400], key=lambda p: (lambda e: e["grid"][1] * e["grid"][2])(torch.load(p, weights_only=False)))
    base = torch.load(best, weights_only=False)
    print("source", best, "grid", base["grid"], flush=True)

    m = VTModel(vision_on_gpu=False)
    from peft import LoraConfig, get_peft_model
    m.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                     target_modules=r".*language_model.*\.(in_proj_qkv|in_proj_z|out_proj|q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$")
    pm = get_peft_model(m.model, cfg)
    pm.train()        # HF gradient checkpointing is active only in training mode (as in train.py / train_ordo.py)
    inner = pm.base_model.model
    lm = inner.model
    m.model = inner
    W = inner.lm_head.weight
    dev = m.device
    scaler = torch.amp.GradScaler("cuda", init_scale=32.0, enabled=(m.dtype == torch.float16))

    def step(enc, ans):
        b = m.build(enc, Q, order=list(range(enc["grid"][0])), answer=ans)
        ids, pl = b["input_ids"], b["prompt_len"]
        inp = torch.tensor([ids], device=dev)
        kw = m.mm_kwargs([b["feats"]], [list(b["grid"])], inp)
        h = lm(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, **kw).last_hidden_state
        loss = F.cross_entropy((h[0, pl - 1:len(ids) - 1] @ W.T).float(), torch.tensor(ids[pl:], device=dev))
        scaler.scale(loss).backward()
        return len(ids)

    res = {"source": best, "grid": list(base["grid"]), "gpu": torch.cuda.get_device_name(0),
           "total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2), "runs": []}
    for Fr in [int(x) for x in a.frames.split(",")]:
        enc = tiled(base, Fr // 2)
        pm.zero_grad(set_to_none=True); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        try:
            n = step(enc, "A")
            step(enc, "B")                       # auxiliary item in the same micro-step
            torch.cuda.synchronize()
            r = {"frames": Fr, "slots": Fr // 2, "seq_len": n, "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                 "sec": round(time.time() - t0, 1), "ok": True}
        except torch.cuda.OutOfMemoryError as e:
            r = {"frames": Fr, "slots": Fr // 2, "ok": False, "error": "OOM", "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
        print(json.dumps(r), flush=True)
        res["runs"].append(r)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("SAVED", a.out, flush=True)


if __name__ == "__main__":
    main()
