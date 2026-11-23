"""Infer, from the question text alone (no video), how time reversal permutes the answer options:
sigma[j] = index of the option that would be correct if the video were played backwards and option j
was correct for the original. Yes/no questions: sigma = swap if the answer would flip, else identity.
The same LLM (Qwen3.5-2B, text only, thinking off) is used; the video is never shown.

usage: infer_sigma.py --out outputs/sigma/<name>.jsonl --benches tempcompass,vinoground,tomato,nextqa_dev"""
import argparse, json, os, sys, time
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vtc.core import VTModel
from vtc.benchmarks import LOADERS, _OPT_RE, LETTERS

SYS = ("You reason about how answers to questions about a video change if the video is played backwards "
       "(time-reversed). Things that flip under time reversal: direction of motion (left/right, up/down, "
       "towards/away, clockwise/counterclockwise), the order of events (before/after, first/then), and "
       "changes (bigger/smaller, opening/closing, appearing/disappearing). Things that do not flip: what "
       "objects or actions are present, counts, speed, colors, and reasons.")


def mc_prompt(q_stem, opts, j):
    lines = "\n".join(f"{LETTERS[k]}. {o}" for k, o in enumerate(opts))
    return (f"{SYS}\n\nQuestion about a video: {q_stem}\nOptions:\n{lines}\n\n"
            f"Suppose option {LETTERS[j]} is the correct answer for the original video. If the same video is "
            f"played backwards, which option is then correct? Answer with the option letter only.")


def yn_prompt(q):
    return (f"{SYS}\n\nYes/no question about a video: {q}\n\n"
            f"If the same video is played backwards, does the correct yes/no answer to this question flip? "
            f"Answer yes or no.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--benches", default="tempcompass,vinoground,tomato,nextqa_dev")
    ap.add_argument("--batch", type=int, default=24)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    m = VTModel(vision_on_gpu=False)
    tok = m.tok
    W = m.model.lm_head.weight
    jobs = []  # (qid, kind, j, prompt, cand_token_ids)
    for b in a.benches.split(","):
        for it in LOADERS[b]():
            q = it["question"]
            ms = list(_OPT_RE.finditer(q))
            if it["sub"] == "yn":
                cands = [tok("yes", add_special_tokens=False).input_ids[0], tok("no", add_special_tokens=False).input_ids[0]]
                jobs.append((it["qid"], "yn", 0, yn_prompt(q.split("\n")[0]), cands))
            elif len(ms) >= 2:
                opts = [mm.group(2) for mm in ms]
                stem = q[:ms[0].start()].strip()
                # the vinoground video question names the clip-order structure in the stem; keep it verbatim
                cands = [tok(LETTERS[k], add_special_tokens=False).input_ids[0] for k in range(len(opts))]
                for j in range(len(opts)):
                    jobs.append((it["qid"], "mc", j, mc_prompt(stem, opts, j), cands))
    print("prompts", len(jobs), flush=True)
    res = {}
    t0 = time.time()
    for b0 in range(0, len(jobs), a.batch):
        ch = jobs[b0:b0 + a.batch]
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False) for _, _, _, p, _ in ch]
        enc = [tok(t, add_special_tokens=False).input_ids for t in texts]
        L = max(map(len, enc))
        inp = torch.zeros((len(ch), L), dtype=torch.long, device=m.device); att = torch.zeros_like(inp)
        for i, e in enumerate(enc):
            inp[i, :len(e)] = torch.tensor(e, device=m.device); att[i, :len(e)] = 1
        with torch.no_grad():
            h = m.model.model(input_ids=inp, attention_mask=att).last_hidden_state
            last = h[torch.arange(len(ch), device=m.device), torch.tensor([len(e) - 1 for e in enc], device=m.device)]
            lp = F.log_softmax((last @ W.T).float(), -1)
        for i, (qid, kind, j, _, cands) in enumerate(ch):
            sc = lp[i, cands].tolist()
            res.setdefault(qid, {"kind": kind, "rows": {}})["rows"][j] = sc
        if (b0 // a.batch) % 100 == 0:
            print(b0, len(jobs), f"{(time.time()-t0)/60:.1f} min", flush=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for qid, r in res.items():
            if r["kind"] == "yn":
                p_flip = torch.softmax(torch.tensor(r["rows"][0]), 0)[0].item()
                f.write(json.dumps({"qid": qid, "kind": "yn", "p_flip": p_flip, "sigma": [1, 0] if p_flip > 0.5 else [0, 1]}) + "\n")
            else:
                n = len(r["rows"])
                P = [torch.softmax(torch.tensor(r["rows"][j]), 0).tolist() for j in range(n)]
                sigma = [max(range(n), key=lambda k: P[j][k]) for j in range(n)]
                f.write(json.dumps({"qid": qid, "kind": "mc", "P": P, "sigma": sigma}) + "\n")
    print("DONE", len(res), flush=True)


if __name__ == "__main__":
    main()
