"""Infer, from the question text alone (no video), how time reversal permutes the answer options:
sigma[j] = index of the option that would be correct if the video were played backwards and option j
was correct for the original. Yes/no questions: sigma = swap if the answer would flip, else identity.
The same LLM (Qwen3.5-2B, text only, thinking off) is used; the video is never shown.
The per-question prefix (instructions, question, options) is encoded once and shared by the n queries.

usage: infer_sigma.py --out outputs/sigma/<name>.jsonl --benches tempcompass,vinoground,tomato,nextqa_dev"""
import argparse, json, os, sys, time
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vtc.core import VTModel, expand_cache
from vtc.benchmarks import LOADERS, _OPT_RE, LETTERS

NL = "\n"
SYS = ("You reason about how answers to questions about a video change if the video is played backwards "
       "(time-reversed). Things that flip under time reversal: direction of motion (left/right, up/down, "
       "towards/away, clockwise/counterclockwise), the order of events (before/after, first/then), and "
       "changes (bigger/smaller, opening/closing, appearing/disappearing). Things that do not flip: what "
       "objects or actions are present, counts, speed, colors, and reasons.")


def yn_prompt(q):
    return (f"{SYS}{NL}{NL}Yes/no question about a video: {q}{NL}{NL}"
            f"If the same video is played backwards, does the correct yes/no answer to this question flip? "
            f"Answer yes or no.")


def split_mc(q_stem, opts):
    lines = NL.join(f"{LETTERS[k]}. {o}" for k, o in enumerate(opts))
    head = f"{SYS}{NL}{NL}Question about a video: {q_stem}{NL}Options:{NL}{lines}{NL}{NL}"
    tails = [f"Suppose option {LETTERS[j]} is the correct answer for the original video. If the same video is "
             f"played backwards, which option is then correct? Answer with the option letter only."
             for j in range(len(opts))]
    return head, tails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--benches", default="tempcompass,vinoground,tomato,nextqa_dev")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    m = VTModel(vision_on_gpu=False)
    tok, dev, W = m.tok, m.device, m.model.lm_head.weight
    marker = "@@SPLIT@@"
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["qid"] for l in open(a.out, encoding="utf-8")}
    fo = open(a.out, "a", encoding="utf-8")
    t0 = time.time(); nq = 0
    for b in a.benches.split(","):
        for it in LOADERS[b]():
            if it["qid"] in done:
                continue
            q = it["question"]
            ms = list(_OPT_RE.finditer(q))
            if it["sub"] == "yn":
                head, tails = "", [yn_prompt(q.split(NL)[0])]
                cands = [tok("yes", add_special_tokens=False).input_ids[0], tok("no", add_special_tokens=False).input_ids[0]]
            elif len(ms) >= 2:
                opts = [mm.group(2) for mm in ms]
                head, tails = split_mc(q[:ms[0].start()].strip(), opts)
                cands = [tok(LETTERS[k], add_special_tokens=False).input_ids[0] for k in range(len(opts))]
            else:
                continue
            full = tok.apply_chat_template([{"role": "user", "content": head + marker}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            pre_txt, post_txt = full.split(marker)
            pids = tok(pre_txt, add_special_tokens=False).input_ids
            conts = [tok(t + post_txt, add_special_tokens=False).input_ids for t in tails]
            P = len(pids)
            with torch.no_grad():
                pos0 = torch.arange(P, device=dev).view(1, 1, P).expand(3, 1, P)
                out = m.model.model(input_ids=torch.tensor([pids], device=dev), position_ids=pos0, use_cache=True)
                B, L = len(conts), max(map(len, conts))
                inp = torch.zeros((B, L), dtype=torch.long, device=dev)
                for i, c in enumerate(conts):
                    inp[i, :len(c)] = torch.tensor(c, device=dev)
                c2 = expand_cache(out.past_key_values, B)
                pos = torch.arange(P, P + L, device=dev).view(1, 1, L).expand(3, B, L)
                h = m.model.model(input_ids=inp, past_key_values=c2, position_ids=pos, use_cache=True).last_hidden_state
                last = h[torch.arange(B, device=dev), torch.tensor([len(c) - 1 for c in conts], device=dev)]
                lp = F.log_softmax((last @ W.T).float(), -1)[:, cands]
            if it["sub"] == "yn":
                p_flip = torch.softmax(lp[0], 0)[0].item()
                rec = {"qid": it["qid"], "kind": "yn", "p_flip": p_flip, "sigma": [1, 0] if p_flip > 0.5 else [0, 1]}
            else:
                Pm = torch.softmax(lp, -1).tolist()
                n = len(Pm)
                rec = {"qid": it["qid"], "kind": "mc", "P": Pm, "sigma": [max(range(n), key=lambda k: Pm[j][k]) for j in range(n)]}
            fo.write(json.dumps(rec) + NL); nq += 1
            if nq % 500 == 0:
                fo.flush(); print(b, nq, f"{(time.time()-t0)/60:.1f} min", flush=True)
        fo.flush(); print("BENCH DONE", b, flush=True)
    print("DONE", nq, flush=True)


if __name__ == "__main__":
    main()
