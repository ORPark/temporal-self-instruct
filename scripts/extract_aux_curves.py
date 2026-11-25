"""Step-wise auxiliary-task loss curves from existing training logs (no new training).
Logged aux losses (tsi / swap / aot) are the mean cross-entropy over the answer tokens
("<answer><|im_end|>\n"). The decision-token estimate multiplies by the number of answer tokens, assuming
the trailing <|im_end|> and newline tokens cost ~0 (they follow a one-word answer deterministically).
Chance level for the binary decision is ln 2 = 0.693.
usage: extract_aux_curves.py [--out outputs/curves/aux_loss_curves.csv]"""
import argparse, csv, json, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

RUNS = {  # run dir -> list of (aux key, answer strings used by that task)
    "tsi": [("tsi", ["yes", "no", "A", "B"])],
    "tsi_s2": [("tsi", ["yes", "no", "A", "B"])],
    "tsi_norev": [("tsi", ["yes", "no", "A", "B"])],
    "tsi_norev_s2": [("tsi", ["yes", "no", "A", "B"])],
    "comp": [("motion", ["yes", "no", "A", "B"]), ("tsi", ["yes", "no", "A", "B"])],
    "comp_s2": [("motion", ["yes", "no", "A", "B"]), ("tsi", ["yes", "no", "A", "B"])],
    "comp_clean": [("motion", ["yes", "no", "A", "B"]), ("tsi", ["yes", "no", "A", "B"])],
    "swap": [("swap", ["yes", "no"])],
    "aot": [("aot", ["forward", "reverse"])],
}

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="outputs/curves/aux_loss_curves.csv")
a = ap.parse_args()
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(os.environ.get("VTC_MODEL", "Qwen/Qwen3.5-2B"))
ntok = {}
for run, tasks in RUNS.items():
    for key, answers in tasks:
        ntok[(run, key)] = {s: len(tok(s + "<|im_end|>" + chr(10), add_special_tokens=False).input_ids) for s in answers}
os.makedirs(os.path.dirname(a.out), exist_ok=True)
rows = []
for run, tasks in RUNS.items():
    p = os.path.join("outputs", "train", run, "log.jsonl")
    if not os.path.exists(p):
        print("missing", p); continue
    for key, answers in tasks:
        nt = ntok[(run, key)]
        k = sum(nt.values()) / len(nt)  # mean answer length in tokens (all answers here are equal)
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            if key in r:
                rows.append({"run": run, "step": r["step"], "aux_task": key, "aux_loss_token_mean": r[key],
                             "answer_tokens": k, "decision_loss_est": r[key] * k, "chance_ln2": math.log(2), "lm_loss": r.get("lm")})
with open(a.out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("answer token counts:", json.dumps({f"{a}/{b}": v for (a, b), v in ntok.items()}))
print(f"wrote {len(rows)} rows to {a.out}")
# compact summary: first, step~45, last decision-loss estimates per run
for run, key in [(r, k) for r, ts in RUNS.items() for k, _ in ts]:
    rr = [x for x in rows if x["run"] == run and x["aux_task"] == key]
    if not rr:
        continue
    def at(s):
        return min(rr, key=lambda x: abs(x["step"] - s))["decision_loss_est"]
    last10 = [x["decision_loss_est"] for x in rr if x["step"] > rr[-1]["step"] - 50]
    print(f"{run + '/' + key:16s} step1 {at(1):.3f} | step~45 {at(45):.3f} | step~100 {at(100):.3f} | mean of last 50 steps {sum(last10)/len(last10):.3f} (chance 0.693)")
