"""Stage 16 ST-1a' training items: the base model's own per-frame box reads on NExT-QA training videos
(sparse-motion-research outputs/unified/base/nextqa_ground8.jsonl, the same file as stage 15 S), turned
into slot states (vtc.state_trace_fmt.slot_states = make_spatial_labels.slot_states rounded to 2 decimals).

Per video (subject filter as stage 15 S: make_spatial_labels.clean_subject):
  ask = ('all',) if the overall label (left/right/up/down/diagonal/still) is defined, else a single axis
        whose change is not 'small', else no item (vtc.state_trace_fmt.ask_of);
  moving = the asked label is not still / neither (used for the gate: --st_frac_move vs --st_frac_zero).
Only videos in the training pool (train.load_nextqa(1234)[:1200], i.e. the --exclude_dev 1 pool) are kept.
Output: outputs/tsi/state_trace_labels.jsonl {vid, subject, S, ask, moving}
usage: make_state_trace_labels.py"""
import argparse, json, os, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src")); sys.path.insert(0, HERE)
from vtc import state_trace_fmt as SF  # noqa: E402
from make_spatial_labels import GROUND, clean_subject, slot_states as sp_slot_states  # noqa: E402


def pool_vids():
    import importlib.util
    spec = importlib.util.spec_from_file_location("train_mod", os.path.join(HERE, "train.py"))
    tr = importlib.util.module_from_spec(spec)
    argv, sys.argv = sys.argv, ["train.py"]
    spec.loader.exec_module(tr)
    sys.argv = argv
    rows = tr.load_nextqa(1234)[:1200]
    return {v for v, _, _ in rows}, Counter(v for v, _, _ in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=GROUND)
    ap.add_argument("--out", default="outputs/tsi/state_trace_labels.jsonl")
    a = ap.parse_args()
    pool, rows = pool_vids()
    kinds, wrows = Counter(), Counter()
    with open(a.out, "w", encoding="utf-8") as fo:
        for r in map(json.loads, open(a.src, encoding="utf-8")):
            if r["vid"] not in pool:
                kinds["not_in_pool"] += 1; continue
            if not clean_subject(r["subject"]):
                kinds["bad_subject"] += 1; continue
            S = SF.slot_states(r["boxes"])
            ref = sp_slot_states(r["boxes"])
            assert all((s is None) == (t is None) for s, t in zip(S, ref))
            assert all(s is None or (abs(s[0] - t[0]) < 0.006 and abs(s[1] - t[1]) < 0.006) for s, t in zip(S, ref))
            ask = SF.ask_of(S)
            if ask is None:
                kinds["no_item"] += 1; continue
            mv = SF.is_moving(S, ask)
            _, lab = SF.reasoning(r["subject"], S, [0.0] * 4, ask)
            k = f"{ask[0]}:{lab}"
            kinds[k] += 1; wrows["move" if mv else "zero"] += rows[r["vid"]]
            fo.write(json.dumps({"vid": r["vid"], "subject": r["subject"], "S": S, "ask": list(ask), "moving": mv}) + "\n")
    print("videos by kind:", dict(sorted(kinds.items())))
    print("training rows on item videos:", dict(wrows))


if __name__ == "__main__":
    main()
