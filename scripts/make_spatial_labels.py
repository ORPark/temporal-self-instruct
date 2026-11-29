"""Stage 15 arm S (spatial-state self-instruct): position states read by the base model itself, bound to
time and composed into time-dependent questions. No external labels.

Source: sparse-motion-research outputs/unified/base/nextqa_ground8.jsonl = the base Qwen3.5-2B's box
grounding ("Locate the {subject} in this image and output its bounding box in JSON format.") on each of the
8 frames alone; subject = noun phrase of the model's own first-half caption (motion_labels.subject_of).

Slot state (fixed before any training result): a frame box counts only if it covers < 90% of the image
(the full-image box is the model's "not found" answer, v2 rule); a slot (2 frames) has a state only if
both frames have a box and the two centres differ by <= 0.15 of the frame on each axis; the state is
the mean centre (x, y in [0, 1]).

Subject filter: <= 2 words, or the 2nd/3rd word is a preposition (drops verb run-ons such as
"man chops vegetables on a").
Items per video:
  bind   : slot 0 ("at the beginning") and slot 3 ("at the end"): x < 0.35 -> left, x > 0.65 -> right;
           y < 0.35 -> upper, y > 0.65 -> lower.
  move   : slots 0 and 3 both valid; displacement d = s3 - s0; axis kept if |d_axis| >= 0.15 and
           |d_axis| >= 2 |d_other| (the v2 single-direction rule, on slot states): right/left or down/up.
Output: outputs/tsi/spatial_labels.jsonl {vid, subject, bind: [[when, axis, value]], move: [[axis, value]]}
usage: make_spatial_labels.py"""
import argparse, json, os

GROUND = os.path.join(os.path.expanduser("~"), "sparse-motion-research", "outputs", "unified", "base", "nextqa_ground8.jsonl")


def slot_states(boxes, T=4, full_area=0.9, max_in_slot=0.15):
    fs = []
    for b in boxes:
        if b is None or not (b[2] > b[0] and b[3] > b[1]) or (b[2] - b[0]) * (b[3] - b[1]) / 1e6 >= full_area:
            fs.append(None)
        else:
            fs.append(((b[0] + b[2]) / 2000, (b[1] + b[3]) / 2000))
    out = []
    for k in range(T):
        a, b = fs[2 * k], fs[2 * k + 1]
        if a is None or b is None or abs(a[0] - b[0]) > max_in_slot or abs(a[1] - b[1]) > max_in_slot:
            out.append(None)
        else:
            out.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
    return out


PREP = {"in", "on", "with", "of", "at", "wearing", "holding", "near", "from", "by"}


def clean_subject(subj):
    """Subjects come from a caption noun-phrase heuristic that sometimes runs into the verb
    ("man chops vegetables on a"). Keep <= 2 words, or a phrase whose 2nd or 3rd word is a preposition."""
    w = subj.lower().split()
    return len(w) <= 2 or (len(w) >= 3 and (w[1] in PREP or w[2] in PREP))


def items(S):
    bind, move = [], []
    for k, when in ((0, "beginning"), (len(S) - 1, "end")):
        s = S[k]
        if s is None:
            continue
        if s[0] < 0.35 or s[0] > 0.65:
            bind.append([when, "x", "left" if s[0] < 0.35 else "right"])
        if s[1] < 0.35 or s[1] > 0.65:
            bind.append([when, "y", "upper" if s[1] < 0.35 else "lower"])
    if S[0] is not None and S[-1] is not None:
        dx, dy = S[-1][0] - S[0][0], S[-1][1] - S[0][1]
        if abs(dx) >= 0.15 and abs(dx) >= 2 * abs(dy):
            move.append(["x", "right" if dx > 0 else "left"])
        if abs(dy) >= 0.15 and abs(dy) >= 2 * abs(dx):
            move.append(["y", "down" if dy > 0 else "up"])
    return bind, move


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=GROUND)
    ap.add_argument("--out", default="outputs/tsi/spatial_labels.jsonl")
    a = ap.parse_args()
    n = kept = nb = nm = bad = 0
    with open(a.out, "w", encoding="utf-8") as fo:
        for r in map(json.loads, open(a.src, encoding="utf-8")):
            n += 1
            if not clean_subject(r["subject"]):
                bad += 1; continue
            bind, move = items(slot_states(r["boxes"]))
            if bind or move:
                kept += 1; nb += len(bind); nm += len(move)
                fo.write(json.dumps({"vid": r["vid"], "subject": r["subject"], "bind": bind, "move": move}) + "\n")
    print(f"videos {n}, dropped subjects {bad}, with items {kept}, bind items {nb}, move items {nm}")


if __name__ == "__main__":
    main()
