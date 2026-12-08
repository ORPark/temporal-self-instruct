"""LoRA fine-tuning of Qwen3.5-2B on NExT-QA with LM loss + optional video-token contrast (VT-Contrast
and variants). Every method shares data order, steps, seed and LoRA config; only the loss differs.

VT-Contrast (Shi et al. 2026), reimplemented from the paper:
  r(U) = mean over selected layers of mean-pooled last-slot video tokens
  anchor = ordered video; positive = one non-last slot dropped; negatives = slot permutations with
  normalised Kendall distance in (dmin, dmax]; InfoNCE with cosine / tau; L = L_LM + lam * L_con.
Duplicate negatives (sampling with replacement) are computed once and weighted by log(count), which is
exactly equivalent to repeating them in the InfoNCE denominator.
"""
import argparse, itertools, json, math, os, random, re, sys, time, glob
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vtc.core import VTModel, load_feats, Capture, last_slot_positions, MODEL_TAG, DTYPE
from vtc.motion_qa import motion_qa, valid_label
from vtc import state_trace_fmt as SF
from vtc.tsi_wordings import STEMS, DEFAULT as DEFAULT_STEM

TEMPORAL_KW = ("before", "after", "first", "then", "end of", "beginning", "start", "begin", "finally", "last",
               "while", "when", "during", "next", "later", "earlier", "previous", "afterwards", "until", "once")


def kendall_norm(p):
    K = len(p)
    inv = sum(1 for i in range(K) for j in range(i + 1, K) if p[i] > p[j])
    return 2 * inv / (K * (K - 1))


def neg_pool(T, mode):
    ident = tuple(range(T))
    perms = [p for p in itertools.permutations(range(T)) if p != ident]
    if mode == "hard":
        return [p for p in perms if 0 < kendall_norm(p) <= 0.5]
    if mode == "full":
        return perms
    if mode == "simple":
        return [p for p in perms if kendall_norm(p) > 0.5]
    if mode == "history":      # last slot fixed: only the order of the history differs
        return [p for p in perms if p[-1] == T - 1]
    if mode == "content":      # control: last slot changed
        return [p for p in perms if p[-1] != T - 1 and 0 < kendall_norm(p) <= 0.5]
    raise ValueError(mode)


def frame_seq(variant):
    """variant: list of (slot, flip). Returns the frame order it shows (2 frames per slot)."""
    out = []
    for sl, fl in variant:
        out += [2 * sl + 1, 2 * sl] if fl else [2 * sl, 2 * sl + 1]
    return out


def frame_pool(T, mode):
    """Frame-level counterfactuals that respect the 2-frame slot structure: a slot permutation combined
    with per-slot intra-pair flips (flip = take the slot from the frame-reversed encoding). Kendall
    distance is measured over the 2T frames, as in the paper's description (K = 8 frames)."""
    ident = [(i, 0) for i in range(T)]
    pool = []
    for perm in itertools.permutations(range(T)):
        for flips in itertools.product((0, 1), repeat=T):
            v = [(perm[i], flips[i]) for i in range(T)]
            if v == ident:
                continue
            k = kendall_norm(frame_seq(v))
            if mode == "frame_hard" and not (0 < k <= 0.5):
                continue
            if mode == "frame_intra" and list(perm) != list(range(T)):   # only intra-slot flips
                continue
            if mode == "frame_hist" and v[-1] != (T - 1, 0):              # last slot untouched (H1 + H6)
                continue
            pool.append(tuple(v))
    return pool


def assemble(enc, enc_r, variant):
    """Features for a frame-level variant; clock (timestamps) stays increasing."""
    T = enc["grid"][0]
    parts = [enc_r["feats"][T - 1 - sl] if fl else enc["feats"][sl] for sl, fl in variant]
    feats = torch.stack(parts, 0).reshape(-1, enc["feats"].shape[-1])
    return feats, enc["ts"][:len(variant)] if len(variant) == T else None, (len(variant), enc["grid"][1], enc["grid"][2])


BW_FLIP = {"yes": "no", "no": "yes", "A": "B", "B": "A"}     # TSI and M answers under video reversal
BW_EVEN = re.compile(r"^(where|how many|what colou?r)\b|\b(colou?r|wearing|relationship|related)\b")
BW_TIME = re.compile(r"\b(why|before|after|when|while|then|first|last|next|start|end|beginning|finally|middle|initially|begin|as|during|once|until|"
                     r"happen|did|do|does|doing|react|respond|move|moving|turn|go|going|throughout)\b")


def bw_time_even(q):
    """Stage 31: NExT-QA questions whose answer cannot depend on the playing direction (place, count, colour, clothes,
    relationship, with no verb of change or time word). Fixed before training."""
    s = q.split("\n")[0].strip().lower()
    return bool(BW_EVEN.search(s)) and not BW_TIME.search(s)


def load_nextqa(seed):
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw", "llava_video", "0_30_s_nextqa")
    have = {os.path.splitext(os.path.basename(p))[0] for p in
            glob.glob(os.path.join(base, "..", "..", "..", "feats", MODEL_TAG, "nextqa_f8", "*.pt"))}
    rows = []
    for f in ["0_30_s_nextqa_mc_qa_processed.json", "0_30_s_nextqa_oe_qa_processed.json"]:
        for d in json.load(open(os.path.join(base, f), encoding="utf-8")):
            vid = os.path.splitext(os.path.basename(d["video"]))[0]
            if vid not in have:
                continue
            c = d["conversations"]
            for k in range(0, len(c) - 1, 2):
                q = c[k]["value"].replace("<image>\n", "").replace("<image>", "").strip()
                rows.append((vid, q, c[k + 1]["value"].strip()))
    random.Random(seed).shuffle(rows)
    return rows


def tsi_slot_pairs(x, tau):
    """Stage 14 arm F: grounded slot-caption pairs of one video (refine_tsi.py --unit slot row; lp[i][k] =
    lp(caption i | slot k)). "c_i before c_j" (i < j) is kept iff c_i is better explained by slot i than by
    every slot k >= j, and c_j by slot j than by every slot k <= i (margins > tau). Checking all slots on the
    other side, not only the paired one, removes contradictory labels when an event recurs (A, B, A would
    otherwise give both "A before B" and "B before A"). With two units this is the half-caption rule of arm R.
    Returns [(c_i, c_j), ...] in (i, j) order."""
    lp, caps = x["lp"], [c.strip().rstrip(".") for c in x["caps"]]
    T = len(caps)
    return [(caps[i], caps[j]) for i in range(T) for j in range(i + 1, T)
            if caps[i] and caps[j]
            and lp[i][i] - max(lp[i][k] for k in range(j, T)) > tau
            and lp[j][j] - max(lp[j][k] for k in range(i + 1)) > tau]


CAM_PH = {"pan_left": "moves to the left", "pan_right": "moves to the right", "tilt_up": "moves up",
          "tilt_down": "moves down", "zoom_in": "zooms in", "zoom_out": "zooms out"}          # MC options
CAM_BASE = {"pan_left": "move to the left", "pan_right": "move to the right", "tilt_up": "move up",
            "tilt_down": "move down", "zoom_in": "zoom in", "zoom_out": "zoom out"}             # yes/no questions
CAM_PARTNER = {"pan_left": "pan_right", "pan_right": "pan_left", "tilt_up": "tilt_down", "tilt_down": "tilt_up",
               "zoom_in": "zoom_out", "zoom_out": "zoom_in"}
MC_TAIL = "Answer with the option's letter from the given choices directly."


def _words(t):
    return set(re.sub(r"[^a-z0-9 ]", " ", t.lower()).split())


def inv_distractor(vid, tsi, pool, rng, tries=20):
    """Stage 21 TSI-inv: a half caption of another TSI video whose word Jaccard with both own captions is < 0.6
    (same rule as the TSI pool filter). Draws from the TSI-inv stream only."""
    own = [_words(c) for c in tsi[vid]]
    oc = None
    for _ in range(tries):
        ov = pool[min(int(rng.random() * len(pool)), len(pool) - 1)]
        oc = tsi[ov][int(rng.random() < 0.5)]
        ow = _words(oc)
        if ov != vid and ow and all(len(ow & w) / len(ow | w) < 0.6 for w in own):
            return oc
    return oc


def inv_qa(c1, c2, oc, r_fmt, r_pos, r_swap, r_which):
    """Stage 21 TSI-inv: time-even twin of the TSI order fact (c1 = first-half caption, c2 = second-half caption,
    oc = distractor). The answer does not depend on the playback direction.
    yes/no (r_fmt < .5): 'Does this video show both "x" and "y"?' with (c1, c2) -> yes, or one own caption plus
    the distractor -> no (r_pos); r_swap orders the two in the text. A/B: 'Which event appears in this video?'
    with one own caption (r_which: c1 or c2) and the distractor; r_swap places the own caption first."""
    lo = lambda t: t[0].lower() + t[1:] if t else t
    keep = c1 if r_which < 0.5 else c2
    if r_fmt < 0.5:
        if r_pos < 0.5:
            x, y = (c1, c2) if r_swap < 0.5 else (c2, c1)
            ans = "yes"
        else:
            x, y = (keep, oc) if r_swap < 0.5 else (oc, keep)
            ans = "no"
        return f'Does this video show both "{lo(x)}" and "{lo(y)}"?' + chr(10) + "Answer yes or no.", ans
    oa, ob = (keep, oc) if r_swap < 0.5 else (oc, keep)
    q = "Which event appears in this video?" + chr(10) + f"A. {oa}" + chr(10) + f"B. {ob}" + chr(10) + MC_TAIL
    return q, ("A" if r_swap < 0.5 else "B")


def cam_qa(var, r_fmt, r_side):
    """Stage 15 M question for a synthetic camera move; the distractor is always the time-reversed move."""
    other = CAM_PARTNER[var]
    if r_fmt < 0.5:
        asked = var if r_side < 0.5 else other
        return f"Does the camera {CAM_BASE[asked]} in this video?\nAnswer yes or no.", ("yes" if asked == var else "no")
    a_, b_ = (var, other) if r_side < 0.5 else (other, var)
    q = (f"How does the camera move in this video?\nA. The camera {CAM_PH[a_]}.\nB. The camera {CAM_PH[b_]}.\n" + MC_TAIL)
    return q, ("A" if a_ == var else "B")


CAM_FAM = {"pan_left": "pan", "pan_right": "pan", "tilt_up": "tilt", "tilt_down": "tilt", "zoom_in": "zoom", "zoom_out": "zoom"}
CAM_FAM_PH = {"pan": "moves sideways (left or right)", "tilt": "moves vertically (up or down)", "zoom": "zooms (in or out)"}  # MC
CAM_FAM_YN = {"pan": "move sideways", "tilt": "move vertically", "zoom": "zoom in or out"}                                   # yes/no
FAMS = ("pan", "tilt", "zoom")
PERMS3 = list(itertools.permutations(range(3)))


def cam_inv_qa(var, r_fmt, r_side, r_perm):
    """Stage 25 M-inv: the time-even twin of the M question on the same synthetic clip. It asks for the motion
    family (pan / tilt / zoom), which both directions of a family share, so the answer does not change under
    slot reversal (pan_left reversed = pan_right). yes/no (r_fmt < .5): the true family (r_side < .5) or one of
    the other two (r_perm picks which); A/B/C: the three families in the order PERMS3[r_perm]."""
    fam = CAM_FAM[var]
    if r_fmt < 0.5:
        others = [f for f in FAMS if f != fam]
        asked = fam if r_side < 0.5 else others[int(r_perm < 0.5)]
        return f"Does the camera {CAM_FAM_YN[asked]} in this video?\nAnswer yes or no.", ("yes" if asked == fam else "no")
    order = [FAMS[i] for i in PERMS3[min(int(r_perm * 6), 5)]]
    q = ("What kind of camera motion is shown in this video?\n"
         + "".join(f"{'ABC'[k]}. The camera {CAM_FAM_PH[f]}.\n" for k, f in enumerate(order)) + MC_TAIL)
    return q, "ABC"[order.index(fam)]


OBJ_YN = {"move_left": "move to the left", "move_right": "move to the right", "move_up": "move up",
          "move_down": "move down", "grow": "get bigger", "shrink": "get smaller",
          "rot_cw": "rotate clockwise", "rot_ccw": "rotate counterclockwise"}                  # yes/no questions
OBJ_MC = {"move_left": "It moves to the left.", "move_right": "It moves to the right.", "move_up": "It moves up.",
          "move_down": "It moves down.", "grow": "It gets bigger.", "shrink": "It gets smaller.",
          "rot_cw": "It rotates clockwise.", "rot_ccw": "It rotates counterclockwise."}           # MC options
OBJ_STAY_YN = {"horiz": "stay in the same place", "vert": "stay in the same place",
               "scale": "stay the same size", "rot": "keep the same orientation"}
OBJ_STAY_MC = {"horiz": "It does not move.", "vert": "It does not move.",
               "scale": "Its size does not change.", "rot": "It does not rotate."}


def obj_qa(fam, name, variants, var, r_fmt, r_side, r_perm):
    """Stage 15 arm O question for a synthetic object. variants = (dir_a, dir_b, "still"); var = the shown one.
    yes/no: a moving variant asks its own or the reversed direction (50/50); the still variant asks a direction
    (answer no) or the stay phrase (answer yes), 50/50. MC: always three options, the two directions and the
    stay option, in an order drawn from r_perm; the reversed move is always a distractor."""
    d = list(variants[:2])
    if r_fmt < 0.5:
        if var == "still":
            if r_side < 0.5:
                return f"Does the {name} {OBJ_YN[d[int(r_side * 4) % 2]]} in this video?\nAnswer yes or no.", "no"
            return f"Does the {name} {OBJ_STAY_YN[fam]} in this video?\nAnswer yes or no.", "yes"
        other = d[1] if var == d[0] else d[0]
        asked = var if r_side < 0.5 else other
        return f"Does the {name} {OBJ_YN[asked]} in this video?\nAnswer yes or no.", ("yes" if asked == var else "no")
    opts = [OBJ_MC[d[0]], OBJ_MC[d[1]], OBJ_STAY_MC[fam]]
    order = sorted(range(3), key=lambda i: random.Random(int(r_perm * 2 ** 31) + i).random())
    gold = {d[0]: 0, d[1]: 1, "still": 2}[var]
    q = f"What happens to the {name} in this video?\n" + "".join(f"{'ABC'[k]}. {opts[i]}\n" for k, i in enumerate(order)) + MC_TAIL
    return q, "ABC"[order.index(gold)]


SP_OPP = {"left": "right", "right": "left", "up": "down", "down": "up"}
_IRREG_PL = {"men", "women", "people", "children", "kids", "police", "cattle", "sheep", "fish", "geese", "mice", "teeth", "feet"}


def _plural(subj):
    """head noun = last word before the first preposition / participle ('boy in a blue shirt' -> boy, 'group of kids' -> group)"""
    w = subj.lower().split()
    for k, t in enumerate(w):
        if t in ("in", "on", "with", "of", "at", "wearing", "holding", "near", "from", "by") and k > 0:
            w = w[:k]; break
    h = w[-1]
    return h in _IRREG_PL or (h.endswith("s") and not h.endswith("ss") and h not in ("bus", "glass", "dress"))


def sp_qa(subj, item, r_fmt, r_side):
    """Stage 15 S question from one spatial item: ("bind", when, axis, value) or ("move", axis, value)."""
    s = f"the {subj}"
    be, do = ("are", "Do") if _plural(subj) else ("is", "Does")
    if item[0] == "bind":
        _, when, axis, val = item
        if axis == "x":
            return (f"At the {when} of the video, {be} {s} on the left side or the right side of the frame?\n"
                    "Answer left or right."), val
        return (f"At the {when} of the video, {be} {s} in the upper part or the lower part of the frame?\n"
                "Answer upper or lower."), val
    _, axis, val = item
    ph = lambda d: f"to the {d}" if d in ("left", "right") else d
    other = SP_OPP[val]
    if r_fmt < 0.5:
        asked = val if r_side < 0.5 else other
        return f"{do} {s} move {ph(asked)} in this video?\nAnswer yes or no.", ("yes" if asked == val else "no")
    a_, b_ = (val, other) if r_side < 0.5 else (other, val)
    return (f"Which way does {s} move in this video?\nA. {ph(a_)}\nB. {ph(b_)}\n" + MC_TAIL), ("A" if a_ == val else "B")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--lam", type=float, default=0.0, help="VT-Contrast weight (0 = LM only)")
    ap.add_argument("--neg_mode", default="hard")
    ap.add_argument("--M", type=int, default=8)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--layers", default="21-24", help="1-indexed decoder layers whose outputs are averaged")
    ap.add_argument("--neg_grad", type=int, default=0, help="0: stop-grad on views (anchor-only gradient); 1: exact (GradCache)")
    ap.add_argument("--chunk", type=int, default=3, help="views per forward chunk")
    ap.add_argument("--ans_lam", type=float, default=0.0, help="answer-level temporal contrast weight (H2b)")
    ap.add_argument("--ans_margin", type=float, default=1.0)
    ap.add_argument("--ans_temporal_only", type=int, default=1)
    ap.add_argument("--ans_pert", default="perm", help="counterfactual for answer-level contrast: perm | rev (slot reversal)")
    ap.add_argument("--sd_lam", type=float, default=0.0, help="TCD self-distillation weight (H7)")
    ap.add_argument("--sd_alpha", type=float, default=1.0)
    ap.add_argument("--sd_beta", type=float, default=0.1, help="plausibility constraint: keep tokens with p >= beta*max p")
    ap.add_argument("--sd_temporal_only", type=int, default=0)
    ap.add_argument("--aot_lam", type=float, default=0.0, help="arrow-of-time auxiliary QA weight")
    ap.add_argument("--aot_frac", type=float, default=0.5, help="probability of adding an AoT sample per QA sample")
    ap.add_argument("--tsi_lam", type=float, default=0.0, help="Temporal Self-Instruct auxiliary order-QA weight")
    ap.add_argument("--tsi_frac", type=float, default=0.5)
    ap.add_argument("--tsi_path", default="outputs/tsi/half_captions.jsonl")
    ap.add_argument("--tsi_rev_prob", type=float, default=0.5, help="share of TSI samples shown with the video reversed (label flipped)")
    ap.add_argument("--tsi_ground_min", type=float, default=None,
                    help="stage 14 R: keep a caption pair only if both grounding margins g1, g2 (refine_tsi.py) exceed this; replaces the Jaccard rule")
    ap.add_argument("--tsi_gen_lam", type=float, default=0.0,
                    help="stage 14 G: teacher-forced self-description 'First, c1. Then, c2.' on every TSI aux sample (no rng draws)")
    ap.add_argument("--tsi_pref_lam", type=float, default=0.0,
                    help="stage 14 P: DPO, true-order description preferred over the swapped one, reference = frozen base (no rng draws)")
    ap.add_argument("--tsi_pref_beta", type=float, default=0.1)
    ap.add_argument("--tsi_wordings", type=int, default=0,
                    help="stage 27 TSI-W: 1 = draw the two-option order question's wording from vtc.tsi_wordings.STEMS (own rng stream)")
    ap.add_argument("--tsi_unit", default="half", choices=["half", "slot"],
                    help="stage 14 F: 'slot' = order QA over grounded pairs of per-slot captions (tsi_path from refine_tsi.py "
                         "--unit slot, tau = --tsi_ground_min); one extra rng.random() per aux sample picks the pair")
    ap.add_argument("--motion_path", default=None, help="jsonl {vid, subject, dirs}: motion QA replaces event QA for TSI aux samples")
    ap.add_argument("--motion_share", type=float, default=0.5, help="P(motion QA | TSI aux sample on a labelled video)")
    ap.add_argument("--exclude_dev", type=int, default=0,
                    help="stage 15: train only on the 810 videos of seed 1234's first 1200 rows (disjoint from nextqa_dev, "
                         "all in the TSI caption pool), so every seed has a clean dev and full TSI caption coverage")
    ap.add_argument("--cam_lam", type=float, default=0.0, help="stage 15 M: synthetic camera-motion QA weight (own rng stream)")
    ap.add_argument("--cam_frac", type=float, default=0.4)
    ap.add_argument("--cam_meta", default="outputs/tsi/cam_motion.jsonl")
    ap.add_argument("--bw", choices=("none", "max", "mean"), default="none", help="stage 31 both-ways loss: forward and slot-reversed video, the answer transformed with it; max = the worse one, mean = their average")
    ap.add_argument("--aux_tok1", type=int, default=0, help="stage 30: TSI and M loss on the answer token only (default: answer, <|im_end|>, newline averaged)")
    ap.add_argument("--cam_inv_lam", type=float, default=0.0, help="stage 25 M-inv: time-even camera-family QA weight (own rng stream)")
    ap.add_argument("--cam_inv_frac", type=float, default=0.4)
    ap.add_argument("--pre_adapters", default="", help="stage 24: comma list of LoRA adapters merged in order before the new LoRA")
    ap.add_argument("--v_lam", type=float, default=0.0, help="stage 18 TSI-V: TSI order fact asked from the video side (own rng stream)")
    ap.add_argument("--v_frac", type=float, default=0.5)
    ap.add_argument("--inv_lam", type=float, default=0.0,
                    help="stage 21 TSI-inv: time-even twin of the TSI order fact (presence QA from own half captions, own rng stream)")
    ap.add_argument("--inv_frac", type=float, default=0.5)
    ap.add_argument("--inv_rev_prob", type=float, default=0.5, help="TSI-inv: share of items shown with the video reversed (label unchanged)")
    ap.add_argument("--v_rev_prob", type=float, default=0.0, help="TSI-V: share of items asking 'c2, then c1' (answer = swapped clip)")
    ap.add_argument("--v_fmt", choices=("concat", "evalfmt", "rand"), default="concat",
                    help="TSI-V input: concat = stage 18 (two 4-slot clips, no separator); evalfmt = stage 18b TSI-V2 "
                         "(Vinoground-like layout from make_v2_feats.py: 3-4 frames per clip, black frame in 60%%); "
                         "rand = stage 18c (layouts uniform, separator none/black/gray, two phrasings per case)")
    ap.add_argument("--obj_lam", type=float, default=0.0, help="stage 15 O: synthetic object-motion QA weight (own rng stream)")
    ap.add_argument("--obj_frac", type=float, default=0.4)
    ap.add_argument("--obj_meta", default="outputs/tsi/obj_motion.jsonl")
    ap.add_argument("--obj_store", default="nextqa_obj")
    ap.add_argument("--sp_lam", type=float, default=0.0, help="stage 15 S: spatial-state self-instruct QA weight (own rng stream)")
    ap.add_argument("--sp_frac", type=float, default=0.8)
    ap.add_argument("--sp_path", default="outputs/tsi/spatial_labels.jsonl")
    ap.add_argument("--st_lam", type=float, default=0.0, help="stage 16 ST-1a': state-trace direction QA weight (own rng stream)")
    ap.add_argument("--st_frac_move", type=float, default=1.0, help="gate for videos whose asked label is a movement")
    ap.add_argument("--st_frac_zero", type=float, default=0.4, help="gate for still / neither videos")
    ap.add_argument("--st_path", default="outputs/tsi/state_trace_labels.jsonl")
    ap.add_argument("--st_target", choices=["trace", "answer"], default="trace",
                    help="trace: positions + change line + conclusion + Answer: X (ST tail); answer: letter only (MC tail, control)")
    ap.add_argument("--swap_lam", type=float, default=0.0, help="caption-free half-swap ordering control weight")
    ap.add_argument("--swap_frac", type=float, default=0.5)
    ap.add_argument("--gc", type=int, default=1, help="gradient checkpointing")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--log_every", type=int, default=5)
    ap.add_argument("--max_answer_tokens", type=int, default=48)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    random.seed(a.seed); torch.manual_seed(a.seed)
    rng = random.Random(a.seed + 1)  # negative / positive sampling stream

    m = VTModel(vision_on_gpu=False)
    from peft import LoraConfig, get_peft_model
    if a.pre_adapters:
        from vtc.core import merge_adapters
        m.model = merge_adapters(m.model, a.pre_adapters)
        print("merged pre-adapters:", a.pre_adapters, flush=True)
    if a.gc:
        m.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, bias="none",
                     target_modules=r".*language_model.*\.(in_proj_qkv|in_proj_z|out_proj|q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$")
    pm = get_peft_model(m.model, cfg)
    pm.print_trainable_parameters()
    inner = pm.base_model.model            # Qwen3_5ForConditionalGeneration with LoRA layers
    lm = inner.model                       # Qwen3_5Model
    m.model = inner
    layers = lm.language_model.layers
    lo, hi = [int(x) for x in a.layers.split("-")]
    cap = Capture([layers[i - 1] for i in range(lo, hi + 1)])
    W = inner.lm_head.weight
    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    total = a.steps
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))
    scaler = torch.amp.GradScaler("cuda", init_scale=32.0, growth_interval=100, enabled=(m.dtype == torch.float16))
    rows = load_nextqa(a.seed)
    if a.exclude_dev:
        pool = {v for v, _, _ in load_nextqa(1234)[:1200]}
        rows = [r for r in rows if r[0] in pool]
        print(f"exclude_dev: {len(rows)} rows on {len(pool)} pool videos", flush=True)
    cam_rng, sp_rng = random.Random(a.seed + 101), random.Random(a.seed + 202)   # stage 15 streams; the main rng is untouched
    cam, sp = {}, {}
    st_rng = random.Random(a.seed + 303)   # stage 16 stream; identical draws for --st_target trace and answer
    st = {}
    if a.st_lam > 0:
        for l in open(a.st_path, encoding="utf-8"):
            x = json.loads(l)
            st[x["vid"]] = (x["subject"], [tuple(v) if v else None for v in x["S"]], tuple(x["ask"]), x["moving"])
        print(f"state-trace videos: {len(st)} (moving {sum(v[3] for v in st.values())}), target {a.st_target}", flush=True)
    cinv_rng = random.Random(a.seed + 909)            # stage 25 M-inv stream
    if a.cam_lam > 0 or a.cam_inv_lam > 0:
        for l in open(a.cam_meta, encoding="utf-8"):
            x = json.loads(l); cam[x["vid"]] = x["variants"]
        print(f"camera-motion videos: {len(cam)}", flush=True)
    v_rng = random.Random(a.seed + 505)               # stage 18 TSI-V stream
    inv_rng = random.Random(a.seed + 707)             # stage 21 TSI-inv stream
    w_rng = random.Random(a.seed + 808)               # stage 27 TSI-W stream (question wording only)
    assert a.v_lam == 0 or (a.tsi_lam > 0 and a.tsi_unit == "half"), "TSI-V needs the half-caption TSI pool"
    assert a.inv_lam == 0 or (a.tsi_lam > 0 and a.tsi_unit == "half"), "TSI-inv needs the half-caption TSI pool"
    obj_rng, obj = random.Random(a.seed + 404), {}   # stage 15 arm O stream
    if a.obj_lam > 0:
        for l in open(a.obj_meta, encoding="utf-8"):
            x = json.loads(l); obj[x["vid"]] = (x["family"], x["name"], tuple(x["variants"]))
        print(f"object-motion videos: {len(obj)}", flush=True)
    if a.sp_lam > 0:
        for l in open(a.sp_path, encoding="utf-8"):
            x = json.loads(l)
            its = [("bind",) + tuple(b) for b in x["bind"]] + [("move",) + tuple(mv) for mv in x["move"]]
            if its:
                sp[x["vid"]] = (x["subject"], its)
        print(f"spatial-state videos: {len(sp)}, items {sum(len(v[1]) for v in sp.values())}", flush=True)
    tsi = {}
    if a.tsi_lam > 0:
        def _norm(t):
            return " ".join(re.sub(r"[^a-z0-9 ]", " ", t.lower()).split())
        for l in open(a.tsi_path, encoding="utf-8"):
            x = json.loads(l)
            if a.tsi_unit == "slot":
                assert a.tsi_ground_min is not None, "--tsi_unit slot needs --tsi_ground_min"
                pairs = tsi_slot_pairs(x, a.tsi_ground_min)
                if pairs:
                    tsi[x["vid"]] = pairs
                continue
            if a.tsi_ground_min is not None:
                keep = x["g1"] > a.tsi_ground_min and x["g2"] > a.tsi_ground_min
            else:
                w1, w2 = set(_norm(x["c1"]).split()), set(_norm(x["c2"]).split())
                keep = bool(w1 and w2 and len(w1 & w2) / len(w1 | w2) < 0.6)
            if keep:
                tsi[x["vid"]] = (x["c1"].strip().rstrip("."), x["c2"].strip().rstrip("."))
        rule = f"grounding margins > {a.tsi_ground_min}" if a.tsi_ground_min is not None else "Jaccard < 0.6"
        if a.tsi_unit == "slot":
            print(f"TSI videos with >= 1 grounded slot pair ({rule}): {len(tsi)}, pairs {sum(map(len, tsi.values()))}", flush=True)
        else:
            print(f"TSI videos with distinct half captions ({rule}): {len(tsi)}", flush=True)
    inv_pool = sorted(tsi) if a.inv_lam > 0 else []
    motion = {}
    if a.motion_path:
        n_all = n_bad = 0
        for l in open(a.motion_path, encoding="utf-8"):
            x = json.loads(l); n_all += 1
            d = [s.lower() for s in x["dirs"]]
            if valid_label(d) and x.get("subject"):
                motion[x["vid"]] = (x["subject"], d)
            else:
                n_bad += 1
        print(f"motion labels: {len(motion)} usable / {n_all} (dropped {n_bad} invalid or sigma-symmetric); "
              f"overlap with TSI videos: {len(set(motion) & set(tsi))}", flush=True)
    need = a.steps * a.accum
    print(f"train rows {len(rows)}; using {need} samples ({need/len(rows):.2f} epochs)", flush=True)
    pm.train()
    dev = m.device
    t0, it = time.time(), 0
    logf = open(os.path.join(a.out, "log.jsonl"), "w")
    agg = {}
    skipped = 0

    def fwd(batch_ids, feats_list, grids, cap_pos=None):
        L = max(len(x) for x in batch_ids)
        inp = torch.zeros((len(batch_ids), L), dtype=torch.long, device=dev)
        att = torch.zeros_like(inp)
        for b, x in enumerate(batch_ids):
            inp[b, :len(x)] = torch.tensor(x, device=dev); att[b, :len(x)] = 1
        kw = m.mm_kwargs(feats_list, grids, inp)
        if cap_pos is not None:
            cap.start(torch.tensor(cap_pos, device=dev))
        out = lm(input_ids=inp, attention_mask=att, use_cache=False, **kw)
        return out.last_hidden_state

    def bw_ce(enc_, q_, order_, ans_, tok1):
        bb = m.build(enc_, q_, order=order_, answer=ans_); pp = bb["prompt_len"]
        ii = bb["input_ids"][: pp + a.max_answer_tokens]; e = pp + 1 if tok1 else len(ii)
        hh = fwd([ii], [bb["feats"]], [list(bb["grid"])])
        return F.cross_entropy((hh[0, pp - 1:e - 1] @ W.T).float(), torch.tensor(ii[pp:e], device=dev))

    def bw_worse(cand, tok1):
        """CE of both (enc, question, order, answer) candidates without gradient or dropout; index of the worse one."""
        pm.eval()
        with torch.no_grad():
            v = [bw_ce(*c, tok1).item() for c in cand]
        pm.train()
        return v, int(v[1] > v[0])

    def bw_aux(enc_, q_, ans_, lam_, key, rec_):
        """Stage 31 TSI / M question: max_g or mean_g over g in {forward, reversed} of CE(g.answer | g.video)."""
        T_ = enc_["grid"][0]; fo_ = list(range(T_))
        cand = [(enc_, q_, fo_, ans_), (enc_, q_, fo_[::-1], BW_FLIP[ans_])]
        if a.bw == "max":
            v, g = bw_worse(cand, a.aux_tok1)
            l_ = bw_ce(*cand[g], a.aux_tok1)
            scaler.scale(lam_ * l_ / a.accum).backward()
            rec_.update({key: l_.item(), key + "_f": v[0], key + "_r": v[1], key + "_g": float(g)})
        else:
            v = []
            for c in cand:
                l_ = bw_ce(*c, a.aux_tok1)
                scaler.scale(0.5 * lam_ * l_ / a.accum).backward(); v.append(l_.item())
            rec_.update({key: sum(v) / 2, key + "_f": v[0], key + "_r": v[1]})

    for step in range(a.steps):
        for micro in range(a.accum):
            vid, q, ans = rows[it % len(rows)]; it += 1
            enc = load_feats(MODEL_TAG, "nextqa", vid, 8)
            T, H, Wd = enc["grid"]; n = H * Wd // 4
            bw_even = a.bw != "none" and bw_time_even(q)
            bw_g, bw_tsi = 0, None
            if bw_even and a.bw == "max":
                bw_v, bw_g = bw_worse([(enc, q, list(range(T)), ans), (enc, q, list(range(T))[::-1], ans)], 0)
            b = m.build(enc, q, order=(list(range(T))[::-1] if bw_g else None), answer=ans)
            ids = b["input_ids"][: b["prompt_len"] + a.max_answer_tokens]
            pl = b["prompt_len"]
            use_con = a.lam > 0
            gc_job = None
            gen_job = None
            h = fwd([ids], [b["feats"]], [list(b["grid"])],
                    cap_pos=[last_slot_positions(ids, m.video_token_id, n)] if use_con else None)
            anchor = cap.take()[0] if use_con else None
            tgt = torch.tensor(ids[pl:], device=dev)
            logits = (h[0, pl - 1:len(ids) - 1] @ W.T).float()
            lm_loss = F.cross_entropy(logits, tgt)
            loss = lm_loss
            rec = {"lm": lm_loss.item()}
            if bw_even:
                rec.update({"even": lm_loss.item(), **({"even_g": float(bw_g), "even_f": bw_v[0], "even_r": bw_v[1]} if a.bw == "max" else {})})
                if a.bw == "mean":
                    loss = 0.5 * loss
            need_rev = a.neg_mode.startswith("frame") or a.aot_lam > 0
            enc_r = load_feats(MODEL_TAG, "nextqa_rev", vid, 8) if need_rev else None
            if use_con:
                frame_mode = a.neg_mode.startswith("frame")
                pool = frame_pool(T, a.neg_mode) if frame_mode else neg_pool(T, a.neg_mode)
                draws = rng.sample(pool, a.M) if len(pool) >= a.M else [rng.choice(pool) for _ in range(a.M)]
                uniq = {}
                for p in draws:
                    uniq[p] = uniq.get(p, 0) + 1
                d = rng.randrange(T - 1)
                variants = [("slots", [s for s in range(T) if s != d])] + [("frame" if frame_mode else "slots", list(p)) for p in uniq]
                v_ids, v_feats, v_grids, v_pos = [], [], [], []
                for kind, order in variants:
                    if kind == "frame":
                        feats, ts, grid = assemble(enc, enc_r, order)
                    else:
                        feats, ts, grid = m.video_variant(enc, order)
                    prefix, _ = m.split_prefix(m.prompt_text(q, ts, n))
                    vi = m.ids(prefix)
                    v_ids.append(vi); v_feats.append(feats); v_grids.append(list(grid))
                    v_pos.append(last_slot_positions(vi, m.video_token_id, n))
                # Variant representations without graph (memory-bounded, chunked). neg_grad=0: gradient
                # flows only through the anchor (stop-grad on views). neg_grad=1: exact gradients via a
                # GradCache-style second pass (see after backward).
                V = len(variants)
                with torch.no_grad():
                    reps = torch.cat([(fwd(v_ids[c:c + a.chunk], v_feats[c:c + a.chunk], v_grids[c:c + a.chunk],
                                           cap_pos=v_pos[c:c + a.chunk]), cap.take())[1] for c in range(0, V, a.chunk)], 0)
                reps = reps.detach().requires_grad_(bool(a.neg_grad))
                gc_job = (v_ids, v_feats, v_grids, v_pos, reps) if a.neg_grad else None
                an = F.normalize(anchor, dim=-1)
                vn = F.normalize(reps, dim=-1)
                sims = vn @ an
                lg = sims / a.tau
                lg = torch.cat([lg[:1], lg[1:] + torch.log(torch.tensor(list(uniq.values()), device=dev, dtype=lg.dtype))])
                con = F.cross_entropy(lg[None], torch.zeros(1, dtype=torch.long, device=dev))
                loss = loss + a.lam * con
                rec.update(con=con.item(), s_pos=sims[0].item(), s_neg=sims[1:].mean().item(),
                           s_negmax=sims[1:].max().item(), con_acc=float(sims[0] > sims[1:].max()))
            if a.ans_lam > 0 and (not a.ans_temporal_only or any(k in q.lower() for k in TEMPORAL_KW)):
                # answer-level contrast: gold answer must be more likely under the ordered video than
                # under a reordered one, by a margin (mean token log-prob). Gradient flows through both.
                p = list(range(T))[::-1] if a.ans_pert == "rev" else list(rng.choice(neg_pool(T, "full")))
                feats, ts, grid = m.video_variant(enc, p)
                bn = m.build(enc, q, order=p, answer=ans)
                ids_n = bn["input_ids"][: bn["prompt_len"] + a.max_answer_tokens]
                hn = fwd([ids_n], [feats], [list(grid)])
                lpn = -F.cross_entropy((hn[0, bn["prompt_len"] - 1:len(ids_n) - 1] @ W.T).float(),
                                       torch.tensor(ids_n[bn["prompt_len"]:], device=dev))
                gap = (-lm_loss) - lpn
                ans_loss = F.relu(a.ans_margin - gap)
                loss = loss + a.ans_lam * ans_loss
                rec.update(ans=ans_loss.item(), gap=gap.item())
            if a.sd_lam > 0 and (not a.sd_temporal_only or any(k in q.lower() for k in TEMPORAL_KW)):
                # TCD self-distillation: teacher = frozen base model (adapter disabled), target at each
                # answer position q ~ p_V^(1+alpha) / p_Vrev^alpha restricted to plausible tokens.
                rev_order = list(range(T))[::-1]
                br = m.build(enc, q, order=rev_order, answer=ans)
                ids_r = br["input_ids"][: br["prompt_len"] + a.max_answer_tokens]
                with torch.no_grad(), pm.disable_adapter():
                    ht = fwd([ids], [b["feats"]], [list(b["grid"])])
                    lt = F.log_softmax((ht[0, pl - 1:len(ids) - 1] @ W.T).float(), -1)
                    fr, tsr, gr = m.video_variant(enc, rev_order)
                    hr = fwd([ids_r], [fr], [list(gr)])
                    lr = F.log_softmax((hr[0, br["prompt_len"] - 1:len(ids_r) - 1] @ W.T).float(), -1)
                    tgt_l = lt + a.sd_alpha * (lt - lr)
                    plaus = lt >= (lt.max(-1, keepdim=True).values + math.log(a.sd_beta))
                    tgt_l = tgt_l.masked_fill(~plaus, -1e4)
                    qd = F.softmax(tgt_l, -1)
                sd = (qd * (torch.log(qd + 1e-12) - F.log_softmax(logits, -1))).sum(-1).mean()
                loss = loss + a.sd_lam * sd
                rec.update(sd=sd.item())
            # Same short-circuit order as before: without --motion_path the rng stream is unchanged.
            aux_tsi = a.tsi_lam > 0 and vid in tsi and rng.random() < a.tsi_frac
            use_motion = aux_tsi and bool(motion) and vid in motion and rng.random() < a.motion_share
            if use_motion:
                # Compositional distillation: motion QA from the model's own composed direction labels
                # replaces the event-order QA for this aux sample (same aux budget). Original order only.
                subj, dirs = motion[vid]
                mq, mans = motion_qa(subj, dirs, rng)
                bm = m.build(enc, mq, order=list(range(T)), answer=mans)
                ids_m = bm["input_ids"]; plm = bm["prompt_len"]
                hm = fwd([ids_m], [bm["feats"]], [list(bm["grid"])])
                ml = F.cross_entropy((hm[0, plm - 1:len(ids_m) - 1] @ W.T).float(), torch.tensor(ids_m[plm:], device=dev))
                loss = loss + a.tsi_lam * ml
                rec.update(motion=ml.item())
            elif aux_tsi:
                # Temporal Self-Instruct: order QA built from the model's own half captions; the label is
                # known by construction. With the video reversed (slot order) the label flips.
                if a.tsi_unit == "slot":     # arm F: one grounded slot pair, earlier slot first
                    pairs = tsi[vid]
                    c1, c2 = pairs[min(int(rng.random() * len(pairs)), len(pairs) - 1)]
                else:
                    c1, c2 = tsi[vid]
                if a.tsi_gen_lam > 0 or a.tsi_pref_lam > 0:
                    gen_job = (c1, c2)     # run after the main backward (memory); uses no rng draws
                lo = lambda t: t[0].lower() + t[1:] if t else t
                rev = rng.random() < a.tsi_rev_prob
                order = list(range(T))[::-1] if rev else list(range(T))
                early, late = (c2, c1) if rev else (c1, c2)
                if rng.random() < 0.5:
                    x, y = (early, late) if rng.random() < 0.5 else (late, early)
                    tq = (f'Does "{lo(x)}" happen before "{lo(y)}" in this video?' + chr(10) + "Answer yes or no.")
                    tans = "yes" if (x, y) == (early, late) else "no"
                else:
                    first_is_true = rng.random() < 0.5
                    oa, ob = (f"{early}, then {lo(late)}", f"{late}, then {lo(early)}")
                    if not first_is_true:
                        oa, ob = ob, oa
                    stem = w_rng.choice(STEMS) if a.tsi_wordings else DEFAULT_STEM
                    tq = (stem + chr(10) + f"A. {oa}" + chr(10) + f"B. {ob}"
                          + chr(10) + "Answer with the option's letter from the given choices directly.")
                    tans = "A" if first_is_true else "B"
                if a.bw != "none":
                    assert not rev, "both-ways loss needs --tsi_rev_prob 0"
                    bw_tsi = (tq, tans)
                else:
                    bt = m.build(enc, tq, order=order, answer=tans)
                    ids_t = bt["input_ids"]; plt = bt["prompt_len"]
                    ht = fwd([ids_t], [bt["feats"]], [list(bt["grid"])])
                    et = plt + 1 if a.aux_tok1 else len(ids_t)     # stage 30: answer token only
                    tl = F.cross_entropy((ht[0, plt - 1:et - 1] @ W.T).float(), torch.tensor(ids_t[plt:et], device=dev))
                    loss = loss + a.tsi_lam * tl
                    rec.update(tsi=tl.item())
            if a.swap_lam > 0 and rng.random() < a.swap_frac:
                # Caption-free control (jigsaw-style): are the two halves in their original order?
                swapped = rng.random() < 0.5
                order = (list(range(T // 2, T)) + list(range(T // 2))) if swapped else list(range(T))
                sq = ("The two halves of this video may have been swapped." + chr(10)
                      + "Is this video shown in its original order? Answer yes or no.")
                bs_ = m.build(enc, sq, order=order, answer=("no" if swapped else "yes"))
                ids_s = bs_["input_ids"]; pls = bs_["prompt_len"]
                hs_ = fwd([ids_s], [bs_["feats"]], [list(bs_["grid"])])
                sl = F.cross_entropy((hs_[0, pls - 1:len(ids_s) - 1] @ W.T).float(), torch.tensor(ids_s[pls:], device=dev))
                loss = loss + a.swap_lam * sl
                rec.update(swap=sl.item())
            if a.aot_lam > 0 and rng.random() < a.aot_frac:
                # arrow-of-time auxiliary QA on the same clip: frame-level reversed vs original
                rev = rng.random() < 0.5
                if rev:
                    # the frame-reversed encoding, shown with an increasing clock = video played backwards
                    feats = enc_r["feats"].reshape(-1, enc_r["feats"].shape[-1]); ts = enc["ts"][:T]
                else:
                    feats, ts, grid = m.video_variant(enc)
                aq = "Is this video playing forward or in reverse?" + chr(10) + "Answer with \"forward\" or \"reverse\"."
                text = m.prompt_text(aq, ts, n)
                ids_a = m.ids(text); pla = len(ids_a)
                ids_a = ids_a + m.ids(("reverse" if rev else "forward") + "<|im_end|>" + chr(10))
                ha = fwd([ids_a], [feats], [[T, H, Wd]])
                aot = F.cross_entropy((ha[0, pla - 1:len(ids_a) - 1] @ W.T).float(), torch.tensor(ids_a[pla:], device=dev))
                loss = loss + a.aot_lam * aot
                rec.update(aot=aot.item())
            scaler.scale(loss / a.accum).backward()
            if bw_tsi is not None:
                bw_aux(enc, bw_tsi[0], bw_tsi[1], a.tsi_lam, "tsi", rec)
            if bw_even and a.bw == "mean":
                el_ = bw_ce(enc, q, list(range(T))[::-1], ans, 0)
                scaler.scale(0.5 * el_ / a.accum).backward(); rec.update(even_r=el_.item())
            if use_con and gc_job is not None:
                # GradCache second pass: re-forward the views with graph, chunk by chunk, and inject the
                # cached gradient d(loss)/d(rep). Exactly equals backprop through all views jointly.
                g_ids, g_feats, g_grids, g_pos, g_reps = gc_job
                for c in range(0, len(g_ids), a.chunk):
                    fwd(g_ids[c:c + a.chunk], g_feats[c:c + a.chunk], g_grids[c:c + a.chunk], cap_pos=g_pos[c:c + a.chunk])
                    rc = cap.take()
                    (rc * g_reps.grad[c:c + a.chunk]).sum().backward()
            if gen_job is not None:
                # Stage 14 G / P on the same TSI aux sample (original order, same captions as the QA).
                # G: teacher-forced CE on the model's own composed description y_w = "First, c1. Then, c2."
                # P: DPO with y_l = the same two captions in swapped order; reference = frozen base model
                #    (adapter disabled); summed answer-token log-probs, beta = tsi_pref_beta.
                c1, c2 = gen_job
                low = lambda t: t[0].lower() + t[1:] if t else t
                gq = "Describe what happens in this video, in order."
                seqs = [f"First, {low(c1)}. Then, {low(c2)}."]
                if a.tsi_pref_lam > 0:
                    seqs.append(f"First, {low(c2)}. Then, {low(c1)}.")
                bg = [m.build(enc, gq, order=list(range(T)), answer=y) for y in seqs]
                g_ids = [x["input_ids"] for x in bg]; g_pl = [x["prompt_len"] for x in bg]
                g_feats = [x["feats"] for x in bg]; g_grid = [list(x["grid"]) for x in bg]

                def tok_lp(hrow, i):
                    lg = (hrow[g_pl[i] - 1:len(g_ids[i]) - 1] @ W.T).float()
                    return -F.cross_entropy(lg, torch.tensor(g_ids[i][g_pl[i]:], device=dev), reduction="none")
                hg = fwd(g_ids, g_feats, g_grid)
                lps = [tok_lp(hg[i], i) for i in range(len(seqs))]
                gterm = 0.0
                if a.tsi_gen_lam > 0:
                    gl = -lps[0].mean()
                    gterm = gterm + a.tsi_gen_lam * gl
                    rec.update(gen=gl.item())
                if a.tsi_pref_lam > 0:
                    with torch.no_grad(), pm.disable_adapter():
                        hr = fwd(g_ids, g_feats, g_grid)
                        ref = [tok_lp(hr[i], i).sum() for i in range(2)]
                    pw, pl_ = lps[0].sum(), lps[1].sum()
                    margin = (pw - ref[0]) - (pl_ - ref[1])
                    dpo = -F.logsigmoid(a.tsi_pref_beta * margin)
                    gterm = gterm + a.tsi_pref_lam * dpo
                    rec.update(pref=dpo.item(), pref_margin=margin.item(), pref_acc=float(pw.item() > pl_.item()),
                               ref_acc=float(ref[0].item() > ref[1].item()))
                scaler.scale(gterm / a.accum).backward()
            # Stage 15 auxiliaries: own rng streams (draws: 1 gate, then 3 when the gate opens), separate
            # backward after the main one (memory). The main rng, LM rows and TSI QA stay as in the baseline.
            if a.cam_lam > 0 and vid in cam and cam_rng.random() < a.cam_frac:
                r_var, r_fmt, r_side = cam_rng.random(), cam_rng.random(), cam_rng.random()
                vs = cam[vid]; var = vs[min(int(r_var * len(vs)), len(vs) - 1)]
                cq, cans = cam_qa(var, r_fmt, r_side)
                enc_c = load_feats(MODEL_TAG, "nextqa_cam", f"{vid}__{var}", 8)
                if a.bw != "none":
                    bw_aux(enc_c, cq, cans, a.cam_lam, "cam", rec)
                else:
                    bc = m.build(enc_c, cq, order=list(range(enc_c["grid"][0])), answer=cans)
                    ids_c = bc["input_ids"]; plc = bc["prompt_len"]
                    hc = fwd([ids_c], [bc["feats"]], [list(bc["grid"])])
                    ec = plc + 1 if a.aux_tok1 else len(ids_c)
                    cl = F.cross_entropy((hc[0, plc - 1:ec - 1] @ W.T).float(), torch.tensor(ids_c[plc:ec], device=dev))
                    scaler.scale(a.cam_lam * cl / a.accum).backward()
                    rec.update(cam=cl.item())
            if a.cam_inv_lam > 0 and vid in cam and cinv_rng.random() < a.cam_inv_frac:
                # Stage 25 M-inv: own stream (gate, then 4 draws); same synthetic clips as M, family question
                # whose answer is shared by both directions (time-even). Separate backward like M.
                r_var, r_fmt, r_side, r_perm = (cinv_rng.random() for _ in range(4))
                vs = cam[vid]; var = vs[min(int(r_var * len(vs)), len(vs) - 1)]
                ciq, cians = cam_inv_qa(var, r_fmt, r_side, r_perm)
                enc_ci = load_feats(MODEL_TAG, "nextqa_cam", f"{vid}__{var}", 8)
                bci = m.build(enc_ci, ciq, order=list(range(enc_ci["grid"][0])), answer=cians)
                ids_ci = bci["input_ids"]; plci = bci["prompt_len"]
                hci = fwd([ids_ci], [bci["feats"]], [list(bci["grid"])])
                cil = F.cross_entropy((hci[0, plci - 1:len(ids_ci) - 1] @ W.T).float(), torch.tensor(ids_ci[plci:], device=dev))
                scaler.scale(a.cam_inv_lam * cil / a.accum).backward()
                rec.update(cam_inv=cil.item(), **({"cam_inv_yn": cil.item()} if r_fmt < 0.5 else {"cam_inv_mc": cil.item()}))
            if a.v_lam > 0 and vid in tsi and v_rng.random() < a.v_frac:
                # TSI-V (stage 18): the TSI order fact queried from the video side. Two clips of the same video
                # in one input: the original and the one with its halves swapped ("c2, then c1"), in random
                # order; which clip shows "c1, then c2"? Clock keeps increasing across both clips; no separator
                # frame (unlike the Vinoground concat protocol).
                r_pos, r_fmt, r_ask = v_rng.random(), v_rng.random(), v_rng.random()
                # amendment (12-02, before any TSI-V eval): with prob v_rev_prob the statement is "c2, then c1"
                # and the answer is the swapped clip, so "pick the clip without a jump cut" stops predicting it.
                v_rev = a.v_rev_prob > 0 and v_rng.random() < a.v_rev_prob
                vc1, vc2 = tsi[vid]
                if v_rev:
                    vc1, vc2 = vc2, vc1
                lo_ = lambda t: t[0].lower() + t[1:] if t else t
                hT = T // 2
                o_true, o_swap = list(range(T)), list(range(hT, T)) + list(range(hT))
                first_true = r_pos < 0.5
                v_order = (o_true + o_swap) if first_true else (o_swap + o_true)
                stmt_first = first_true != v_rev     # is the clip that matches the statement the first one?
                ts0 = list(enc["ts"][:T]); dts = ts0[1] - ts0[0]
                v_ts = ts0 + [ts0[-1] + dts * (k + 1) for k in range(T)]
                stmt = f'"{lo_(vc1)}, then {lo_(vc2)}"'
                head = "This video shows two clips, one after the other. "
                if a.v_fmt == "evalfmt":
                    # stage 18b (TSI-V2): same item, input in the Vinoground 8-frame layout (one extra draw, after
                    # the v_rev draw): mid 40% (4+4 frames), k3 40% (3 + black + 4), k4 20% (4 + black + 3)
                    r_lay = v_rng.random()
                    lay = "mid" if r_lay < 0.4 else ("k3" if r_lay < 0.8 else "k4")
                    enc_v = load_feats(MODEL_TAG, "nextqa_v2", f"{vid}__{lay}_{'t' if first_true else 's'}", 8)
                    v_order, v_ts = list(range(enc_v["grid"][0])), None
                    if lay != "mid":
                        head = "This video shows two clips separated by a black frame. "
                elif a.v_fmt == "rand":
                    # stage 18c (layout-randomized TSI-V): no benchmark statistics. Three draws after the v_rev draw:
                    # layout mid/k3/k4 uniform; separator black or gray 50/50 (k3/k4 only); phrasing 50/50
                    r_lay, r_sep, r_head = v_rng.random(), v_rng.random(), v_rng.random()
                    lay = ("mid", "k3", "k4")[min(int(r_lay * 3), 2)]
                    sep = None if lay == "mid" else ("black" if r_sep < 0.5 else "gray")
                    if sep == "gray":
                        lay += "g"
                    heads = (("This video shows two clips separated by a {c} frame. ",
                              "This video contains two clips with a blank {c} screen between them. ") if sep else
                             ("This video shows two clips, one after the other. ",
                              "This video is made of two clips played back to back. "))
                    head = heads[int(r_head < 0.5)].format(c=sep)
                    enc_v = load_feats(MODEL_TAG, "nextqa_v2", f"{vid}__{lay}_{'t' if first_true else 's'}", 8)
                    v_order, v_ts = list(range(enc_v["grid"][0])), None
                else:
                    enc_v = enc
                if r_fmt < 0.5:
                    vq = head + f"Which clip shows {stmt}?\nA. The first clip\nB. The second clip\n" + MC_TAIL
                    vans = "A" if stmt_first else "B"
                else:
                    ask_first = r_ask < 0.5
                    vq = head + f"Does the {'first' if ask_first else 'second'} clip show {stmt}?\nAnswer yes or no."
                    vans = "yes" if ask_first == stmt_first else "no"
                bv = m.build(enc_v, vq, order=v_order, ts=v_ts, answer=vans)
                ids_v = bv["input_ids"]; plv = bv["prompt_len"]
                hv = fwd([ids_v], [bv["feats"]], [list(bv["grid"])])
                vl = F.cross_entropy((hv[0, plv - 1:len(ids_v) - 1] @ W.T).float(), torch.tensor(ids_v[plv:], device=dev))
                scaler.scale(a.v_lam * vl / a.accum).backward()
                rec.update(v=vl.item(), **({"v_mc": vl.item()} if r_fmt < 0.5 else {"v_yn": vl.item()}),
                           **({"v_r": vl.item()} if v_rev else {"v_f": vl.item()}))
            if a.inv_lam > 0 and vid in tsi and inv_rng.random() < a.inv_frac:
                # TSI-inv (stage 21): the time-even twin of the TSI order fact, same own half captions. Draws: gate,
                # then 5 (format, positive/negative, text order, which own caption, reversal), then the distractor
                # draws. Video reversed with prob inv_rev_prob (clock kept increasing); the label does not change.
                r_fmt, r_pos, r_swap, r_which, r_rev = (inv_rng.random() for _ in range(5))
                ic1, ic2 = tsi[vid]
                ioc = inv_distractor(vid, tsi, inv_pool, inv_rng)
                iq, ians = inv_qa(ic1, ic2, ioc, r_fmt, r_pos, r_swap, r_which)
                inv_rev = r_rev < a.inv_rev_prob
                bi = m.build(enc, iq, order=(list(range(T))[::-1] if inv_rev else list(range(T))), answer=ians)
                ids_i = bi["input_ids"]; pli = bi["prompt_len"]
                hi = fwd([ids_i], [bi["feats"]], [list(bi["grid"])])
                il = F.cross_entropy((hi[0, pli - 1:len(ids_i) - 1] @ W.T).float(), torch.tensor(ids_i[pli:], device=dev))
                scaler.scale(a.inv_lam * il / a.accum).backward()
                rec.update(inv=il.item(), **({"inv_r": il.item()} if inv_rev else {"inv_f": il.item()}),
                           **({"inv_yn": il.item()} if r_fmt < 0.5 else {"inv_mc": il.item()}))
            if a.obj_lam > 0 and vid in obj and obj_rng.random() < a.obj_frac:
                r_var, r_fmt, r_side, r_perm = (obj_rng.random() for _ in range(4))
                fam, oname, ovs = obj[vid]; ovar = ovs[min(int(r_var * len(ovs)), len(ovs) - 1)]
                oq, oans = obj_qa(fam, oname, ovs, ovar, r_fmt, r_side, r_perm)
                enc_o = load_feats(MODEL_TAG, a.obj_store, f"{vid}__{ovar}", 8)
                bo = m.build(enc_o, oq, order=list(range(enc_o["grid"][0])), answer=oans)
                ids_o = bo["input_ids"]; plo = bo["prompt_len"]
                ho = fwd([ids_o], [bo["feats"]], [list(bo["grid"])])
                ol = F.cross_entropy((ho[0, plo - 1:len(ids_o) - 1] @ W.T).float(), torch.tensor(ids_o[plo:], device=dev))
                scaler.scale(a.obj_lam * ol / a.accum).backward()
                rec.update(obj=ol.item(), **({"obj_still": ol.item()} if ovar == "still" else {"obj_move": ol.item()}))
            if a.sp_lam > 0 and vid in sp and sp_rng.random() < a.sp_frac:
                r_it, r_fmt, r_side = sp_rng.random(), sp_rng.random(), sp_rng.random()
                subj, its = sp[vid]
                sq_, sans = sp_qa(subj, its[min(int(r_it * len(its)), len(its) - 1)], r_fmt, r_side)
                bsp = m.build(enc, sq_, order=list(range(T)), answer=sans)
                ids_p = bsp["input_ids"]; plp = bsp["prompt_len"]
                hp = fwd([ids_p], [bsp["feats"]], [list(bsp["grid"])])
                spl = F.cross_entropy((hp[0, plp - 1:len(ids_p) - 1] @ W.T).float(), torch.tensor(ids_p[plp:], device=dev))
                scaler.scale(a.sp_lam * spl / a.accum).backward()
                rec.update(sp=spl.item())
            # Stage 16 ST-1a': 1 gate draw per row on an item video, then 4 draws when it opens.
            if a.st_lam > 0 and vid in st:
                subj, S0, ask, moving = st[vid]
                if st_rng.random() < (a.st_frac_move if moving else a.st_frac_zero):
                    r_rev, r_nopt, r_perm, r_style = (st_rng.random() for _ in range(4))
                    order = list(range(T))[::-1] if r_rev < 0.5 else list(range(T))
                    S_eff = S0[::-1] if r_rev < 0.5 else S0
                    ts_st = enc["ts"][:T]          # a reordered video keeps an increasing clock (video_variant)
                    _, lab = SF.reasoning(subj, S_eff, ts_st, ask)
                    _, gi, texts = SF.options(lab, ask, r_nopt, random.Random(int(r_perm * 2 ** 31)), int(r_style < 0.5))
                    if a.st_target == "trace":
                        qs_ = SF.question(subj, ask, texts, SF.ST_TAIL.format(subj))
                        ans_ = SF.target(subj, S_eff, ts_st, ask, SF.LETTERS[gi])
                    else:
                        qs_ = SF.question(subj, ask, texts, SF.MC_TAIL)
                        ans_ = SF.LETTERS[gi]
                    bs = m.build(enc, qs_, order=order, answer=ans_)
                    ids_s = bs["input_ids"]; pls = bs["prompt_len"]
                    hs = fwd([ids_s], [bs["feats"]], [list(bs["grid"])])
                    lg = (hs[0, pls - 1:len(ids_s) - 1] @ W.T).float()
                    tg = torch.tensor(ids_s[pls:], device=dev)
                    stl = F.cross_entropy(lg, tg)
                    scaler.scale(a.st_lam * stl / a.accum).backward()
                    li = len(ids_s) - pls - 3        # target ends with: letter, <|im_end|>, newline
                    assert m.tok.decode([ids_s[pls + li]]).strip() == SF.LETTERS[gi]
                    rec.update(st=stl.item(), st_ans=F.cross_entropy(lg[li:li + 1], tg[li:li + 1]).item(),
                               st_move=float(moving), st_rev=float(r_rev < 0.5))
            for k, v in rec.items():
                agg.setdefault(k, []).append(v)
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        skipped += int(not torch.isfinite(gn))
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        if (step + 1) % a.log_every == 0 or step == 0:
            el = time.time() - t0
            r = {k: round(sum(v) / len(v), 4) for k, v in agg.items()}
            r.update(step=step + 1, lr=sched.get_last_lr()[0], gnorm=round(float(gn), 3), scale=scaler.get_scale(), skipped=skipped, min=round(el / 60, 1),
                     eta_min=round(el / (step + 1) * (a.steps - step - 1) / 60, 1), mem=round(torch.cuda.max_memory_allocated() / 1e9, 2))
            print(json.dumps(r), flush=True); logf.write(json.dumps(r) + "\n"); logf.flush()
            agg = {}
    pm.save_pretrained(os.path.join(a.out, "adapter"))
    print("SAVED", flush=True)


if __name__ == "__main__":
    main()
