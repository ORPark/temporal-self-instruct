"""Stage 16 ST-1a' (state-trace learning): the text formats shared by training (train.py --st_lam) and
evaluation (scripts/state_trace_eval.py). Fixed before any ST-1 result (2026-11-29).

A slot state is the mean box centre of the subject over the slot's two frames (the stage-15 S rule,
make_spatial_labels.slot_states): a frame box counts only if it covers < 90% of the image, a slot has a
state only if both frames have a box and the two centres differ by <= 0.15 on each axis. States are
rounded to 2 decimals, and every number in the reasoning line is computed from the rounded values, so the
arithmetic written in the text is exact.

Axis rule on the change between the first and the last visible slot (d = last - first):
  |d| >= 0.15 -> moves (x: + right, - left; y: + down, - up)
  |d| <  0.06 -> none
  otherwise   -> small (not used for an answer)
"""
MOVE, STILL = 0.15, 0.06
FULL_AREA, MAX_IN_SLOT = 0.9, 0.15

ST_TAIL = ("First write the position of the {} at each time, then describe the movement, "
           "then answer with the option's letter.")
MC_TAIL = "Answer with the option's letter from the given choices directly."
HEAD = "Positions of the {} (x: 0 = left edge, 1 = right edge; y: 0 = top edge, 1 = bottom edge):"

DIRS = ["left", "right", "up", "down", "up-left", "up-right", "down-left", "down-right", "still"]
SIGMA = {"left": "right", "right": "left", "up": "down", "down": "up", "up-left": "down-right",
         "down-right": "up-left", "up-right": "down-left", "down-left": "up-right", "still": "still"}
# two option styles (drawn per item)
PHRASE = [
    {"left": "To the left", "right": "To the right", "up": "Up", "down": "Down",
     "up-left": "Up and to the left", "up-right": "Up and to the right",
     "down-left": "Down and to the left", "down-right": "Down and to the right",
     "still": "It does not move", "neither": "Neither"},
    {"left": "Leftwards.", "right": "Rightwards.", "up": "Upwards.", "down": "Downwards.",
     "up-left": "Upwards and leftwards.", "up-right": "Upwards and rightwards.",
     "down-left": "Downwards and leftwards.", "down-right": "Downwards and rightwards.",
     "still": "No movement.", "neither": "Neither."},
]
LETTERS = "ABCDEFGH"
_IRREG_PL = {"men", "women", "people", "children", "kids", "police", "cattle", "sheep", "fish", "geese", "mice"}
_PREP = ("in", "on", "with", "of", "at", "wearing", "holding", "near", "from", "by")


def slot_states(boxes, T=4):
    fs = []
    for b in boxes:
        if b is None or not (b[2] > b[0] and b[3] > b[1]) or (b[2] - b[0]) * (b[3] - b[1]) / 1e6 >= FULL_AREA:
            fs.append(None)
        else:
            fs.append(((b[0] + b[2]) / 2000, (b[1] + b[3]) / 2000))
    out = []
    for k in range(T):
        a, c = fs[2 * k], fs[2 * k + 1]
        if a is None or c is None or abs(a[0] - c[0]) > MAX_IN_SLOT or abs(a[1] - c[1]) > MAX_IN_SLOT:
            out.append(None)
        else:
            out.append((round((a[0] + c[0]) / 2, 2), round((a[1] + c[1]) / 2, 2)))
    return out


def plural(subj):
    w = subj.lower().split()
    for k, t in enumerate(w):
        if t in _PREP and k > 0:
            w = w[:k]; break
    h = w[-1]
    return h in _IRREG_PL or (h.endswith("s") and not h.endswith("ss") and h not in ("bus", "glass", "dress"))


def axis_word(d, axis):
    if abs(d) >= MOVE:
        return ("right" if d > 0 else "left") if axis == "x" else ("down" if d > 0 else "up")
    return "none" if abs(d) < STILL else "small"


def change(S):
    """-> (i_first, i_last, dx, dy, wx, wy) on the visible slots, or None if < 2 visible."""
    V = [k for k, s in enumerate(S) if s is not None]
    if len(V) < 2:
        return None
    f, l = V[0], V[-1]
    dx, dy = round(S[l][0] - S[f][0], 2), round(S[l][1] - S[f][1], 2)
    return f, l, dx, dy, axis_word(dx, "x"), axis_word(dy, "y")


def overall(wx, wy):
    """-> a DIRS label if neither axis is 'small', else None."""
    if "small" in (wx, wy):
        return None
    if wx == "none" and wy == "none":
        return "still"
    if wy == "none":
        return wx
    if wx == "none":
        return wy
    return f"{wy}-{wx}"


def trace_block(subj, S, ts):
    lines = [HEAD.format(subj)]
    for s, t in zip(S, ts):
        lines.append(f"{t:.1f}s: " + ("not visible" if s is None else f"x={s[0]:.2f}, y={s[1]:.2f}"))
    return "\n".join(lines)


def _sgn(d):
    return f"{d:+.2f}"


def reasoning(subj, S, ts, ask):
    """ask: ('all',) or ('x',) or ('y',). Returns (change line + conclusion, answer label)."""
    f, l, dx, dy, wx, wy = change(S)
    line = f"Change from {ts[f]:.1f}s to {ts[l]:.1f}s: x {_sgn(dx)} ({wx}), y {_sgn(dy)} ({wy})."
    pl = plural(subj)
    mv, st = ("move", "stay") if pl else ("moves", "stays")
    do = "do" if pl else "does"
    if ask[0] == "all":
        lab = overall(wx, wy)
        if lab == "still":
            concl = f"So the {subj} {st} in place."
        elif "-" in lab:
            v, h = lab.split("-")
            concl = f"So the {subj} {mv} {v} and to the {h}."
        else:
            concl = f"So the {subj} {mv} " + (f"to the {lab}." if lab in ("left", "right") else f"{lab}.")
    else:
        w = wx if ask[0] == "x" else wy
        assert w != "small"
        lab = "neither" if w == "none" else w
        if w == "none":
            concl = f"So the {subj} {do} not move " + ("left or right." if ask[0] == "x" else "up or down.")
        else:
            concl = f"So the {subj} {mv} " + (f"to the {w}." if w in ("left", "right") else f"{w}.")
    return line + "\n" + concl, lab


def ask_of(S):
    """Question family for a state sequence: ('all',) when the overall label is defined, else a single
    axis whose word is not 'small' (x first), else None."""
    c = change(S)
    if c is None:
        return None
    _, _, _, _, wx, wy = c
    if overall(wx, wy) is not None:
        return ("all",)
    if wx != "small":
        return ("x",)
    if wy != "small":
        return ("y",)
    return None


def is_moving(S, ask):
    _, _, _, _, wx, wy = change(S)
    if ask[0] == "all":
        return overall(wx, wy) != "still"
    return (wx if ask[0] == "x" else wy) != "none"


def options(lab, ask, r_nopt, rng, style):
    """Option labels (correct first, then distractors) shuffled by rng. The time-reversed label is always
    a distractor when it differs from the answer."""
    if ask[0] == "all":
        n = 2 + min(int(r_nopt * 4), 3)                      # 2..5 options
        if lab == "still":
            dist = [d for d in DIRS if d != "still"]
            rng.shuffle(dist)
            opts = [lab] + dist[: n - 1]
        else:
            rest = [d for d in DIRS if d not in (lab, SIGMA[lab])]
            rng.shuffle(rest)
            opts = [lab, SIGMA[lab]] + rest[: n - 2]
    else:
        pair = ["left", "right"] if ask[0] == "x" else ["up", "down"]
        if lab == "neither":
            opts = ["neither"] + pair
        else:
            opts = [lab, SIGMA[lab]] + (["neither"] if r_nopt < 0.5 else [])
    rng.shuffle(opts)
    return opts, opts.index(lab), [PHRASE[style][o] for o in opts]


def question(subj, ask, texts, tail):
    s = f"the {subj}"
    be = "do" if plural(subj) else "does"
    if ask[0] == "all":
        q = f"How {be} {s} move in this video?"
    elif ask[0] == "x":
        q = f"{be.capitalize()} {s} move to the left or to the right in this video?"
    else:
        q = f"{be.capitalize()} {s} move up or down in this video?"
    body = "\n".join(f"{LETTERS[k]}. {t}" for k, t in enumerate(texts))
    return f"{q}\n{body}\n{tail}"


def target(subj, S, ts, ask, letter):
    r, _ = reasoning(subj, S, ts, ask)
    return f"{trace_block(subj, S, ts)}\n{r}\nAnswer: {letter}"
