"""Motion QA for compositional distillation (TSI + motion labels).
A label is a direction sequence over the clip, e.g. ["left"] or ["up", "left"] (values: left/right/up/down).
Time reversal sigma reverses the sequence and flips each direction: ["up","left"] -> ["right","down"].
Questions mirror TSI's format (50% yes/no, 50% two-option MC with the true sequence and its sigma image)."""
import re

NL = "\n"
FLIP = {"left": "right", "right": "left", "up": "down", "down": "up"}
_DET = re.compile(r"^(a|an|the|this|that|these|those|his|her|their|its|one|two|three|four|some|another)\b", re.I)


def sigma_dirs(dirs):
    return [FLIP[d] for d in reversed(dirs)]


def valid_label(dirs):
    """Usable only if every value is a known direction and the sigma image differs (else true == distractor)."""
    return bool(dirs) and all(d in FLIP for d in dirs) and sigma_dirs(dirs) != list(dirs)


def dir_phrase(dirs, cap=False):
    s = ", then ".join(dirs)
    return s[:1].upper() + s[1:] if cap else s


def subject_np(subject):
    s = subject.strip().rstrip(".")
    if _DET.match(s):
        return s[:1].lower() + s[1:]
    return "the " + s


def yn_question(sb, dirs):
    return f"Does {sb} move {dir_phrase(dirs)} in this video?" + NL + "Answer yes or no."


def mc_question(sb, oa, ob):
    """oa / ob: option texts (already capitalised direction phrases)."""
    return (f"In which direction does {sb} move in this video?" + NL + f"A. {oa}" + NL + f"B. {ob}" + NL
            + "Answer with the option's letter from the given choices directly.")


def motion_qa(subject, dirs, rng):
    """Returns (question, answer). Consumes 2 rng draws."""
    true, alt = list(dirs), sigma_dirs(dirs)
    sb = subject_np(subject)
    if rng.random() < 0.5:
        ask_true = rng.random() < 0.5
        d = true if ask_true else alt
        return yn_question(sb, d), ("yes" if ask_true else "no")
    first_is_true = rng.random() < 0.5
    oa, ob = dir_phrase(true, True), dir_phrase(alt, True)
    if not first_is_true:
        oa, ob = ob, oa
    return mc_question(sb, oa, ob), ("A" if first_is_true else "B")
