"""Benchmark loaders -> uniform items; metrics.

item: dict(bench, sub, qid, store, vid, question, options, gold, dim)
  store: frame-store directory under data/frames; vid: video id inside it
  options: list of options, each a list of surface variants scored by logsumexp
Protocol (identical for every method compared): N uniformly sampled frames (segment centres),
H*W <= 360*360, thinking disabled, option chosen by max log-likelihood over the given options.
"""
import json, os, re
from collections import defaultdict
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "data", "raw")
LETTERS = "ABCDEFGHIJ"


def _letters_in(q):
    return [m.group(1) for m in re.finditer(r"(?m)^([A-J])\.\s", q)]


def tempcompass():
    items = []
    df = pd.read_parquet(f"{RAW}/tempcompass/multi-choice/test-00000-of-00001.parquet")
    for i, r in df.iterrows():
        ls = _letters_in(r.question)
        items.append(dict(bench="tempcompass", sub="mc", qid=f"mc{i}", store="tempcompass", vid=r.video_id,
                          question=r.question + "\nPlease directly give the best option:",
                          options=[[l] for l in ls], gold=ls.index(r.answer.strip()[0]), dim=r.dim))
    df = pd.read_parquet(f"{RAW}/tempcompass/yes_no/test-00000-of-00001.parquet")
    for i, r in df.iterrows():
        items.append(dict(bench="tempcompass", sub="yn", qid=f"yn{i}", store="tempcompass", vid=r.video_id,
                          question=r.question + "\nPlease answer yes or no:",
                          options=[["yes", "Yes"], ["no", "No"]], gold=0 if r.answer.strip().lower().startswith("yes") else 1, dim=r.dim))
    df = pd.read_parquet(f"{RAW}/tempcompass/caption_matching/test-00000-of-00001.parquet")
    for i, r in df.iterrows():
        labels = re.findall(r"(?m)^(\w+ [A-Z0-9]):", r.question)  # "Option 1", "Sentence A", "Caption B", ...
        g = labels.index(r.answer.split(":")[0].strip())
        items.append(dict(bench="tempcompass", sub="cm", qid=f"cm{i}", store="tempcompass", vid=r.video_id,
                          question=r.question + "\nPlease directly give the best option:",
                          options=[[l] for l in labels], gold=g, dim=r.dim))
    return items


def vinoground():
    items = []
    meta = pd.read_csv(f"{RAW}/vinoground/vinoground.csv").set_index("index")
    for r in json.load(open(f"{RAW}/vinoground/vinoground_textscore.json", encoding="utf-8")):
        vid = os.path.splitext(os.path.basename(r["video_name"]))[0]
        pair = int(r["idx"].split("_")[0])
        items.append(dict(bench="vinoground", sub="text", qid="t" + r["idx"], store="vinoground", vid=vid,
                          question=r["question"], options=[["A"], ["B"]], gold="AB".index(r["GT"]),
                          dim=meta.loc[pair, "major"], pair=pair))
    for r in json.load(open(f"{RAW}/vinoground/vinoground_videoscore.json", encoding="utf-8")):
        vid = os.path.splitext(os.path.basename(r["video_name"]))[0]
        pair = int(r["idx"].split("_")[0])
        items.append(dict(bench="vinoground", sub="video", qid="v" + r["idx"], store="vinoground_concat", vid=vid,
                          question=r["question"], options=[["A"], ["B"]], gold="AB".index(r["GT"]),
                          dim=meta.loc[pair, "major"], pair=pair))
    return items


def tomato():
    items = []
    df = pd.read_parquet(f"{RAW}/tomato/data/test-00000-of-00001.parquet")
    for _, r in df.iterrows():
        opts = list(r.options)
        q = r.question + "\n" + "\n".join(f"{LETTERS[k]}. {o}" for k, o in enumerate(opts)) + \
            "\nAnswer with the option's letter from the given choices directly."
        vid = os.path.splitext(r.video_path.split("videos/", 1)[-1])[0].replace("/", "__")
        items.append(dict(bench="tomato", sub="all", qid=f"to{r.id}", store="tomato", vid=vid, question=q,
                          options=[[LETTERS[k]] for k in range(len(opts))], gold=int(r.answer),
                          dim=r.reason_type, demo=r.demonstration_type))
    return items


def nextqa_dev(n_train=1200, seed=1234):
    """NExT-QA MC questions on videos never touched by the first n_train training rows (all training
    runs use the same seed/order), for choosing decoding hyper-parameters without test data."""
    import sys as _s, os as _o
    _s.path.insert(0, _o.path.join(ROOT, "scripts"))
    from train import load_nextqa
    used = {v for v, _, _ in load_nextqa(seed)[:n_train]}
    items = []
    d = json.load(open(f"{RAW}/llava_video/0_30_s_nextqa/0_30_s_nextqa_mc_qa_processed.json", encoding="utf-8"))
    for k, x in enumerate(d):
        vid = os.path.splitext(os.path.basename(x["video"]))[0]
        if vid in used or not os.path.exists(os.path.join(ROOT, "data", "feats", os.environ.get("VTC_MODEL", "Qwen/Qwen3.5-2B").split("/")[-1], "nextqa_f8", vid + ".pt")):
            continue
        q = x["conversations"][0]["value"].replace("<image>\n", "").strip()
        q = q.replace("Please provide your answer by stating the letter followed by the full option.",
                      "Answer with the option's letter from the given choices directly.")
        ls = _letters_in(q)
        gold = x["conversations"][1]["value"].strip()[0]
        if gold not in ls:
            continue
        items.append(dict(bench="nextqa_dev", sub="mc", qid=f"nq{k}", store="nextqa", vid=vid, question=q,
                          options=[[l] for l in ls], gold=ls.index(gold), dim="nextqa"))
    return items


_OPT_RE = re.compile(r"(?m)^((?:[A-J])\.|(?:\w+ [A-Z0-9]):) (.*)$")


def permute_options(question, perm):
    """Re-render a question with option *contents* permuted while labels stay in place:
    new label j shows old content perm[j]. Returns None if the question has no option lines."""
    ms = list(_OPT_RE.finditer(question))
    if len(ms) < 2:
        return None
    contents = [m.group(2) for m in ms]
    out, last = [], 0
    for j, m in enumerate(ms):
        out.append(question[last:m.start(2)]); out.append(contents[perm[j]]); last = m.end(2)
    out.append(question[last:])
    return "".join(out)


_OPT = re.compile(r"(?m)^\s*\(?([A-F])[\.\)]\s*(.*\S)\s*$")


def motionbench():
    """Stage 17: MotionBench dev (QA with public answers; the test half has none). The question text holds the
    stem followed by option lines ("A. ..."); the stem and options are re-joined in our standard format. One
    frame store entry per QA uid (scripts/extract_motionbench.py; windows for QA with start/end)."""
    items = []
    for l in open(f"{RAW}/motionbench/MotionBench/video_info.meta.jsonl", encoding="utf-8"):
        r = json.loads(l)
        for q in r.get("qa") or []:
            if q.get("answer") in (None, "", "NA"):
                continue
            ms = list(_OPT.finditer(q["question"]))
            if len(ms) < 2:
                continue
            stem = q["question"][:ms[0].start()].strip()
            letters = [m.group(1) for m in ms]
            if q["answer"] not in letters:
                continue
            text = stem + "\n" + "\n".join(f"{m.group(1)}. {m.group(2)}" for m in ms) + \
                "\nAnswer with the option's letter from the given choices directly."
            items.append(dict(bench="motionbench", sub=r.get("question_type") or "all", qid=f"mb{q['uid']}",
                              store="motionbench", vid=str(q["uid"]), question=text,
                              options=[[L] for L in letters], gold=letters.index(q["answer"]),
                              dim=r.get("question_type"), demo=r.get("video_type") or "none"))
    return items


TV_TASKS = ["action_count", "action_localization", "action_sequence", "egocentric_sequence", "moving_direction",
            "object_count", "object_shuffle", "scene_transition", "unexpected_action"]   # Action Antonym: no videos


def tvbench():
    """Stage 17: TVBench, 9 tasks (2,205 items). Options are the json candidates in their given order."""
    items = []
    for t in TV_TASKS:
        rows = json.load(open(f"{RAW}/tvbench/json/{t}.json", encoding="utf-8"))
        for i, r in enumerate(rows):
            c = list(r["candidates"])
            q = r["question"].strip() + "\n" + "\n".join(f"{LETTERS[k]}. {o}" for k, o in enumerate(c)) + \
                "\nAnswer with the option's letter from the given choices directly."
            items.append(dict(bench="tvbench", sub=t, qid=f"tv{t}{i}", store="tvbench", vid=f"{t}__{i}", question=q,
                              options=[[LETTERS[k]] for k in range(len(c))], gold=c.index(r["answer"]), dim=t))
    return items


def _ordo_heldout(store):
    """Stage 17: held-out curriculum clips (held-out backgrounds and templates), scored like any benchmark; the
    paper's held-out curriculum accuracy. Frame count is taken from the metadata file name at load time."""
    def load():
        import glob
        items = []
        for path in sorted(glob.glob(os.path.join(ROOT, "outputs", "ordo", f"{store}_heldout_f*.jsonl"))):
            for l in open(path, encoding="utf-8"):
                x = json.loads(l)
                L = [m.group(1) for m in re.finditer(r"(?m)^([A-H])\. ", x["question"])]
                items.append(dict(bench=f"{store}_heldout", sub=x["prim"], qid=f"{store}{x['id']}", store=store, vid=x["id"],
                                  question=x["question"], options=[[c] for c in L], gold=L.index(x["answer"]),
                                  dim=x["prim"], demo=x.get("sub")))
            break                                      # one frame budget per store
        return items
    return load


MV_TASKS = ["action_sequence", "action_prediction", "action_antonym", "fine_grained_action", "unexpected_action",
            "object_existence", "object_interaction", "object_shuffle", "moving_direction", "action_localization",
            "scene_transition", "action_count", "moving_count", "moving_attribute", "state_change", "character_order",
            "egocentric_navigation", "episodic_reasoning", "counterfactual_inference"]   # fine_grained_pose: NTU licence
MV_RAW = os.environ.get("MVBENCH_RAW", "C:/Users/OFFICE/data_ext/mvbench")


def mvbench19():
    """Stage 33: MVBench, 19 of 20 tasks (scripts/extract_mvbench.py). Same format as TVBench: options are the json
    candidates in their given order. Items whose video could not be extracted are skipped (counts are logged)."""
    items = []
    fdir = os.path.join(ROOT, "data", "frames", "mvbench19")
    for t in MV_TASKS:
        rows = json.load(open(f"{MV_RAW}/json/{t}.json", encoding="utf-8"))
        for i, r in enumerate(rows):
            if not os.path.exists(os.path.join(fdir, f"{t}__{i}.pkl")):
                continue
            c = list(r["candidates"])
            q = r["question"].strip() + "\n" + "\n".join(f"{LETTERS[k]}. {o}" for k, o in enumerate(c)) + \
                "\nAnswer with the option's letter from the given choices directly."
            items.append(dict(bench="mvbench19", sub=t, qid=f"mv{t}{i}", store="mvbench19", vid=f"{t}__{i}", question=q,
                              options=[[LETTERS[k]] for k in range(len(c))], gold=c.index(r["answer"]), dim=t))
    return items


LOADERS = {"tempcompass": tempcompass, "vinoground": vinoground, "tomato": tomato, "nextqa_dev": nextqa_dev,
           "motionbench": motionbench, "tvbench": tvbench, "mvbench19": mvbench19, "ordoA_heldout": _ordo_heldout("ordoA"), "ordoR_heldout": _ordo_heldout("ordoR")}


def metrics(recs, key="pred"):
    """recs: items with `key` (predicted option index). Returns flat dict of headline metrics."""
    out = {}
    by = defaultdict(list)
    for r in recs:
        by[(r["bench"], r["sub"])].append(r)
    for (b, s), rs in by.items():
        if b == "vinoground":
            continue
        out[f"{b}/{s}"] = 100 * sum(r[key] == r["gold"] for r in rs) / len(rs)
    for b in {r["bench"] for r in recs}:               # stage 17: overall accuracy of multi-task benchmarks
        if b in ("motionbench", "tvbench", "mvbench19") or b.endswith("_heldout"):
            rs = [r for r in recs if r["bench"] == b]
            out[f"{b}/ALL"] = 100 * sum(r[key] == r["gold"] for r in rs) / len(rs)
    vino =[r for r in recs if r["bench"] == "vinoground"]
    if vino:
        ok = {r["qid"]: r[key] == r["gold"] for r in vino}
        pairs = sorted({r["pair"] for r in vino})
        t = [ok.get(f"t{p}_pos") and ok.get(f"t{p}_neg") for p in pairs]
        v = [ok.get(f"v{p}_pos") and ok.get(f"v{p}_neg") for p in pairs]
        out["vinoground/text"] = 100 * sum(bool(x) for x in t) / len(pairs)
        out["vinoground/video"] = 100 * sum(bool(x) for x in v) / len(pairs)
        out["vinoground/group"] = 100 * sum(bool(a and b) for a, b in zip(t, v)) / len(pairs)
    return out
