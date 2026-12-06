"""Core utilities: frame loading, cached video features, sequence construction with arbitrary
slot order / timestamps, and option scoring with a shared video prefix.

Design notes
- Qwen3.5 merges 2 consecutive frames into one temporal *slot* (temporal_patch_size=2). The vision
  encoder attends within a slot only, so per-slot features are independent of slot order. We encode
  each video once, cache the per-slot features, and build reordered / dropped variants purely on the
  LLM side (identical to re-running the processor on reordered frame pairs).
- Each slot is laid out as `<t seconds><|vision_start|><|video_pad|>*n<|vision_end|>` inside an outer
  `<|vision_start|> ... <|vision_end|>`, exactly as `Qwen3VLProcessor` produces.
- Frames are resized so H*W <= 360*360 (floor to multiples of 32), same as the official VT-Contrast
  training config (max_pixels=360*360), for train and eval alike.
"""
import io, math, os, pickle
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FRAMES = os.path.join(ROOT, "data", "frames")
MAX_PIX = 360 * 360
FACTOR = 32

# Model / precision are chosen by environment so every script follows the same setting.
# Local default: Qwen3.5-2B in fp16 (GTX 1060). Cloud pilot: VTC_MODEL=Qwen/Qwen3.5-9B VTC_DTYPE=bf16.
MODEL_NAME = os.environ.get("VTC_MODEL", "Qwen/Qwen3.5-2B")
MODEL_TAG = MODEL_NAME.split("/")[-1]
DTYPE = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[os.environ.get("VTC_DTYPE", "fp16")]
ATTN = os.environ.get("VTC_ATTN", "sdpa")
DEVICE = os.environ.get("VTC_DEVICE", "cuda")


def sample_idx(n, N):
    return [min(n - 1, int((i + 0.5) * n / N)) for i in range(N)]


FEATS = os.path.join(ROOT, "data", "feats")


def feat_path(model_tag, store, vid, N):
    return os.path.join(FEATS, model_tag, f"{store}_f{N}", f"{vid}.pt")


def load_feats(model_tag, store, vid, N):
    return torch.load(feat_path(model_tag, store, vid, N), weights_only=False)


def merge_adapters(model, paths):
    """Merge a comma-separated chain of LoRA adapters into the model weights, in order (stage 24: TEMPLE-style
    DPO stages, each trained on top of the previous merged stage). Empty / None = no-op."""
    from peft import PeftModel
    for p in [x for x in (paths or "").split(",") if x]:
        model = PeftModel.from_pretrained(model, p).merge_and_unload()
    return model


def load_video(bench, vid, N, max_pix=MAX_PIX):
    with open(os.path.join(FRAMES, bench, f"{vid}.pkl"), "rb") as f:
        rec = pickle.load(f)
    imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in rec["frames"][N]]
    w, h = imgs[0].size
    sc = min(1.0, math.sqrt(max_pix / (w * h)))
    hb = max(FACTOR, int(h * sc // FACTOR) * FACTOR)
    wb = max(FACTOR, int(w * sc // FACTOR) * FACTOR)
    arr = np.stack([np.asarray(im.resize((wb, hb), Image.BICUBIC)) for im in imgs])
    fps = rec.get("fps") or 30.0
    return arr, sample_idx(rec["n_frames"], N), fps


def expand_cache(cache, B):
    """Deep-copy a (hybrid) cache and repeat it B times along batch. Handles both KV layers and
    linear-attention (conv/recurrent state) layers."""
    import copy
    c = copy.deepcopy(cache)
    for L in c.layers:
        if hasattr(L, "conv_states"):
            for k in list(L.conv_states):
                if L.conv_states[k] is not None:
                    L.conv_states[k] = L.conv_states[k].repeat_interleave(B, 0)
                if L.recurrent_states[k] is not None:
                    L.recurrent_states[k] = L.recurrent_states[k].repeat_interleave(B, 0)
        if getattr(L, "keys", None) is not None and torch.is_tensor(L.keys) and L.keys.numel() > 0:
            L.keys = L.keys.repeat_interleave(B, 0)
            L.values = L.values.repeat_interleave(B, 0)
    return c


class VTModel:
    def __init__(self, name=None, dtype=None, device=None, vision_on_gpu=True, llm_on_gpu=True):
        from transformers import AutoProcessor, AutoModelForImageTextToText
        name = name or MODEL_NAME
        dtype = dtype or DTYPE
        device = device or DEVICE
        self.name, self.dtype, self.device = name, dtype, device
        self.tag = name.split("/")[-1]
        self.proc = AutoProcessor.from_pretrained(name)
        self.tok = self.proc.tokenizer
        self.model = AutoModelForImageTextToText.from_pretrained(name, dtype=dtype, attn_implementation=ATTN)
        self.model.eval()
        if llm_on_gpu:
            self.model.model.language_model.to(device)
            self.model.lm_head.to(device)
        if vision_on_gpu:
            self.model.model.visual.to(device)
        cfg = self.model.config
        self.video_token_id = cfg.video_token_id
        self.n_layers = cfg.text_config.num_hidden_layers

    # ---------------- vision ----------------
    @torch.no_grad()
    def encode(self, arr, idx, fps):
        from transformers.video_utils import VideoMetadata
        md = VideoMetadata(total_num_frames=max(idx) + 1, fps=fps, frames_indices=list(idx))
        out = self.proc.video_processor(videos=[arr], video_metadata=[md], do_sample_frames=False,
                                        do_resize=False, return_tensors="pt")
        vis = self.model.model.visual
        vdev = next(vis.parameters()).device
        pv = out["pixel_values_videos"].to(vdev, self.dtype)
        grid = out["video_grid_thw"]
        feats = vis(pv, grid_thw=grid.to(vdev)).pooler_output
        T, H, W = grid[0].tolist()
        n = H * W // 4
        ts = self.proc._calculate_timestamps(list(idx), fps, 2)
        return {"feats": feats.view(T, n, -1).to("cpu", torch.float16), "grid": (T, H, W), "ts": ts}

    # ---------------- text ----------------
    def prompt_text(self, question, ts_list, n_per_slot):
        msgs = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": question}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        exp = "".join(f"<{t:.1f} seconds><|vision_start|>" + "<|video_pad|>" * n_per_slot + "<|vision_end|>" for t in ts_list)
        return text.replace("<|video_pad|>", exp, 1)

    def split_prefix(self, text):
        """Split prompt into (video prefix incl. outer <|vision_end|>, question suffix)."""
        k = text.rfind("<|vision_end|>") + len("<|vision_end|>")
        return text[:k], text[k:]

    def ids(self, s):
        return self.tok(s, add_special_tokens=False).input_ids

    def video_variant(self, enc, order=None, ts=None):
        """Features + timestamps for a slot order. order: list of slot indices (perm or subset).
        ts: timestamps to display for each position (default: original timestamps of the kept slots
        in increasing order, i.e. a reordered video keeps an increasing clock)."""
        T = enc["grid"][0]
        order = list(range(T)) if order is None else list(order)
        if ts is None:
            if sorted(order) == list(range(T)):
                ts = enc["ts"][:T]
            else:
                ts = [enc["ts"][i] for i in sorted(order)]
        feats = enc["feats"][order].reshape(-1, enc["feats"].shape[-1])
        return feats, ts, (len(order), enc["grid"][1], enc["grid"][2])

    def build(self, enc, question, order=None, ts=None, answer=None):
        feats, ts, grid = self.video_variant(enc, order, ts)
        n = grid[1] * grid[2] // 4
        text = self.prompt_text(question, ts, n)
        ids = self.ids(text)
        plen = len(ids)
        if answer is not None:
            ids = ids + self.ids(answer + "<|im_end|>\n")
        return {"input_ids": ids, "prompt_len": plen, "feats": feats, "grid": grid}

    def mm_kwargs(self, feats_list, grids, input_ids):
        from transformers.modeling_outputs import BaseModelOutputWithPooling
        feats = torch.cat([f for f in feats_list], 0).to(self.device, self.dtype)
        return dict(
            mm_encoder_outputs={"video": BaseModelOutputWithPooling(pooler_output=(feats,))},
            video_grid_thw=torch.tensor(grids, device=self.device),
            mm_token_type_ids=(input_ids == self.video_token_id).int() * 2,
        )

    # ---------------- scoring ----------------
    @torch.no_grad()
    def prefix_cache(self, enc, order=None, ts=None, question_for_template="Q"):
        feats, ts, grid = self.video_variant(enc, order, ts)
        n = grid[1] * grid[2] // 4
        prefix, _ = self.split_prefix(self.prompt_text(question_for_template, ts, n))
        pids = torch.tensor([self.ids(prefix)], device=self.device)
        kw = self.mm_kwargs([feats], [list(grid)], pids)
        out = self.model.model(input_ids=pids, use_cache=True, **kw)
        return out.past_key_values, self.model.model.rope_deltas.clone(), pids.shape[1], ts, n

    @torch.no_grad()
    def score_options(self, enc, questions, options_list, order=None, ts=None, max_batch=40):
        """options_list[i] = list of options for question i; each option is a str or a list of
        surface variants (scored by logsumexp over variants). Returns (scores, first_ids) where
        scores[i][j] = log p(option j | video, question i) and first_ids[i] = unconstrained argmax
        of the first answer token (to measure format validity)."""
        cache, rope_delta, P, ts, n = self.prefix_cache(enc, order, ts)
        # Each entry: (qi, seq_ids, [(oj, start_pos, target_ids), ...]).
        # If every variant of every option is a single token, one sequence per question suffices.
        flat = []
        for qi, (q, opts) in enumerate(zip(questions, options_list)):
            _, suffix = self.split_prefix(self.prompt_text(q, ts, n))
            sids = self.ids(suffix)
            var = [(oj, self.ids(v)) for oj, o in enumerate(opts) for v in ([o] if isinstance(o, str) else o)]
            if all(len(c) == 1 for _, c in var):
                flat.append((qi, sids, [(oj, len(sids) - 1, c) for oj, c in var]))
            else:
                for oj, c in var:
                    flat.append((qi, sids + c, [(oj, len(sids) - 1, c)]))
        raw = [[[] for _ in opts] for opts in options_list]
        first = [None] * len(questions)
        W = self.model.lm_head.weight
        for b0 in range(0, len(flat), max_batch):
            chunk = flat[b0:b0 + max_batch]
            B, L = len(chunk), max(len(x[1]) for x in chunk)
            inp = torch.zeros((B, L), dtype=torch.long, device=self.device)
            for b, x in enumerate(chunk):
                inp[b, :len(x[1])] = torch.tensor(x[1], device=self.device)
            c2 = expand_cache(cache, B)
            pos = torch.arange(P, P + L, device=self.device).view(1, 1, L).expand(3, B, L) + rope_delta.view(1, -1, 1)
            h = self.model.model(input_ids=inp, past_key_values=c2, position_ids=pos, use_cache=True).last_hidden_state
            # gather every needed (row, position) once -> single lm_head matmul
            rows, cols, meta = [], [], []
            for b, (qi, seq, tl) in enumerate(chunk):
                for oj, st, c in tl:
                    for t in range(len(c)):
                        rows.append(b); cols.append(st + t); meta.append((qi, oj, t, c[t], len(c)))
            hs = h[torch.tensor(rows, device=self.device), torch.tensor(cols, device=self.device)]
            lp = F.log_softmax((hs @ W.T).float(), -1)
            tg = torch.tensor([x[3] for x in meta], device=self.device)
            tok_lp = lp.gather(-1, tg[:, None])[:, 0].tolist()
            am = lp.argmax(-1).tolist()
            acc = {}
            for (qi, oj, t, _, cl), v, a in zip(meta, tok_lp, am):
                key = (qi, oj, id(meta) if False else None)
                acc.setdefault((qi, oj), [0.0, 0])
                acc[(qi, oj)][0] += v; acc[(qi, oj)][1] += 1
                if t == cl - 1:
                    raw[qi][oj].append(acc.pop((qi, oj))[0])
                if t == 0 and first[qi] is None:
                    first[qi] = a
            del c2, h, hs, lp
        scores = [[float(torch.logsumexp(torch.tensor(v), 0)) for v in r] for r in raw]
        return scores, first


class Capture:
    """Forward hooks on decoder layers: mean-pool hidden states at given per-row positions, then the
    caller averages over layers (VT-Contrast's r(U))."""
    def __init__(self, layers):
        self.pos, self.store, self.handles = None, [], []
        for L in layers:
            self.handles.append(L.register_forward_hook(self.hook))

    def hook(self, mod, inp, out):
        # Runs inside the gradient-checkpointed layer call: only keep a reference (no autograd ops),
        # so forward and recomputation save the same tensors. Pooling happens in take().
        if self.pos is None:
            return
        self.store.append(out[0] if isinstance(out, tuple) else out)

    def start(self, pos):
        self.pos, self.store = pos, []

    def take(self):
        idx = self.pos[..., None].expand(-1, -1, self.store[0].shape[-1])
        r = torch.stack([h.gather(1, idx).float().mean(1) for h in self.store], 0).mean(0)
        self.pos, self.store = None, []
        return r

    def remove(self):
        for h in self.handles:
            h.remove()


def last_slot_positions(ids, video_token_id, n):
    vpos = [i for i, t in enumerate(ids) if t == video_token_id]
    return vpos[-n:]
