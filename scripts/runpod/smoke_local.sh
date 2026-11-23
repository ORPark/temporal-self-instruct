#!/bin/bash
# Local end-to-end smoke test of the cloud pilot code path on a tiny subset:
# non-default model tag (Qwen3.5-0.8B), non-fp16 dtype (fp32 -> GradScaler off), no gradient checkpointing.
# usage: bash scripts/runpod/smoke_local.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
PYB=${PYB:-.venv/Scripts/python}
export VTC_MODEL=Qwen/Qwen3.5-0.8B VTC_DTYPE=fp32 PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1
O=outputs/_smoke08
mkdir -p $O
$PYB scripts/download.py "model:$VTC_MODEL"
ls data/frames/tempcompass | head -6 | sed 's/\.pkl$//' > $O/tc_list.txt
ls data/frames/nextqa | head -12 | sed 's/\.pkl$//' > $O/nq_list.txt
$PYB scripts/encode_feats.py tempcompass 8 --list $O/tc_list.txt
$PYB scripts/encode_feats.py nextqa 8 --list $O/nq_list.txt
$PYB scripts/eval_bench.py --out $O/eval_base --benches tempcompass --limit 3 --perturb orig,rev
$PYB scripts/gen_half_captions.py --out $O/tsi/half_captions.jsonl --max_new 12
$PYB scripts/train.py --out $O/train_tsi --steps 2 --accum 2 --gc 0 --lam 0 --tsi_lam 1.0 --tsi_frac 1.0 --tsi_path $O/tsi/half_captions.jsonl --log_every 1
$PYB scripts/train.py --out $O/train_vtc --steps 1 --accum 2 --gc 0 --lam 1.0 --neg_mode hard --M 4 --layers 21-24 --log_every 1
$PYB scripts/eval_bench.py --out $O/eval_tsi --benches tempcompass --limit 2 --perturb orig,rev --adapter $O/train_tsi/adapter
$PYB scripts/diag_reps.py --out $O/diag_tsi --adapter $O/train_tsi/adapter --store tempcompass --n 2 --layers 21-24
echo SMOKE08_OK
