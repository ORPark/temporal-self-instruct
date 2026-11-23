#!/bin/bash
# Scale pilot on one cloud GPU: does the 2B finding (knowing != using; TSI raises time use) hold at 9B?
# Same protocol as the local 2B runs: 8 frames, H*W <= 360^2, option log-likelihood, identical data order and
# training budget (150 steps x 8). Every stage writes logs/.done_<stage>, so a rerun resumes where it stopped.
#
# usage:  bash scripts/runpod/pilot.sh
# env:    VTC_MODEL (default Qwen/Qwen3.5-9B)   ARMS (default "lm tsi vtc_l1")   LAYERS (VT-Contrast layers, default 25-28)
#         DRY=1 prints the commands without running them
set -euo pipefail
cd "$(dirname "$0")/../.."
export VTC_MODEL=${VTC_MODEL:-Qwen/Qwen3.5-9B} VTC_DTYPE=${VTC_DTYPE:-bf16} PY=python
export HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
LAYERS=${LAYERS:-25-28}
ARMS=${ARMS:-"lm tsi vtc_l1"}
W=${WORKERS:-$(nproc)}
C="--steps 150 --accum 8 --lr 1e-4 --rank 16 --seed 1234 --gc 0"
mkdir -p logs outputs
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a logs/pilot.log; }
run(){ log "  \$ $*"; if [ "${DRY:-0}" != "1" ]; then "$@" 2>&1 | tee -a logs/pilot_detail.log; fi; }
stage(){ if [ -f "logs/.done_$1" ]; then log "skip $1 (done)"; return 1; fi; log "START $1"; return 0; }
fin(){ [ "${DRY:-0}" = "1" ] || touch "logs/.done_$1"; log "DONE $1"; }

log "model=$VTC_MODEL dtype=$VTC_DTYPE arms=[$ARMS] layers=$LAYERS workers=$W"

# 1. data: download -> decode frames straight from the archives -> delete archives
if stage data; then
  run python scripts/download.py "model:$VTC_MODEL" tempcompass vinoground vinoground_concat tomato_meta nextqa
  run python scripts/extract_frames.py data/raw/tempcompass/tempcompass_videos.zip data/frames/tempcompass 8,16 --workers "$W"
  run python scripts/extract_frames.py data/raw/vinoground/vinoground_videos.zip data/frames/vinoground 8,16 --workers "$W"
  run python scripts/extract_frames.py data/raw/vinoground/vinoground_videos_concated.zip data/frames/vinoground_concat 8,16 --workers "$W"
  for n in 1 2 3; do
    run python scripts/download.py "tomato_part$n"
    run env VTC_IDMODE=relpath python scripts/extract_frames.py "data/raw/tomato/part_00$n.zip" data/frames/tomato 8,16 --workers "$W"
    run rm -f "data/raw/tomato/part_00$n.zip"
  done
  run env VTC_MAXPIX=129600 python scripts/extract_frames.py data/raw/llava_video/0_30_s_nextqa/0_30_s_nextqa_videos_1.tar.gz data/frames/nextqa 8,16 --workers "$W"
  run rm -f data/raw/llava_video/0_30_s_nextqa/0_30_s_nextqa_videos_1.tar.gz data/raw/tempcompass/tempcompass_videos.zip data/raw/vinoground/*.zip
  fin data
fi

# 2. frozen vision features of THIS model (per temporal slot)
if stage feats; then
  for s in tempcompass vinoground vinoground_concat tomato nextqa; do run python scripts/encode_feats.py "$s" 8; done
  fin feats
fi

ev(){ run python scripts/eval_bench.py --perturb orig,rev --max_batch 64 --out "outputs/eval/$1" "${@:2}"; }

# 3. base model
if stage eval_base; then ev base; fin eval_base; fi
if stage dev_base; then run python scripts/eval_bench.py --out outputs/eval/base_dev --benches nextqa_dev --perturb orig --max_batch 64; fin dev_base; fi

# 4. TSI half captions, written by this same model
if [[ " $ARMS " == *" tsi"* ]] && stage tsi_caps; then
  run python scripts/gen_half_captions.py --out outputs/tsi/half_captions.jsonl; fin tsi_caps
fi

# 5. training arms (identical budget), each followed by eval and NExT-QA dev
for arm in $ARMS; do
  case $arm in
    lm)        X="--lam 0" ;;
    tsi)       X="--lam 0 --tsi_lam 1.0 --tsi_frac 0.5" ;;
    tsi_norev) X="--lam 0 --tsi_lam 1.0 --tsi_frac 0.5 --tsi_rev_prob 0" ;;
    swap)      X="--lam 0 --swap_lam 1.0 --swap_frac 0.5" ;;
    vtc_l1)    X="--lam 1.0 --neg_mode hard --M 4 --tau 0.1 --layers $LAYERS" ;;
    vtc)       X="--lam 0.1 --neg_mode hard --M 4 --tau 0.1 --layers $LAYERS" ;;
    *) log "unknown arm $arm"; exit 1 ;;
  esac
  if stage "train_$arm"; then run python scripts/train.py --out "outputs/train/$arm" $C $X; fin "train_$arm"; fi
  if stage "eval_$arm"; then ev "$arm" --adapter "outputs/train/$arm/adapter"; fin "eval_$arm"; fi
  if stage "dev_$arm"; then run python scripts/eval_bench.py --out "outputs/eval/${arm}_dev" --benches nextqa_dev --perturb orig --max_batch 64 --adapter "outputs/train/$arm/adapter"; fin "dev_$arm"; fi
done

# 6. representation diagnostic at the VT-Contrast layers (knowing), for base and every arm
if stage diag; then
  run python scripts/diag_reps.py --out outputs/diag/base --store tempcompass --n 60 --layers "$LAYERS"
  for arm in $ARMS; do run python scripts/diag_reps.py --out "outputs/diag/$arm" --adapter "outputs/train/$arm/adapter" --store tempcompass --n 60 --layers "$LAYERS"; done
  fin diag
fi

# 7. summary + package (small text outputs only; adapters stay on the pod unless copied separately)
if stage report; then
  run python src/vtc/sigma_rules.py outputs/sigma/rules.jsonl
  run python src/vtc/sigma_rules.py outputs/sigma/rules_2opt.jsonl two_opt
  run python scripts/report.py base=outputs/eval/base $(for a in $ARMS; do echo "$a=outputs/eval/$a"; done) --rules orig,tcd:rev:1.0 --extra 1
  fin report
fi
TAG=$(echo "$VTC_MODEL" | tr '/' '_')
run tar czf "pilot_results_${TAG}.tgz" outputs/eval outputs/diag outputs/tsi outputs/sigma $(for a in $ARMS; do echo "outputs/train/$a/log.jsonl outputs/train/$a/args.json"; done) logs/pilot.log
log "PACKAGED pilot_results_${TAG}.tgz"
