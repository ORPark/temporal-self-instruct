#!/bin/bash
# Stage 19: Qwen3.5-9B on ONE cloud GPU session (everything the paper needs at 9B, no second trip).
#   1. the 9B model's own half captions of the TSI pool (same frames, prompt, greedy decoding as the 2B ones);
#      packaged first (results/half_captions_9b.jsonl): input of the local 2B run with 9B captions
#   2. base / lm / tsn (TSI) / cam (TSI+M) x seeds 1-3, current local recipe (150 steps x 8, --exclude_dev 1,
#      TSI without reversal), eval orig+rev and NExT-QA dev; seeds interleaved so a stop leaves balanced arms
#   3. held-out MotionBench dev + TVBench for base and every run
#   4. optional, same pod, later: V=tvr|tv2 adds the TSI-V arm on top of cam (only if the 2B judgment passes)
# Same protocol as the local 2B runs: 8 frames, H*W <= 360^2, option log-likelihood. Every stage writes
# logs/.done_<stage>, so a rerun resumes where it stopped (rerun with V=... to append the V arm).
#
# usage:  bash scripts/runpod/scale9b.sh            then later, if needed:  V=tvr bash scripts/runpod/scale9b.sh
# env:    VTC_MODEL (default Qwen/Qwen3.5-9B)  ARMS (default "lm tsn cam")  SEEDS (default "1 2 3")  HOLDOUT (1)
#         V (empty | tvr | tv2)  GC (default 1 below 40 GB of GPU memory, else 0)  DRY=1 prints commands only
#         AUTO_STOP=1: stop this pod when the script ends (success: at once; failure: after 20 min unless
#         logs/.hold exists), so an unattended GPU never idles; the /workspace volume is kept
set -euo pipefail
cd "$(dirname "$0")/../.."
export VTC_MODEL=${VTC_MODEL:-Qwen/Qwen3.5-9B} VTC_DTYPE=${VTC_DTYPE:-bf16} PY=python
export HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
export HF_HOME=${HF_HOME:-$(cd .. && pwd)/hf_cache}     # on the pod volume, so a stopped pod keeps the model
ARMS=${ARMS:-"lm tsn cam"}
SEEDS=${SEEDS:-"1 2 3"}
HOLDOUT=${HOLDOUT:-1}
V=${V:-}
W=${WORKERS:-$(nproc 2>/dev/null || echo 4)}
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 || echo 0)
GC=${GC:-$([ "${MEM:-0}" -lt 40000 ] && echo 1 || echo 0)}
MB=${MB:-32}
C="--steps 150 --accum 8 --lr 1e-4 --rank 16 --lam 0 --exclude_dev 1 --gc $GC"
TSN="--tsi_lam 1.0 --tsi_frac 0.5 --tsi_rev_prob 0"
CAM="$TSN --cam_lam 1.0"
mkdir -p logs outputs results
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a logs/scale9b.log; }
run(){ log "  \$ $*"; if [ "${DRY:-0}" != "1" ]; then "$@" 2>&1 | tee -a logs/scale9b_detail.log; fi; }
stage(){ if [ -f "logs/.done_$1" ]; then log "skip $1 (done)"; return 1; fi; log "START $1"; return 0; }
fin(){ [ "${DRY:-0}" = "1" ] || touch "logs/.done_$1"; log "DONE $1"; }
ev(){ run python scripts/eval_bench.py --perturb orig,rev --max_batch "$MB" --out "outputs/eval/$1" "${@:2}"; }
dv(){ run python scripts/eval_bench.py --benches nextqa_dev --perturb orig --max_batch "$MB" --out "outputs/eval/$1" "${@:2}"; }
ho(){ run python scripts/eval_bench.py --benches motionbench,tvbench --perturb orig --max_batch "$MB" --out "outputs/eval/$1" "${@:2}"; }
vs(){ run python scripts/eval_bench.py --benches vinoground --subs video --perturb orig,feat_segswap --max_batch "$MB" --out "outputs/eval/$1" "${@:2}"; }
ad(){ echo "--adapter outputs/train/$1/adapter"; }
on_exit(){
  rc=$?
  log "EXIT rc=$rc"
  [ "${AUTO_STOP:-0}" = "1" ] && [ "${DRY:-0}" != "1" ] || return 0
  if [ "$rc" != "0" ]; then log "FAILED: pod stops in 20 min unless logs/.hold exists"; sleep 1200; [ -f logs/.hold ] && { log "HOLD: not stopping"; return 0; }; fi
  log "AUTO_STOP: stopping pod ${RUNPOD_POD_ID:-?}"
  runpodctl pod stop "${RUNPOD_POD_ID}" >> logs/scale9b.log 2>&1 || runpodctl stop pod "${RUNPOD_POD_ID}" >> logs/scale9b.log 2>&1     || log "AUTO_STOP failed (runpodctl or RUNPOD_POD_ID missing)"
}
trap on_exit EXIT

log "model=$VTC_MODEL dtype=$VTC_DTYPE arms=[$ARMS] seeds=[$SEEDS] holdout=$HOLDOUT V=[$V] gpu_mem=${MEM}MiB gc=$GC max_batch=$MB"

# 0. environment (inside the AUTO_STOP trap, so a failed install does not leave the GPU idling)
if stage setup; then run bash scripts/runpod/setup.sh; fin setup; fi

# 1. NExT-QA first: frames -> 9B features -> 9B half captions
if stage data_nextqa; then
  run python scripts/download.py "model:$VTC_MODEL" nextqa
  run env VTC_MAXPIX=129600 python scripts/extract_frames.py data/raw/llava_video/0_30_s_nextqa/0_30_s_nextqa_videos_1.tar.gz data/frames/nextqa 8 --workers "$W"
  run rm -f data/raw/llava_video/0_30_s_nextqa/0_30_s_nextqa_videos_1.tar.gz
  fin data_nextqa
fi
if stage feats_nextqa; then run python scripts/encode_feats.py nextqa 8; fin feats_nextqa; fi
if stage tsi_caps; then
  run python scripts/gen_half_captions.py --out outputs/tsi/half_captions.jsonl
  run cp outputs/tsi/half_captions.jsonl results/half_captions_9b.jsonl
  fin tsi_caps
  log "CAPTIONS_READY results/half_captions_9b.jsonl"
fi

# 2. benchmarks + camera-motion clips (arm M), all encoded by the 9B vision tower
if stage data_bench; then
  run python scripts/download.py tempcompass vinoground vinoground_concat tomato_meta
  run python scripts/extract_frames.py data/raw/tempcompass/tempcompass_videos.zip data/frames/tempcompass 8 --workers "$W"
  run python scripts/extract_frames.py data/raw/vinoground/vinoground_videos.zip data/frames/vinoground 8 --workers "$W"
  run python scripts/extract_frames.py data/raw/vinoground/vinoground_videos_concated.zip data/frames/vinoground_concat 8 --workers "$W"
  for n in 1 2 3; do
    run python scripts/download.py "tomato_part$n"
    run env VTC_IDMODE=relpath python scripts/extract_frames.py "data/raw/tomato/part_00$n.zip" data/frames/tomato 8 --workers "$W"
    run rm -f "data/raw/tomato/part_00$n.zip"
  done
  run rm -f data/raw/tempcompass/tempcompass_videos.zip data/raw/vinoground/*.zip
  fin data_bench
fi
if stage feats_bench; then
  for s in tempcompass vinoground vinoground_concat tomato; do run python scripts/encode_feats.py "$s" 8; done
  fin feats_bench
fi
if [[ " $ARMS " == *" cam "* ]] && stage cam_data; then run python scripts/make_cam_motion.py; fin cam_data; fi

# 3. base model
if stage eval_base; then ev base; fin eval_base; fi
if stage dev_base; then dv base_dev; fin dev_base; fi

# 4. training arms, seeds interleaved
for s in $SEEDS; do
  for arm in $ARMS; do
    case $arm in lm) X="" ;; tsn) X="$TSN" ;; cam) X="$CAM" ;; *) log "unknown arm $arm"; exit 1 ;; esac
    r="${arm}_s$s"
    if stage "train_$r"; then run python scripts/train.py --out "outputs/train/$r" --seed "$s" $C $X; fin "train_$r"; fi
    if stage "eval_$r"; then ev "$r" $(ad "$r"); fin "eval_$r"; fi
    if stage "dev_$r"; then dv "${r}_dev" $(ad "$r"); fin "dev_$r"; fi
  done
done
TAG=$(echo "$VTC_MODEL" | tr '/' '_')
RUNS=$(for s in $SEEDS; do for a in $ARMS; do echo "${a}_s$s"; done; done)
pack(){
  run tar czf "results/scale9b_${TAG}.tgz" outputs/eval outputs/tsi \
    $(for r in $RUNS $EXTRA; do echo "outputs/train/$r/log.jsonl outputs/train/$r/args.json"; done) logs/scale9b.log
  run tar czf "results/scale9b_${TAG}_adapters.tgz" $(for r in $RUNS $EXTRA; do echo "outputs/train/$r/adapter"; done)
  log "PACKAGED results/scale9b_${TAG}.tgz results/scale9b_${TAG}_adapters.tgz"
}
EXTRA=""
pack

# 5. held-out benchmarks (never used for method design)
if [ "$HOLDOUT" = "1" ]; then
  if stage data_ho; then
    run python scripts/download.py motionbench_dev tvbench
    run python scripts/extract_motionbench.py --budgets 8 --workers "$W"
    run python scripts/extract_tvbench.py --budgets 8 --workers "$W"
    fin data_ho
  fi
  if stage feats_ho; then for s in motionbench tvbench; do run python scripts/encode_feats.py "$s" 8; done; fin feats_ho; fi
  if stage ho_base; then ho base_ho; fin ho_base; fi
  for r in $RUNS; do if stage "ho_$r"; then ho "${r}_ho" $(ad "$r"); fin "ho_$r"; fi; done
  pack
fi

# 6. optional TSI-V arm on top of cam (V=tvr: layout-randomized, V=tv2: eval-layout), with its V1 baseline vseg_cam
if [ -n "$V" ]; then
  case $V in tvr) VF=rand ;; tv2) VF=evalfmt ;; *) log "unknown V $V"; exit 1 ;; esac
  if stage v_feats; then run python scripts/make_v2_feats.py; run python scripts/vino_segment_variants.py 8; fin v_feats; fi
  EXTRA=""
  for s in $SEEDS; do
    if stage "vseg_cam_s$s"; then vs "cam_s${s}_vseg" $(ad "cam_s$s"); fin "vseg_cam_s$s"; fi
    r="${V}_s$s"; EXTRA="$EXTRA $r"
    if stage "train_$r"; then run python scripts/train.py --out "outputs/train/$r" --seed "$s" $C $CAM --v_lam 1.0 --v_frac 0.5 --v_rev_prob 0.5 --v_fmt "$VF"; fin "train_$r"; fi
    if stage "eval_$r"; then ev "$r" $(ad "$r"); fin "eval_$r"; fi
    if stage "dev_$r"; then dv "${r}_dev" $(ad "$r"); fin "dev_$r"; fi
    if stage "vseg_$r"; then vs "${r}_vseg" $(ad "$r"); fin "vseg_$r"; fi
    if [ "$HOLDOUT" = "1" ] && stage "ho_$r"; then ho "${r}_ho" $(ad "$r"); fin "ho_$r"; fi
  done
  pack
fi
log "ALL_DONE"
