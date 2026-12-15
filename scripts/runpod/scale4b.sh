#!/bin/bash
# Stage 36: Qwen3.5-4B on ONE cloud GPU session, the full main-table row (no second trip).
#   0. setup; NExT-QA frames -> 4B features -> the 4B model's own half captions (TSI input)
#   1. benchmarks + camera-motion clips; base eval (orig+rev) and NExT-QA dev
#   2. lm (LM-only) / tsn (TSI) / cam (TSI+M) / vtc (VT-Contrast) x seeds 1-3, seeds interleaved so a stop
#      leaves balanced arms; same recipe as the local 0.8B/2B and the 9B pod runs (150 steps x 8, --exclude_dev 1,
#      TSI without reversal). VT-Contrast as 0.8B/2B (lam 1, M 4, hard negatives, tau 0.1) on decoder layers
#      29-32 = the last four of 32 (0.8B/2B: 21-24 = last four of 24), gradient checkpointing on (exact).
#   3. TAI baseline on the base model: probe -> profile (L_src, tau_hat; knowing_analyze.py) -> TAI beta 0.7 on the
#      benchmarks and NExT-QA dev; TAI_CURVE=1 (default) adds beta 0.15 / 0.3 (stage-28 strength curve)
#   4. held-out MotionBench dev + TVBench for base, every run and TAI. Frames are NOT downloaded here (the 9B pod's
#      TVBench download stalled): the local 8-frame pickles arrive as /workspace/ho_frames8.tgz plus the marker
#      /workspace/ho_frames8.ok (scripts/runpod/pack_ho_frames8.py, uploaded while stages 0-3 run)
# Protocol as everywhere: 8 frames, H*W <= 360^2, option log-likelihood. Every stage writes logs/.done_<stage>, so
# a rerun resumes where it stopped.
#
# usage:  bash scripts/runpod/scale4b.sh
# env:    VTC_MODEL (default Qwen/Qwen3.5-4B)  ARMS (default "lm tsn cam vtc")  SEEDS ("1 2 3")  HOLDOUT (1)
#         TAI (1)  TAI_CURVE (1)  GC (1 below 40 GB of GPU memory, else 0)  MB (eval batch: 16 below 40 GB, else 32)
#         HO_WAIT_MIN (60: minutes to wait for the held-out upload before failing)  DRY=1 prints commands only
#         AUTO_STOP=1: stop this pod when the script ends (failure: after 20 min unless logs/.hold exists)
set -euo pipefail
cd "$(dirname "$0")/../.."
export VTC_MODEL=${VTC_MODEL:-Qwen/Qwen3.5-4B} VTC_DTYPE=${VTC_DTYPE:-bf16} PY=python
export HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
export HF_HOME=${HF_HOME:-$(cd .. && pwd)/hf_cache}     # on the pod volume, so a stopped pod keeps the model
ARMS=${ARMS:-"lm tsn cam vtc"}
SEEDS=${SEEDS:-"1 2 3"}
HOLDOUT=${HOLDOUT:-1}
TAI=${TAI:-1}
TAI_CURVE=${TAI_CURVE:-1}
HO_WAIT_MIN=${HO_WAIT_MIN:-60}
W=${WORKERS:-$(nproc 2>/dev/null || echo 4)}
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 || echo 0)
GC=${GC:-$([ "${MEM:-0}" -lt 40000 ] && echo 1 || echo 0)}
MB=${MB:-$([ "${MEM:-0}" -lt 40000 ] && echo 16 || echo 32)}
C="--steps 150 --accum 8 --lr 1e-4 --rank 16 --lam 0 --exclude_dev 1 --gc $GC"
TSN="--tsi_lam 1.0 --tsi_frac 0.5 --tsi_rev_prob 0"
CAM="$TSN --cam_lam 1.0"
VTC="--lam 1.0 --neg_mode hard --M 4 --tau 0.1 --layers 29-32 --gc 1"
LOG=logs/scale4b.log
mkdir -p logs outputs results
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
run(){ log "  \$ $*"; if [ "${DRY:-0}" != "1" ]; then "$@" 2>&1 | tee -a logs/scale4b_detail.log; fi; }
stage(){ if [ -f "logs/.done_$1" ]; then log "skip $1 (done)"; return 1; fi; log "START $1"; return 0; }
fin(){ [ "${DRY:-0}" = "1" ] || touch "logs/.done_$1"; log "DONE $1"; }
ev(){ run python scripts/eval_bench.py --perturb orig,rev --max_batch "$MB" --out "outputs/eval/$1" "${@:2}"; }
dv(){ run python scripts/eval_bench.py --benches nextqa_dev --perturb orig --max_batch "$MB" --out "outputs/eval/$1" "${@:2}"; }
ho(){ run python scripts/eval_bench.py --benches motionbench,tvbench --perturb orig --max_batch "$MB" --out "outputs/eval/$1" "${@:2}"; }
tai(){ run python scripts/knowing_tai.py tai --profile outputs/knowing/base/profile.json --max_batch "$MB" "$@"; }
ad(){ echo "--adapter outputs/train/$1/adapter"; }
on_exit(){
  rc=$?
  log "EXIT rc=$rc"
  [ "${AUTO_STOP:-0}" = "1" ] && [ "${DRY:-0}" != "1" ] || return 0
  if [ "$rc" != "0" ]; then log "FAILED: pod stops in 20 min unless logs/.hold exists"; sleep 1200; [ -f logs/.hold ] && { log "HOLD: not stopping"; return 0; }; fi
  log "AUTO_STOP: stopping pod ${RUNPOD_POD_ID:-?}"
  runpodctl pod stop "${RUNPOD_POD_ID}" >> "$LOG" 2>&1 || runpodctl stop pod "${RUNPOD_POD_ID}" >> "$LOG" 2>&1 || log "AUTO_STOP failed (runpodctl or RUNPOD_POD_ID missing)"
}
trap on_exit EXIT

log "model=$VTC_MODEL dtype=$VTC_DTYPE arms=[$ARMS] seeds=[$SEEDS] holdout=$HOLDOUT tai=$TAI curve=$TAI_CURVE gpu_mem=${MEM}MiB gc=$GC max_batch=$MB"

# 0. environment and NExT-QA (frames -> 4B features -> 4B half captions)
if stage setup; then run bash scripts/runpod/setup.sh; fin setup; fi
if stage data_nextqa; then
  run python scripts/download.py "model:$VTC_MODEL" nextqa
  run env VTC_MAXPIX=129600 python scripts/extract_frames.py data/raw/llava_video/0_30_s_nextqa/0_30_s_nextqa_videos_1.tar.gz data/frames/nextqa 8 --workers "$W"
  run rm -f data/raw/llava_video/0_30_s_nextqa/0_30_s_nextqa_videos_1.tar.gz
  fin data_nextqa
fi
if stage feats_nextqa; then run python scripts/encode_feats.py nextqa 8; fin feats_nextqa; fi
if stage tsi_caps; then
  run python scripts/gen_half_captions.py --out outputs/tsi/half_captions.jsonl
  run cp outputs/tsi/half_captions.jsonl results/half_captions_4b.jsonl
  fin tsi_caps
  log "CAPTIONS_READY results/half_captions_4b.jsonl"
fi

# 1. benchmarks + camera-motion clips (arm M), all encoded by the 4B vision tower; base model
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
if stage eval_base; then ev base; fin eval_base; fi
if stage dev_base; then dv base_dev; fin dev_base; fi

# 2. training arms, seeds interleaved
for s in $SEEDS; do
  for arm in $ARMS; do
    case $arm in lm) X="" ;; tsn) X="$TSN" ;; cam) X="$CAM" ;; vtc) X="$VTC" ;; *) log "unknown arm $arm"; exit 1 ;; esac
    r="${arm}_s$s"
    if stage "train_$r"; then run python scripts/train.py --out "outputs/train/$r" --seed "$s" $C $X; fin "train_$r"; fi
    if stage "eval_$r"; then ev "$r" $(ad "$r"); fin "eval_$r"; fi
    if stage "dev_$r"; then dv "${r}_dev" $(ad "$r"); fin "dev_$r"; fi
  done
done
TAG=$(echo "$VTC_MODEL" | tr '/' '_')
RUNS=$(for s in $SEEDS; do for a in $ARMS; do echo "${a}_s$s"; done; done)
pack(){
  run tar czf "results/scale4b_${TAG}.tgz" outputs/eval outputs/tsi $( [ -d outputs/knowing/base ] && echo outputs/knowing/base/profile.json ) \
    $(for r in $RUNS; do echo "outputs/train/$r/log.jsonl outputs/train/$r/args.json"; done) "$LOG"
  run tar czf "results/scale4b_${TAG}_adapters.tgz" $(for r in $RUNS; do echo "outputs/train/$r/adapter"; done)
  log "PACKAGED results/scale4b_${TAG}.tgz results/scale4b_${TAG}_adapters.tgz"
}
pack

# 3. TAI (inference-time baseline) on the base model with its own profile
if [ "$TAI" = "1" ]; then
  if stage tai_probe; then run python scripts/knowing_tai.py probe --name base --max_batch "$MB"; fin tai_probe; fi
  if stage tai_profile; then
    run python scripts/knowing_analyze.py --runs base --ref base --layers 1 --out outputs/knowing/summary_4b.json
    fin tai_profile
  fi
  if stage tai_main; then tai --name base_tai_b0.7 --beta 0.7; fin tai_main; fi
  if stage tai_dev; then tai --name base_tai_b0.7_dev --beta 0.7 --benches nextqa_dev; fin tai_dev; fi
  if [ "$TAI_CURVE" = "1" ]; then
    for b in 0.15 0.3; do if stage "tai_main_b$b"; then tai --name "base_tai_b$b" --beta "$b"; fin "tai_main_b$b"; fi; done
  fi
  pack
fi

# 4. held-out benchmarks (never used for method design); frames come from the local upload
if [ "$HOLDOUT" = "1" ]; then
  if stage data_ho; then
    waited=0
    until [ -f ../ho_frames8.ok ]; do
      [ "${DRY:-0}" = "1" ] && break
      [ "$waited" -ge "$HO_WAIT_MIN" ] && { log "HO_UPLOAD_MISSING after $HO_WAIT_MIN min"; exit 3; }
      log "WAITING_HO_UPLOAD (../ho_frames8.ok)"; sleep 60; waited=$((waited + 1))
    done
    run tar xzf ../ho_frames8.tgz -C data
    run python -c "import os; n = {d: len(os.listdir('data/frames/' + d)) for d in ('motionbench', 'tvbench')}; print(n); assert n['motionbench'] >= 4017 and n['tvbench'] == 2205, n"
    fin data_ho
  fi
  if stage feats_ho; then for s in motionbench tvbench; do run python scripts/encode_feats.py "$s" 8; done; fin feats_ho; fi
  if stage ho_base; then ho base_ho; fin ho_base; fi
  for r in $RUNS; do if stage "ho_$r"; then ho "${r}_ho" $(ad "$r"); fin "ho_$r"; fi; done
  if [ "$TAI" = "1" ] && stage ho_tai; then tai --name base_tai_b0.7_ho --beta 0.7 --benches motionbench,tvbench; fin ho_tai; fi
  pack
fi
log "ALL_DONE"
