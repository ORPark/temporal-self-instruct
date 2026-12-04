#!/bin/bash
# Stage 20 on 9B (user go 2026-12-04): knowing probe (scripts/knowing_tai.py probe) for base, lm_s1, tsn_s1 on the
# same pod right after scale9b.sh finishes (waits for ALL_DONE; aborts if scale9b.sh ends without it).
# Output: outputs/knowing/<run>/probe.npz (pulled and analysed locally), log logs/knowing9b.log -> KNOWING_DONE.
cd "$(dirname "$0")/../.."
export VTC_MODEL=Qwen/Qwen3.5-9B VTC_DTYPE=bf16 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
export HF_HOME=${HF_HOME:-$(cd .. && pwd)/hf_cache}
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a logs/knowing9b.log; }
log "waiting for ALL_DONE in logs/scale9b.log"
until grep -q "ALL_DONE" logs/scale9b.log; do
  if ! pgrep -f "scripts/runpod/scale9b.sh" > /dev/null; then
    grep -q "ALL_DONE" logs/scale9b.log || { log "ABORT: scale9b.sh ended without ALL_DONE"; exit 1; }
  fi
  sleep 60
done
for r in base lm_s1 tsn_s1; do
  ad=""; [ "$r" != "base" ] && ad="--adapter outputs/train/$r/adapter"
  log "START know_$r"
  if python scripts/knowing_tai.py probe --name "$r" --max_batch 32 $ad >> logs/knowing9b_detail.log 2>&1; then
    log "DONE know_$r"
  else
    log "FAILED know_$r"; exit 1
  fi
done
log "KNOWING_DONE"
