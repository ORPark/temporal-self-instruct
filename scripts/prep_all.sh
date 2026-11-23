#!/bin/bash
# Sequential: download -> extract frames (from archive, in memory) -> delete archive. Keeps peak disk low.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python}
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONIOENCODING=utf-8
for n in 1 2 3; do
  [ -f data/raw/tomato/part_00$n.zip ] || $PY scripts/download.py tomato_part$n
  VTC_IDMODE=relpath $PY scripts/extract_frames.py data/raw/tomato/part_00$n.zip data/frames/tomato 8,16 | tail -3
  rm -f data/raw/tomato/part_00$n.zip; rm -rf data/raw/tomato/.cache/huggingface/download/part_00$n*
  echo "TOMATO part $n done"; df -h /c | tail -1
done
$PY scripts/download.py vinoground_concat
$PY scripts/extract_frames.py data/raw/vinoground/vinoground_videos_concated.zip data/frames/vinoground_concat 8,16 | tail -3
rm -f data/raw/vinoground/vinoground_videos_concated.zip
echo "VINO concat done"
VTC_MAXPIX=129600 $PY scripts/extract_frames.py data/raw/llava_video/0_30_s_nextqa/0_30_s_nextqa_videos_1.tar.gz data/frames/nextqa 8,16 | tail -3
echo "NEXTQA done"; df -h /c | tail -1
echo ALLDONE
