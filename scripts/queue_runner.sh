#!/bin/bash
# Sequential GPU job queue. Each line of jobs/queue.txt: "<name> <command...>".
# Lines are consumed from the top; append new jobs at any time. A line "STOP" ends the runner.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1
touch jobs/queue.txt
while true; do
  line=$(head -n 1 jobs/queue.txt)
  if [ -z "$line" ]; then sleep 20; continue; fi
  sed -i '1d' jobs/queue.txt
  [ "$line" = "STOP" ] && { echo "$(date +%H:%M) STOP" >> logs/queue.log; exit 0; }
  name=${line%% *}; cmd=${line#* }
  echo "$(date +%H:%M) START $name" >> logs/queue.log
  bash -c "$cmd" > logs/job_$name.log 2>&1
  rc=$?  # capture before any other command: "$(date ...)" inside the echo would reset $? to 0
  echo "$(date +%H:%M) DONE $name rc=$rc" >> logs/queue.log
done
