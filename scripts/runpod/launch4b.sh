#!/bin/bash
# Local side of stage 36 (run from the repo root in Git Bash, after the pod is up and its SSH address is known).
#   1. code bundle = git archive HEAD (LF) + outputs/sigma/rules_v2.jsonl (not in git; the TAI probe reads it)
#   2. upload, unpack to /workspace/vtc, start scale4b.sh detached (setsid nohup; never pkill -f inside an ssh
#      command: it kills its own shell)
#   3. upload the held-out frames (data/_upload/ho_frames8.tgz, scripts/runpod/pack_ho_frames8.py) while the pod
#      trains, check the md5 on the pod, then write /workspace/ho_frames8.ok (scale4b.sh waits for it)
# usage: bash scripts/runpod/launch4b.sh <ip> <port>        env: WORKERS (frame-extraction workers, default 8: the
#        A40 pod of 12-15 has 9 vCPUs), AUTO_STOP (default 0; in-pod runpodctl was
#        unauthorized on the 9B pod, so the pod is stopped from here through the Runpod tools after ALL_DONE)
set -euo pipefail
IP=$1; PORT=$2
KEY=~/.ssh/runpod_ed25519
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=accept-new root@$IP"
SCP="scp -P $PORT -i $KEY -o StrictHostKeyChecking=accept-new"
UP=data/_upload
mkdir -p "$UP"
git -c core.autocrlf=false archive -o "$UP/vtc_code.tar" HEAD
tar --append --owner=0 --group=0 -f "$UP/vtc_code.tar" outputs/sigma/rules_v2.jsonl
gzip -f "$UP/vtc_code.tar"
$SCP "$UP/vtc_code.tar.gz" "root@$IP:/workspace/"
$SSH "mkdir -p /workspace/vtc && tar xzf /workspace/vtc_code.tar.gz --no-same-owner -C /workspace/vtc && touch /workspace/.started && ls /workspace/vtc/outputs/sigma"
# separate call: a trailing '&' would background the whole && chain above, unpacking included
$SSH "cd /workspace/vtc && (WORKERS=${WORKERS:-8} AUTO_STOP=${AUTO_STOP:-0} setsid nohup bash scripts/runpod/scale4b.sh > /workspace/scale4b.out 2>&1 < /dev/null &); \
      sleep 10; tail -3 /workspace/vtc/logs/scale4b.log"
echo "scale4b.sh started; uploading held-out frames ($(du -h "$UP/ho_frames8.tgz" | cut -f1))"
$SCP "$UP/ho_frames8.tgz" "root@$IP:/workspace/"
MD5=$(cut -d' ' -f1 "$UP/ho_frames8.tgz.md5")
$SSH "cd /workspace && echo '$MD5  ho_frames8.tgz' | md5sum -c - && touch ho_frames8.ok && ls -la ho_frames8.ok"
echo "HO_UPLOAD_OK"
