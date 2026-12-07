"""Stage 28: prints the extra train.py arguments of the TSI version that stage 27 selected ("--tsi_wordings 1" if
H27 passed by the literal rule, nothing otherwise). If the judgment is missing, prints an invalid flag so that the
training job stops instead of silently using one version. No newline: Git Bash keeps a trailing CR in $(...)."""
import json, os, sys
p = "outputs/judge/stage27_tsw.json"
if not os.path.exists(p):
    sys.stdout.write("--stage27_judgment_missing")
elif json.load(open(p, encoding="utf-8"))["criteria"]["pass"]:
    sys.stdout.write("--tsi_wordings 1")
