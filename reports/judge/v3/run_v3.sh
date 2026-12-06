#!/bin/bash
# post hoc sigma v2 vs v3 sensitivity for the main 2B comparisons
cd "$(dirname "$0")/../../.."
P=.venv/Scripts/python.exe
run(){ name=$1; shift; for v in v2 v3; do echo "=== $name [$v]"; $P scripts/judge_seeds.py "$@" --sigma outputs/sigma/rules_$v.jsonl --out outputs/judge/v3/${name}_$v.json 2>&1 | grep -E "^macro|^moved_odd_all|^moved_motion|^moved_event|^sigma_odd_all|^even_stay"; done; }
run tsi_vs_lm --pair tsn_s1:lm --pair tsn_s2:lm_s2
run tsi_vs_base --pair tsn_s1:base
run tai_vs_base --pair base_tai_b0.7:base
run tsi_vs_tai --pair tsn_s1:base_tai_b0.7
run tsitai_vs_tsi --pair tsn_s1_tai_b0.7:tsn_s1
run m_vs_tsi --pair cam_s1:tsn_s1 --pair cam_s2:tsn_s2 --pair cam_s3:tsn_s3
run h19c --pair tsn9c_s1:tsn_s1 --pair tsn9c_s2:tsn_s2 --pair tsn9c_s3:tsn_s3
run tsinv_vs_tsi --pair tsinv_s1:tsn_s1
echo V3_DONE
