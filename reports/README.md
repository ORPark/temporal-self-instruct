# reports: 판정 결과 파일

`outputs/`는 용량과 라이선스 때문에 git에 올리지 않는다. 그중 **집계된 판정·요약 JSON만** 여기에 복사해 둔다. 문항 원문, 영상 특징, 모델 가중치는 들어 있지 않다.

- 수치를 읽는 법(판정 기준, 지표 정의)은 [../docs/guide/04_metrics.md](../docs/guide/04_metrics.md)에 있다.
- 결과 해석은 [../docs/guide/06_experiments.md](../docs/guide/06_experiments.md)와 [../docs/01_log.md](../docs/01_log.md)에 있다.
- 갱신 방법: 판정을 새로 돌리면 `outputs/` 쪽 파일을 다시 복사한다. 원본 경로는 아래와 같다.

| 폴더 | 원본 | 만드는 스크립트 | 내용 |
|---|---|---|---|
| `judge/` | `outputs/judge/` | `scripts/judge_seeds.py`, `judge_v.py`, `judge_heldout.py`, `judge_st1.py` 등 | 단계별 사전 등록 판정. 파일 이름이 단계를 뜻한다. 예: `stage18_tvr.json`은 tvr − cam의 macro, moved hit, 짝수 유지, dev. `stage18_tvr_v.json`은 V1. `stage19_*`는 9B와 H19c |
| `judge/v3/` | `outputs/judge/v3/` | `run_v3.sh` | σ 규칙 v2·v3 사후 민감도 비교. 요약은 `summary.txt` |
| `segknow/` | `outputs/segknow/` | `scripts/segment_knowing.py analyze`, `segment_knowing_posthoc.py` | 22단계 구간 knowing 대 using(`summary.json`), 우연 수준을 맞춘 사후 지표(`posthoc.json`) |
| `knowing/` | `outputs/knowing/` | `scripts/knowing_analyze.py` | 20단계 probe 대 출력(`summary_*.json`), run별 τ̂ 프로파일과 L_src(`*_profile.json`, 9b_*는 9B) |

마지막 갱신: 2026-12-06 (18b·18c 판정, 22단계 결과까지)
