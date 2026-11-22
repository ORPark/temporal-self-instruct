# Study-VT_Contrast

*The Shape of Time: Video-Token Contrast for Temporal Understanding in VideoLMs* (Shi et al., EMNLP 2026, arXiv 2609.04110)를 GTX 1060 6GB 한 장에서 재현하고, 선행연구가 놓친 지점을 가설로 세워 검증하면서 성능을 올리는 프로젝트.

- 계획·가설·판정 기준 (결과 보기 전에 작성): [docs/00_plan.md](docs/00_plan.md)
- 실험 로그 (시간순, 결과 그대로): [docs/01_log.md](docs/01_log.md)

## 지금까지의 결과 요약

| 방법 (Qwen3.5-2B, 8프레임, 동일 프로토콜) | TC-MC | TC-YN | TC-CM | Vino-T | Vino-V | Vino-G | TOMATO | macro |
|---|---|---|---|---|---|---|---|---|
| 베이스 | 67.47 | 70.65 | 78.44 | 36.40 | 22.00 | 7.80 | 27.16 | 44.27 |
| + TCD (slot 역재생, α=1, 학습 없음) | 70.57 | 73.58 | 81.24 | 47.80 | 20.00 | 10.20 | 29.25 | 47.52 |
| + 보기 순서 편향 제거 + TCD (학습 없음) | 71.01 | 73.58 | 83.17 | 52.20 | 19.60 | 12.00 | 30.32 | **48.84** |

- TCD(temporal contrastive decoding): `score = log p(·|V) + α·[log p(·|V) − log p(·|V_rev)]`. macro +3.25 (paired bootstrap 95% CI [+2.4, +4.1]). 보기 순서 편향 제거와 합치면 +4.57 [+3.3, +5.8].
- 프레임 단위 역재생은 slot 단위 역재생보다 TCD 반사실로 낫지 않다(macro +2.94).
- **주의**: TCD는 오답이 시간 반사실(순서·방향 뒤집기)로 구성된 벤치마크에서만 이득이다. 일반 영상 QA(NExT-QA dev)에서는 α=1에서 −0.9. 보기 순서 편향 제거는 dev에서도 +4.4.
- H1a: 베이스 모델의 last-slot 표현에서 VT-Contrast hard negative의 9/14는 마지막 slot 내용만으로 이미 구분된다(1−cos 16.9배). 이력 순서만 다른 negative는 우연 수준.
- 학습 실험(LM-only, VT-Contrast 재현, history-only, frame-level negative, AoT 보조 QA, TCD self-distillation)은 진행 중.

## 설정

| 항목 | 값 |
|---|---|
| 모델 | Qwen/Qwen3.5-2B (fp16). 4B는 fp16 가중치만 8.7GB라 6GB GPU 불가 |
| 미세조정 | LoRA r16, LLM의 모든 선형층, 비전 인코더 고정 |
| 학습 데이터 | NExT-QA (LLaVA-Video-178K 0–30s 서브셋). 논문의 SSv2는 gated라 대체 |
| 평가 | TempCompass (MC/YN/CM), Vinoground (Text/Video/Group, 쌍 단위), TOMATO. 8프레임, H×W ≤ 360², 보기 log-likelihood 최대값 선택 |

## 구조

```
scripts/download.py        모델·데이터 다운로드
scripts/extract_frames.py  zip/tar.gz에서 바로 디코딩해 균등 N프레임만 JPEG로 저장 (원본 영상은 디스크에 풀지 않음)
scripts/encode_feats.py    고정 비전 인코더의 slot 단위 특징 캐싱 (--reverse 1: 프레임 단위 역재생)
scripts/eval_bench.py      벤치마크 평가. 영상 교란(orig/rev/frev/shuf)과 보기 순서 교란(optrev)별 보기 점수 저장
scripts/train.py           LoRA 학습: LM + VT-Contrast(+변형) + AoT 보조 QA + 답 수준 margin + TCD self-distillation
scripts/diag_reps.py       last-slot 표현 진단 (모든 slot 순열 × drop-one positive)
scripts/report.py          표, 차원별 분석, paired bootstrap CI
scripts/queue_runner.sh    GPU 작업 순차 큐
src/vtc/core.py            프레임/특징 로딩, slot 순서·타임스탬프 지정 입력 구성, prefix-cache 보기 채점
src/vtc/benchmarks.py      벤치마크 로더와 지표
src/vtc/analysis.py        디코딩 규칙(TCD, 보기 순서 편향 제거), bootstrap, 순서 민감도
```

## 재현 순서

```bash
python scripts/download.py model2b tempcompass vinoground vinoground_concat tomato_meta tomato_part1 nextqa   # TOMATO part 2, 3도
python scripts/extract_frames.py <archive> data/frames/<store> 8,16           # TOMATO는 VTC_IDMODE=relpath
python scripts/encode_feats.py <store> 8 [--reverse 1]
python scripts/eval_bench.py --out outputs/eval/base --perturb orig,rev
python scripts/train.py --out outputs/train/vtc --steps 150 --accum 8 --lam 0.1 --neg_mode hard --M 4
python scripts/eval_bench.py --out outputs/eval/vtc --adapter outputs/train/vtc/adapter --perturb orig,rev
python scripts/report.py base=outputs/eval/base vtc=outputs/eval/vtc --rules orig,tcd:rev:1.0
```

## 라이선스

- 이 저장소의 코드: 논문을 보고 직접 구현했다. 공식 VT-Contrast 저장소에는 LICENSE가 없어서 코드를 가져오지 않았다.
- Qwen3.5: Apache 2.0.
- TempCompass: CC BY-NC 4.0, 연구용. Vinoground: 학술 연구 전용. TOMATO: CC BY-SA 4.0. LLaVA-Video-178K: 학술 연구·교육 목적 전용.
- 데이터와 산출물(프레임, 특징, 어댑터, 평가 출력)은 저장소에 포함하지 않는다.
