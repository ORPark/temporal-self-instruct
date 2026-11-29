# Study-VT_Contrast

*The Shape of Time: Video-Token Contrast for Temporal Understanding in VideoLMs* (Shi et al., EMNLP 2026, arXiv 2609.04110)재현 및 보완

- 계획·가설·판정 기준 (결과 보기 전에 작성): [docs/00_plan.md](docs/00_plan.md)
- 실험 로그 (시간순, 결과 그대로): [docs/01_log.md](docs/01_log.md)
- 관련 연구: [docs/02_related_work.md](docs/02_related_work.md)

## 연구 질문
**VideoLM은 시간의 흐름을 학습하고 그것에 근거해 답하는가? 아니라면 학습으로 그렇게 만들 수 있는가?**
- RQ1 측정: 답이 시간 구조에 의존하는가 — 지표는 **단일 forward 역재생 equivariance**: 역재생하면 답이 바뀌어야 하는 시간-홀수 문항에서 답이 σ대로 바뀌는 비율, 시간-짝수 문항에서 유지되는 비율 (σ = 시간 반의어·순서 패턴 규칙, 라벨 미사용)
- RQ2 위치: 시간 정보가 내부에 있는데 답에서 쓰이지 않는가 (knowing vs using)
- RQ3 개입: 학습으로 사용하게 만들 수 있는가

## 연구 질문에 대한 결과 (Qwen3.5-2B, 8프레임, 디코딩 기법 없이 단일 forward)
| 모델 | 단일 forward macro | 시간-홀수 σ 반응 | 시간-짝수 유지 | 비고 |
|---|---|---|---|---|
| 베이스 | 44.27 | 26.8% | 88.7% | 시간-홀수 문항의 73%에서 역재생해도 같은 답 |
| LM-only (NExT-QA SFT) | 45.77 | 27.4% | 88.3% | |
| VT-Contrast λ=0.1 (논문 값) | 45.26 | 25.7% | 87.6% | contrast 손실이 움직이지 않음 |
| VT-Contrast λ=1.0 | 41.44 | **18.2%** | 92.9% | 표현은 순서를 분리(P 0.33→0.75)하는데 사용은 감소 |
| AoT 보조 QA | 45.22 | 27.3% | 88.5% | AoT 손실 우연 수준 |
| TCD self-distillation | 45.05 | 28.5% | 87.8% | 증류할 신호 부족 |
| **Temporal Self-Instruct (TSI)** | **48.21** | **37.2%** | 85.4% | 자기 반쪽 묘사로 만든 순서 QA + 역재생 시 정답 반전. 처음으로 사용·정확도 동반 상승 |
- **RQ1**: 베이스는 시간 흐름을 거의 쓰지 않는다.
- **RQ2**: 추론 시 역재생 대비(RCD)로 +3pt 이상을 꺼낼 수 있다 = 모델이 알지만 쓰지 않는 시간 정보.
- **RQ3**: 표현 수준 contrast는 knowing을 늘리지만 using은 줄인다(해리). 분포 증류는 변화 없음. **시간에 의존하는 정답으로 직접 감독한 TSI만 using을 늘렸다**(σ 반응 27.4→37.2, macro +2.44). 검증 진행 중: 역재생 반전 ablation, 캡션 없는 순서 대조군, seed 반복, NExT-QA dev.

## 성능 결과 (연구 질문과 분리, 추론 기법 포함)
| 방법 (학습 없음 포함) | TC-MC | TC-YN | TC-CM | Vino-T | Vino-V | Vino-G | TOMATO | macro |
|---|---|---|---|---|---|---|---|---|
| 베이스 | 67.47 | 70.65 | 78.44 | 36.40 | 22.00 | 7.80 | 27.16 | 44.27 |
| + RCD (역재생 대비 디코딩, α=1) | 70.57 | 73.58 | 81.24 | 47.80 | 20.00 | 10.20 | 29.25 | 47.52 |
| + 보기 순서 편향 제거 + RCD | 71.01 | 73.58 | 83.17 | 52.20 | 19.60 | 12.00 | 30.32 | 48.84 |
| + TSD (앞/뒤 절반 정적 질문 조합) | 67.97 | 71.95 | 79.31 | 58.80 | 22.00 | 12.20 | 27.16 | 48.48 |
| + hybrid (REqD/RCD) + TSD (사후 규칙, 탐색) | 70.89 | 75.01 | 80.64 | 64.40 | 20.00 | 14.60 | 29.45 | 50.71 |
| **TSI 모델 + hybrid** | **72.53** | **76.56** | **82.17** | **68.60** | 20.60 | **16.00** | **33.42** | **52.84** |
- RCD는 오답이 시간 반사실인 벤치마크에서만 이득이다(NExT-QA dev에서는 −0.9).
- REqD(Reversal-Equivariant Decoding) = log p(y|V) + log p(σ(y)|역재생 V). σ를 정확히 알 때만 이득이고, 2B LLM은 σ를 추론하지 못한다(유효 순열 3–11%).
- TSD와 Divide-and-Verify는 시간 추론을 사람이 짠 규칙으로 대신하므로 연구 질문에 대한 답이 아니다.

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
scripts/gen_half_captions.py  TSI: 모델 자신이 앞·뒤 절반에 붙인 한 문장 캡션 생성
scripts/refine_tsi.py      TSI 라벨 정제(14단계 R): 각 캡션이 자기 절반에 근거하는지 베이스 모델 log-prob margin으로 채점
scripts/count_aux.py       train.py rng 재현으로 run별 보조 표본 수·추출 영상·구간별 판단 손실 계산
scripts/judge_comp.py      같은 seed 두 run 판정: 홀수 σ 반응, 짝수 유지, macro, dev (paired bootstrap)
scripts/sigma_disagree.py  두 run의 홀수 σ 문항 단위 불일치 표와 예시 문항
scripts/probe_order.py     학습 형식 순서 margin을 영상 성분 (원본−역순)/2와 순서 무관 성분으로 분해 (14단계 진단)
scripts/match_frac.py      count_aux 재현으로 기준 run과 보조 표본 수가 가장 가까운 tsi_frac 선택 (14단계)
scripts/gen_slot_captions.py  slot(2프레임) 단위 자기 캡션 생성 (14단계 F)
scripts/make_cam_motion.py    slot 단위 창 이동으로 합성 카메라 움직임(pan/tilt/zoom) 특징 생성 (15단계 M)
scripts/make_spatial_labels.py  베이스 모델 자신의 프레임별 박스에서 시점별 위치·움직임 항목 생성 (15단계 S)
scripts/judge_seeds.py     여러 seed 묶음 판정: seed별 paired 차이 평균과 같은 문항 공동 부트스트랩 CI (15단계)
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
