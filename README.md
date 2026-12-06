# temporal-self-instruct

**비디오 LLM은 영상의 시간 순서를 실제로 보고 답하는가? 아니라면 학습으로 그렇게 만들 수 있는가?**

Qwen3.5-2B(GTX 1060 6GB 한 장)로 진행한 연구 저장소다. VT-Contrast 논문(*The Shape of Time: Video-Token Contrast for Temporal Understanding in VideoLMs*, Shi et al., EMNLP 2026) 재현에서 출발했다. 지금은 우리 방법인 **Temporal Self-Instruct(TSI)**의 고도화를 진행하고 있다.

> 처음 보는 사람은 [docs/guide/01_overview.md](docs/guide/01_overview.md)부터 읽으면 된다.

## 핵심 결과 (단일 forward, 디코딩 기법 없음, 8프레임)

| 모델 | macro (7개 지표) | 시간 사용: 홀수 σ 반응 | 메모 |
|---|---|---|---|
| 베이스 Qwen3.5-2B | 44.27 | 26.8% | 역재생해도 답이 바뀌어야 하는 문항의 73%에서 같은 답 |
| LM-only (NExT-QA 미세조정) | 45.77 | 27.4% | 기준 |
| VT-Contrast λ=1 (논문 방법) | 41.44 | 18.2% | 표현은 순서를 구분하게 되지만 답의 시간 사용은 감소 (knowing ↑, using ↓) |
| **TSI (우리 방법)** | **48.65** (+2.89*) | **36.6%** | 모델 자신의 앞·뒤 절반 캡션으로 만든 순서 퀴즈로 학습. 두 seed 재현 |
| TSI + 추론 기법(hybrid) | 52.84 | – | 성능용 |

\* paired bootstrap 95% CI가 0을 포함하지 않음.

1. 베이스 모델은 시간 흐름을 거의 쓰지 않는다. 추론 시 역재생 대비로 +3.25를 꺼낼 수 있다. 모델이 알지만 쓰지 않는 정보가 있다는 뜻이다.
2. 표현 수준 대조 학습(VT-Contrast)은 "아는 것"을 늘리지만 "쓰는 것"을 줄인다.
3. **시간 순서에 의존하는 정답으로 직접 감독하는 TSI만** 시간 사용과 정확도를 함께 올린다. 효과는 "상태 묘사를 시간 위치에 묶는 감독"에서 온다(캡션 없는 대조군은 효과 없음).
4. TSI 고도화 1차(14단계: 손실, 라벨 정제, 세밀 입도)는 모두 미달이다. 분석해 보니 TSI는 사건 순서에만 듣고, **움직임 질문에서는 순서를 아예 참조하지 않는 것**이 병목이었다.
5. 15단계(3 seed): 합성 카메라 움직임 M은 시간 사용과 정확도를 올리지만(moved hit +7.79*, macro +1.34*) 시간 무관 문항을 흔드는 비용이 있다. 자기 판독 위치 상태 S는 미달이다.
6. (12-02 ~ 12-06) σ 규칙 누락을 고친 사후 분석(σ v3) 기준으로, TSI는 시간 무관 문항을 흔들지 않는다(LM-only 대비 −0.20, ns).
   - 추론 시 개입 TAI(NeurIPS 2026)와 2B에서 macro가 같고, 시간 무관 문항의 답 유지는 +11.6 높다. 둘은 쌓인다(+1.05*).
   - 영상 고르기 방향 V는 이어 붙인 클립 형식을 연습시키면 통과한다(tvr V1 +3.57*).
   - 9B에서는 TSI 효과가 줄고(macro +1.29*), 보류 벤치마크로 일반화되지 않는다.
7. 포지션(12-06): 본문은 작은 모델(0.8B, 2B)이고, 0.8B 실험이 진행 중이다. 현재 계획은 [docs/guide/08_status_plan.md](docs/guide/08_status_plan.md)에 있다.

전체 결과는 [docs/guide/06_experiments.md](docs/guide/06_experiments.md)에 있다. 판정 결과 파일(JSON)은 [reports/](reports/)에 있다.

## 문서

| 문서 | 내용 |
|---|---|
| [01_overview.md](docs/guide/01_overview.md) | 입문: 질문, 직관, 연구 흐름, 용어 사전, 팀 규칙 |
| [02_setup.md](docs/guide/02_setup.md) | 환경, 입력 형식(실제 프롬프트 문자열), 특징 캐싱, 보기 채점, 학습 설정, 산출물 위치 |
| [03_benchmarks.md](docs/guide/03_benchmarks.md) | TempCompass, Vinoground, TOMATO, NExT-QA, MVBench, MoDirect: 무엇을 묻는지와 실제 예시 |
| [04_metrics.md](docs/guide/04_metrics.md) | macro, paired bootstrap, σ 규칙, σ 반응, moved hit, 단계별 판정 기준, 진단 분해 |
| [05_methods.md](docs/guide/05_methods.md) | 모든 방법의 손실 식, 데이터, 프롬프트, 하이퍼파라미터, 결과 요약 |
| [06_experiments.md](docs/guide/06_experiments.md) | 모든 실험 결과(단계별 표)와 결론 |
| [07_reproduce.md](docs/guide/07_reproduce.md) | 설치, 데이터, 특징, 학습·평가·판정 명령, 작업 큐, 새 실험 체크리스트 |
| [08_status_plan.md](docs/guide/08_status_plan.md) | 현재 포지션, 본문 표 후보, 진행 중 작업, 결정 대기 항목 |
| [00_plan.md](docs/00_plan.md) | 첫 계획과 가설(결과 전 작성) |
| [01_log.md](docs/01_log.md) | **시간순 실험 로그**: 모든 사전 등록, 결과, 정정 원문 |
| [02_related_work.md](docs/02_related_work.md) | 관련 연구 |
| [03_runpod_pilot.md](docs/03_runpod_pilot.md) | 9B 클라우드 파일럿 절차서(보류) |

자매 저장소: [ORPark/sparse-motion-research](https://github.com/ORPark/sparse-motion-research). 움직임 라벨, MoDirect, 지각-조합 격차 분석이 있다. 두 연구는 하나의 논문("perceive states, fail to compose")으로 합쳐지는 중이다.

## 설정 요약

| 항목 | 값 |
|---|---|
| 모델 | Qwen/Qwen3.5-2B, fp16. 비전 인코더 고정, LLM에 LoRA r16/α32 |
| 학습 | NExT-QA(LLaVA-Video-178K 0–30초) 1,200 표본, 150 step × 8, AdamW lr 1e-4 cosine |
| 입력 | 균등 8프레임 = 4 slot(2프레임씩), slot마다 `<t seconds>`, H×W ≤ 360², 시스템 프롬프트 없음, thinking 끔 |
| 평가 | 보기 log-likelihood 최댓값 선택. 원본 + slot 역재생 |
| 벤치마크 | TempCompass(MC/YN/CM), Vinoground(Text/Video/Group), TOMATO. 안전 지표 NExT-QA dev |

## 저장소 구조

```
src/vtc/core.py            모델 래퍼: 프레임·특징 로딩, slot 순서·타임스탬프 지정 입력, prefix-cache 보기 채점, 표현 캡처
src/vtc/benchmarks.py      벤치마크 로더(문항 → 공통 형식)와 지표
src/vtc/analysis.py        디코딩 규칙(RCD/TCD, deb, Flip, hybrid), paired bootstrap, 순서 민감도
src/vtc/sigma_rules.py     역재생 사상 σ를 보기 텍스트만으로 만드는 규칙 (v1, v2)
src/vtc/decompose.py       TSD: 순서 보기를 (앞 사건, 뒤 사건)으로 파싱
src/vtc/motion_qa.py       움직임 방향 QA 템플릿 (4단계)

scripts/download.py        모델·데이터 다운로드
scripts/extract_frames.py  압축 파일에서 바로 디코딩해 균등 N프레임 저장
scripts/prep_all.sh        TOMATO, Vinoground concat, NExT-QA 받기 → 프레임 → 압축 삭제
scripts/encode_feats.py    고정 비전 인코더의 slot 단위 특징 캐싱 (--reverse 1: frame 역재생)
scripts/eval_bench.py      벤치마크 평가: 교란 조건별 보기 점수 저장 (orig/rev/frev/optrev/feat_*)
scripts/train.py           LoRA 학습: LM + VT-Contrast(+변형) + AoT + 답 수준 margin + TCD-SD + TSI(+14·15단계 변형) + swap
scripts/report.py          표, 차원별 분석, paired bootstrap
scripts/diag_reps.py       last-slot 표현 진단
scripts/infer_sigma.py     LLM으로 σ 추론 시도 (실패, 기록용)
scripts/tsd_probe.py       TSD 정적 질문 점수
scripts/vino_dnv.py        Vinoground Video Divide-and-Verify
scripts/vino_segment_variants.py  Vinoground Video segswap/segrev 반사실 특징
scripts/report_dnv.py      DnV 결과 표
scripts/eval_motion_qa.py  움직임 질문 직접 평가 (4단계)
scripts/extract_aux_curves.py     보조 손실 학습 곡선 추출
scripts/gen_half_captions.py      TSI: 앞·뒤 절반 자기 캡션
scripts/refine_tsi.py      14단계 R/F: 캡션 grounding 점수
scripts/gen_slot_captions.py      14단계 F: slot 단위 캡션
scripts/make_cam_motion.py        15단계 M: 합성 카메라 움직임 특징
scripts/make_spatial_labels.py    15단계 S: 자기 판독 위치 항목
scripts/count_aux.py       train.py rng 재현으로 run별 보조 표본 수·구간별 판단 손실
scripts/match_frac.py      기준과 aux 수가 가장 가까운 tsi_frac 선택
scripts/judge_comp.py      같은 seed 두 run 판정 (σ, moved hit, 짝수 유지, macro, dev)
scripts/judge_seeds.py     seed 묶음 판정 (15단계)
scripts/sigma_disagree.py  두 run의 문항 단위 σ 불일치와 예시
scripts/probe_order.py     학습 형식 순서 margin의 영상 성분 / 순서 무관 성분 분해
scripts/queue_runner.sh    GPU 작업 순차 큐
scripts/runpod/            9B 클라우드 파일럿 스크립트 (보류)
```

## 빠른 시작

```bash
python scripts/download.py model2b tempcompass vinoground vinoground_concat tomato_meta nextqa
bash scripts/prep_all.sh
python scripts/extract_frames.py data/raw/tempcompass/tempcompass_videos.zip data/frames/tempcompass 8,16
python scripts/extract_frames.py data/raw/vinoground/vinoground_videos.zip data/frames/vinoground 8,16
for s in tempcompass vinoground vinoground_concat tomato nextqa; do python scripts/encode_feats.py $s 8; done
python scripts/eval_bench.py --out outputs/eval/base --perturb orig,rev
python scripts/train.py --out outputs/train/tsi_norev --steps 150 --accum 8 --lr 1e-4 --rank 16 --tsi_lam 1.0 --tsi_rev_prob 0
python scripts/eval_bench.py --out outputs/eval/tsi_norev --perturb orig,rev --adapter outputs/train/tsi_norev/adapter
```
TSI 학습 전에 `scripts/gen_half_captions.py`로 캡션을 만들어야 한다. 자세한 순서는 [07_reproduce.md](docs/guide/07_reproduce.md)에 있다.

## 라이선스

- 이 저장소의 코드: 논문을 보고 직접 구현했다. 공식 VT-Contrast 저장소에는 LICENSE가 없어서 코드를 가져오지 않았다.
- Qwen3.5: Apache 2.0.
- TempCompass: CC BY-NC 4.0(연구용). Vinoground: 학술 연구 전용. TOMATO: CC BY-SA 4.0. LLaVA-Video-178K: 학술 연구·교육 목적 전용.
- 데이터와 산출물(프레임, 특징, 어댑터, 평가 출력)은 저장소에 포함하지 않는다.
