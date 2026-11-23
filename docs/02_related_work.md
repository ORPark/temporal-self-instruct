# 관련 연구 (2026-11-23 조사)

검색 범위: 시간 대비 디코딩, 역재생·시간의 방향, VideoLM 시간 이해 학습, 내부 정보 흐름, 보기 위치 편향, 대칭·일관성 기반 추론.
각 항목의 수치는 해당 논문의 자체 보고이며 재현하지 않았다. CRPO, Before It Fades, 2607.12304는 원문을 확인했고(일부 요약 경유), 나머지는 초록·검색 요약 수준이다.

## 1. 출력 수준 대비(contrastive) 디코딩
| 연구 | 반사실 | 우리와의 관계 |
|---|---|---|
| EventHallusion의 **TCD** (arXiv 2409.16597) | 프레임을 줄인(downsample) 영상 | 이름이 겹친다. 우리의 "TCD"는 역재생을 반사실로 쓰므로 앞으로 **RCD(reversal contrastive decoding)** 로 부른다 |
| Video Contrastive Decoding with temporal distortion (OpenReview 2nIAtsUC27) | 주의 지도로 고른 키프레임 왜곡 | 같은 계열, 반사실 종류가 다름 |
| VCD (이미지 VLM 환각 완화) | 노이즈 이미지 | 원형 |

## 2. 역재생과 시간의 방향
| 연구 | 내용 | 관계 |
|---|---|---|
| **Seeing the Arrow of Time in LMMs / ArrowRL, AoTBench** (2506.03340) | 8개 비디오 QA에서 정방향·셔플·역재생 성능이 거의 같음. 정방향과 역재생 예측 사이 KL(Temporal Divergence Score), reverse reward RL | 우리 "답 수준 순서 민감도(JS)"와 같은 개념 |
| AoT-PsyPhyBENCH (2510.26241) | 대부분 모델이 역재생 클립에도 "forward"라고 답함, 우연 수준 | 우리 AoT 보조 QA가 우연 수준에 머문 것과 일치 |
| Tracing the Arrow of Time (2605.07568) | 시간 정보가 어디서 사라지는지 진단. 시간 인식 인코더와 시간 보존 projector가 필요 | H11(병목은 시각 입력·인코더)과 같은 방향 |
| **What Does a Temporal Benchmark Score Measure?** (2607.12304) | reversal-drop(픽셀만 역순, RoPE는 정방향), 픽셀 채널과 RoPE 채널 분리. TVBench moving_direction·scene_transition·action_sequence와 TempCompass reverse 클립의 **역재생 시 결정적인 라벨 변환**을 정의 | 라벨 변환(σ)을 진단에만 씀. 디코딩·학습에는 쓰지 않음 |

## 3. VideoLM 내부의 시간 정보 흐름
| 연구 | 내용 | 관계 |
|---|---|---|
| **Before It Fades / TAI** (2610.01595, NeurIPS 2026) | 시간 정보가 중간층에 생겼다가 출력 전에 약해짐. 역재생 영상과의 hidden-state 차이 τ = h_fwd − h_rev를 last token에 주입(학습 없음). TempCompass 73.4→75.6 (Qwen2.5-VL-7B). 출력 수준 TCD와 비교 | 우리 H2(표현 ≠ 답)와 같은 현상을 activation 수준에서 다룸. 우리 RCD는 logit 수준 |
| Map the Flow (2510.13251, ICLR 2026) | 시간 추론은 초중반층의 프레임 간 상호작용 → 중간층의 영상-언어 통합 → 중후반층 답 생성. 시간 개념은 중간층에서 형성 | VT-Contrast가 건드린 21–24층(후반)이 읽기 경로를 망가뜨렸을 가능성(H10)과 연결 |
| CircuitProbe (2507.19420) | 시각적 시간 증거의 흐름 추적 | 진단 |

## 4. 학습으로 시간 이해 강화 (반사실 영상 사용)
| 연구 | 방법 |
|---|---|
| **VT-Contrast / The Shape of Time** (2609.04110) | 본 연구의 재현 대상. last-frame 비디오 토큰 InfoNCE, Kendall-τ로 negative 범위 제한 |
| **CRPO** (2605.21988) | 좌우 반전·시간 역재생 반사실로 RL. 동적 질문은 답이 바뀌어야, 정적 질문은 같아야 보상. **질문이 동적인지 정적인지는 텍스트 전용 LLM(Task Router, DeepSeek-R1)이 판단**. 바뀐 정답을 명시적으로 매핑하지는 않음(change/no-change만). 추론 시 사용 없음 |
| TimeWarp (2510.03955) | 이벤트 순서를 섞거나 뒤집은 장면으로 합성 선호 데이터, DPO |
| TEMPLE/TEMPO | 프레임 drop·역순·셔플 perturbation으로 DPO, Pre-SFT alignment |
| Video-R1 T-GRPO (2503.21776) | 정순보다 셔플 입력에서 잘하면 불리하게 보상 |
| VistaDPO (2504.13122) | 시간 순서 교란을 negative로 |
| CORP (ICCV 2021), TempCLR, Video Contrastive Learning with Global Context | 자기지도 영상 표현에서 순서 분류·셔플 negative |

## 5. 벤치마크의 정적 편향과 진단
- VBenchComp (2505.14321, NeurIPS 2025): GPT-4o, Gemini 점수가 프레임 셔플 후에도 거의 그대로. 언어 prior, 정적 시각, 시간 문항으로 분리.
- single-frame bias (Lei et al. 2023), Vinoground (2410.02763), EgoTempo (2503.13646, 순서 의존 범주에서는 셔플이 성능을 떨어뜨림).
- Test of Time (2301.02074): before/after 합성 쌍에서 기존 VLM이 우연 수준. Gandhi et al. CVPR 2022: VideoQA 합성 일관성.

## 6. 보기 위치 편향 (우리 deb와 관련)
- **PriDe** (Zheng et al., ICLR 2024, 2309.03882): 선택 편향은 주로 보기 ID 토큰 편향. 보기 순서 순열(cyclic/full permutation)이 기준선이고, PriDe는 일부 샘플로 prior를 추정해 제거. 우리 deb는 이 계열의 permutation 평균(2개 순열)이다 → **새 기여가 아님**.

## 7. 대칭·일관성 기반 추론
- Test-Time Consistency in VLMs (2506.22395), TTA for LLMs (2608.09351): 의미 보존 변환 간 일치. 라벨이 바뀌는 변환은 다루지 않음.
- 자세 추정의 flip test: 좌우 반전 이미지 예측을 관절 라벨 교환 후 평균하는 고전적 기법.

---

## 우리 결과의 위치
| 우리 결과 | 선행연구와의 관계 | 새로운 점 |
|---|---|---|
| RCD(역재생 대비 디코딩) +3.25 macro | EventHallusion TCD(downsample), VCD-계열, TAI와 비교됨 | 반사실을 역재생으로 쓴 출력 수준 대비 자체는 TAI 논문의 비교 대상들과 가깝다. 큰 새로움은 아님 |
| RCD가 일반 QA(NExT-QA)·Vino-Video·speed에서 실패 | 보고된 바 없음 | 실패 조건의 체계적 설명 |
| VT-Contrast λ=1: 표현은 순서를 분리하는데 답은 순서에 1/3만 반응, −4.3pt | Before It Fades(시간 정보가 출력 전에 사라짐), Map the Flow(중간층) | **학습으로 표현을 분리해도 출력 사용이 오히려 줄어드는 해리**는 보고된 바 없음 |
| H1: hard negative 9/14가 last-slot 내용 지름길 | VT-Contrast 원 논문 | 새 분석 |
| deb (보기 순서 평균) | PriDe의 permutation 기준선 | 새로움 없음 |

## Flip test(시간 역재생 equivariant decoding)의 새로움 판단
확인한 범위에서 **p(y|V)와 p(σ(y)|역재생 V)를 답 치환 σ와 함께 추론 시 결합하는 연구는 없다.**
- 가장 가까운 것: CRPO(텍스트 LLM이 반전·역재생 시 답이 바뀌는지 판단, 단 학습 보상용이고 명시적 매핑 없음), 2607.12304(결정적 라벨 매핑, 진단용), TAI(역재생 hidden-state 차이 주입), 자세 추정 flip test(라벨 교환 TTA).
- 차별점 후보: (1) 시간 대칭의 라벨 작용 σ를 **언어 공간에서 LLM이 추론**해 추론 시 equivariant 결합, (2) 출력 수준 대비 디코딩이 언제 실패하는지를 시간 패리티(σ=교환 vs 항등)로 통일 설명, (3) {e, P, T, PT} 군으로 확장.
- 리스크: CRPO의 router와 2607.12304의 매핑이 같은 재료를 이미 갖고 있어 "조합의 새로움"으로 보일 수 있다. 효과 크기가 RCD보다 확실히 커야 설득력이 있다.
