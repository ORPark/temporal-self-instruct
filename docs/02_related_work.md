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

---

# 좁힌 연구 질문 기준 재정리 (2026-11-23 16:20)
**연구 질문**: VideoLM은 시간의 흐름을 학습하고, 그것에 근거해 답하는가? 그렇지 않다면 학습으로 그렇게 만들 수 있는가?
- RQ1 측정: 답이 시간 구조에 의존하는가 (단일 forward 역재생 equivariance)
- RQ2 위치: 시간 정보가 내부에 있는데 답에서 쓰이지 않는가 (knowing vs using)
- RQ3 개입: 학습으로 사용하게 만들 수 있는가

## A. 답이 시간에 의존하는지 측정 (RQ1)
| 논문 | 요점 |
|---|---|
| Revealing Single Frame Bias (Lei et al., ACL 2023) | 많은 비디오-언어 과제가 한 프레임으로 풀림 |
| TempCompass (2403.00476), Vinoground (2410.02763), TOMATO (2410.23266), TVBench/Lost in Time (2410.07752) | 시간 반사실 보기·쌍으로 정적 지름길 차단 |
| **TimeBlind** (2602.00288) | 정적 내용이 같고 시간 구조만 다른 최소쌍, 보완 질문으로 정답이 뒤집힘. 최고 모델 48.2% vs 사람 98.2% |
| VBenchComp (2505.14321) | 프레임 셔플 후에도 점수 유지 → 벤치마크가 시간 이해를 못 잰다 |
| **What Does a Temporal Benchmark Score Measure?** (2607.12304) | reversal-drop, 픽셀 채널 vs RoPE 채널, 역재생 시 결정적 라벨 변환 정의(진단용) |
| Seeing the Arrow of Time / AoTBench (2506.03340), AoT-PsyPhyBENCH (2510.26241) | 정·역방향 예측 KL, 모델들이 역재생에도 "forward" |
| Time Blindness / SpookyBench (2505.24867) | 시간 패턴만으로 정보가 담긴 영상에서 실패 |
| Low Frequency Trap (2608.06361) | 사건 계수: 최종 답 점수가 약한 시간 접근을 가린다(trace 기반 평가) |
| Counterfactual Sensitivity Is Not Repairability (2608.15685) | 반사실 증거 파괴 시 답 flip률로 증거 의존 측정, 문항 수준 점수는 불안정 |
| Gandhi et al. CVPR 2022 (2204.07190), Test of Time (2301.02074) | before/after 일관성, 시간 순서 정렬 |

## B. 시간 정보는 있는데 쓰지 않는가 (RQ2)
| 논문 | 요점 |
|---|---|
| **Before It Fades / TAI** (2610.01595, NeurIPS 2026) | 시간 정보가 중간층에서 생겼다가 출력 전에 사라짐. 역재생 hidden-state 차이 주입(학습 없음) |
| **SPOD** (2611.04728, ACM MM 2026) | 시간 증거가 hidden state에 이미 있으나 억눌림(suppression). 단일 forward 부분공간 재조정. 역재생·셔플 실험은 없음 |
| Map the Flow (2510.13251, ICLR 2026) | 프레임 간 상호작용(초중반) → 영상-언어 통합(중간) → 답(중후반) |
| Tracing the Arrow of Time (2605.07568) | 시간 정보가 어디서 손실되는지, 인코더·projector 수정 |
| CircuitProbe (2507.19420) | 시각적 시간 증거 흐름 추적 |

## C. 학습으로 시간 사용을 강제 (RQ3)
| 논문 | 방식 |
|---|---|
| **VT-Contrast** (2609.04110) | 비디오 토큰 표현 수준 InfoNCE (재현 대상) |
| **CRPO** (2605.21988) | 반전·역재생 반사실 RL, 동적/정적 질문별 change/no-change 보상, 텍스트 LLM 라우터 |
| ArrowRL (2506.03340) | 역재생 reward |
| Video-R1 T-GRPO (2503.21776) | 정순 > 셔플 보상 |
| TimeWarp (2510.03955), TEMPLE/TEMPO, VistaDPO (2504.13122), **CounterVid** (2601.04778) | 반사실·순서 교란 negative로 DPO, CounterVid는 시간 구조만 다른 영상을 생성 |
| Temporal reasoning transfer from text (T3, ICLR 2025) | 텍스트 시간 추론을 비디오로 전이 |
| Shuffle and Learn (Misra et al., ECCV 2016), Learning and Using the Arrow of Time (Wei et al., CVPR 2018), Seeing the Arrow of Time (Pickup et al., CVPR 2014), Odd-One-Out (Fernando et al., CVPR 2017), CORP (ICCV 2021) | 자기지도 시간 표현 학습의 고전 |

## D. 추론 시 보정 (성능용, 연구 질문과는 구분)
EventHallusion TCD (2409.16597), SEASON (2512.04643, 시간 균질화 negative와 토큰별 가중 대비, 셔플·역재생은 ablation에서 열세), Video Contrastive Decoding (OpenReview 2nIAtsUC27), TAI, SPOD.

## E. 월드모델과의 연결
| 논문 | 요점 |
|---|---|
| **The Flip Test** (2611.19822) | 미래가 달라지는 최소 차이 초기 프레임 쌍에 예측이 바뀌는가 → 11개 비디오 월드모델 모두 실패. **이름 충돌: 우리 방법은 REqD(Reversal-Equivariant Decoding)로 개명** |
| MemoBench (2606.27537), WRBench/Persistent State Core (2606.20545), WorldExam (2608.02603), Mechanistic View on Video Generation as World Models (2601.17067), PhyWorldBench (2507.13428) | 월드모델이 상태와 동역학을 추적하는가 |
| V-JEPA (Bardes et al. 2024), V-JEPA 2 (Assran et al. 2025), Intuitive physics from self-supervised video (Garrido et al. 2025), How Far is Video Generation from World Model (Kang et al. 2024), CLEVRER (Yi et al. ICLR 2020) | 예측 기반 표현과 물리·인과 이해 |

## 우리 결과의 위치 (좁힌 질문 기준)
- RQ1: 베이스 단일 forward 시간-홀수 σ 반응률 26.8% — TimeBlind·AoTBench와 같은 결론을 "답의 equivariance"라는 지표로 보임.
- RQ2: RCD/REqD의 단일 forward 대비 이득 = "알지만 쓰지 않는 정보"의 정량화. Before It Fades·SPOD와 같은 현상을 **출력 수준·역재생 equivariance**로 측정.
- RQ3 (새로움): 표현 수준 contrast(VT-Contrast λ=1)는 표현에 순서를 넣는 데 성공하지만(P 0.33→0.75) 사용은 줄인다(26.8%→18.2%) — "knowing을 늘려도 using은 늘지 않는다, 오히려 준다"는 학습 개입 결과는 위 문헌에 없다.

---

# TSI(Temporal Self-Instruct) 새로움 점검 (2026-11-23 21:10)
TSI = 같은 소형 VideoLM이 자연 영상의 앞/뒤 절반을 각각 묘사 → 위치로 정답이 정해지는 순서 QA → 절반은 영상을 역재생하고 정답 반전 → 일반 QA SFT에 섞어 지도학습.

| 요소 | 선례 | TSI와의 차이 |
|---|---|---|
| 위치에서 나오는 라벨 (구성상 정답) | **Seq2Time** (CVPR 2025, 2411.16932): 이미지·짧은 클립을 이어 붙인 의사 장영상, 위치 = 자기지도 타임스탬프, "이 캡션 바로 앞/뒤 이미지" 과제. **Visual Jigsaw** (ICLR 2026, 2509.25190): 클립을 섞고 원래 순서를 맞히는 RLVR. T3 (ICLR 2025), VECTOR/MECoT (WACV 2026, 2512.08979): 이어 붙인 클립의 사건 순서 | 이들은 **서로 다른 소스를 이어 붙이거나**(Seq2Time, VECTOR, VISTA) 캡션 없이 순열 자체를 맞힘(Jigsaw). TSI는 **한 자연 영상의 두 절반**과 그 내용 묘사를 묶는다 |
| 캡션 → 순서 QA | VISTA (2412.00927, 기존 캡션·외부 모델로 QA), Seq2Time (외부 캡션), Distilling VLMs on Millions of Videos (2401.06129, 외부 LLM), T3 | TSI는 **학습 대상 모델 자신의 묘사**만 사용(외부 LLM·캡셔너 없음) |
| 자기 생성 데이터로 자기 학습 | VideoSAVi (2412.00624, 자기 질문·자기 비평·DPO), Video-STaR (2407.06189), TPO (2501.13919, 자기 선호 데이터) | 이들은 정답이 구성상 정해지지 않는다(자기 비평·선호). TSI는 정답이 **위치로 확정** |
| 역재생 + 라벨 변환으로 학습 | **Retro-Actions** (Price, ICCVW 2019, 1909.09422): open↔close 등 동작 분류 클래스의 역재생 라벨 교환 증강. VideoQA 증강 제안 (2008.09849, 결과 없음). **CRPO** (2605.21988): 역재생·반전 반사실 RL, change/no-change 보상(정확한 답 매핑 없음) | Retro-Actions는 2019년 분류기(VLM 아님). CRPO는 RL, 바뀐 정답을 모름. TSI는 **같은 질문·반대 정답 쌍을 지도학습**으로, 정답이 구성상 확정 |
| 평가: 쌍·역재생 일관성 | TempCompass 충돌 영상, TimeBlind (2602.00288), MVP (Krojer et al. 2025, 최소 영상 쌍), AoTBench TDS | TSI의 학습 신호와 같은 원리를 평가에 쓰는 것들 |

**판정**: 개별 요소는 모두 선례가 있다. 네 요소를 이렇게 조합한 연구는 찾지 못했다
(자기 묘사 + 한 영상의 두 절반 + 위치 라벨 + 역재생 정답 반전 지도학습). → 방법 자체의 새로움은 **조합 수준(incremental)**.
더 강한 기여는 **발견**이다: 같은 예산에서 표현 수준 contrast(VT-Contrast)는 knowing↑ using↓, 분포 증류(TCD-SD)는 변화 없음,
답 수준 반사실 감독(TSI)은 using↑ — "시간 사용은 표현 정렬이 아니라 시간에 의존하는 정답으로 감독해야 생긴다".

**리뷰어가 요구할 비교** (같은 예산·같은 데이터에서):
1. 캡션 없는 순서 과제 (Visual Jigsaw식) → 큐에 추가: 앞뒤 절반 교환 여부 yes/no (swap control)
2. 이어 붙인 서로 다른 클립 순서 QA (Seq2Time/VECTOR식)
3. CRPO식 change/no-change RL (2B·6GB에서 RL은 비용 문제)
4. 역재생 반전 제거 ablation → 큐에 있음 (P8)

# 추가 점검 (2026-11-25, office-ff 제보, 원문 확인)
원문 확인 범위: arXiv 초록 페이지와 HTML 본문(ORDO는 앞부분 약 40%만 원문 그대로 읽음).

| 연구 | 확인한 내용 | 우리와의 관계 |
|---|---|---|
| **ORDO** (arXiv 2611.28097, 2026-11-17, Luan 외 9명) "Fine-Grained Motion Understanding in Video LLMs via Order-Dependent Supervision" | 합성 클립 4,000개를 쓴다. 여섯 가지 움직임 기본형으로 만든 절차적 커리큘럼이고, time-reversal pairing·같은 공간 범위·균일한 구간 분포를 맞췄다. LLM에 LoRA를 붙여 답 수준 목표로 학습하고, 실제 영상 2,140개(Video-MME, LVBench)로 자기증류 replay를 한다. 레시피는 500 step × 8 clip, lr 1e-4, LoRA r16(α=32)이고, attention·linear-attention·MLP 전부에 붙이며 비전은 고정한다. Table 1, Qwen3.5-9B, 3 seed: TOMATO +21.7±0.7, TVBench +5.6, MotionBench −2.3, TempCompass +5.6, 네 벤치마크 평균 +7.6, TOMATO 제외 평균 +3.0. 프레임을 섞어 같은 학습을 한 대조는 평균 +0.8이다. Qwen3-VL-8B TOMATO +13.8, Molmo2-8B +17.3, Qwen3.5-4B +19.4(1 seed). | **막 3의 움직임 학습과 가장 많이 겹친다.** 시간 반전 짝 지도로 움직임 성능을 올리는 방법 기여는 ORDO가 이미 했고, 훨씬 크다(우리 comp_v2 − tsi_norev는 TOMATO direction σ +4.7, 정답률로는 작다). 이득은 TOMATO에 집중되고 TOMATO를 빼면 +3.0이다. ORDO는 정답률을 보고, 우리는 단일 forward의 시간 반전 반응(σ)과 같은 예산 안의 통제 비교(표현 대비 vs TSI 이중 해리, 라벨 품질 효과)를 본다. 방법 새로움은 주장하지 않고, 측정과 진단을 기여로 둔다. |
| **T3** (arXiv 2410.06166, 2024-10-08, Lei Li 외 9명) "Temporal Reasoning Transfer from Text to Video" | 초록: Video LLM 시간 추론의 핵심 병목은 기반 LLM이 시간 개념을 어려워하는 데서 나온다(텍스트 시간 QA 성능이 낮음). 비디오 표현에는 작은 probe가 완벽히 맞힐 만큼 정보가 있다. 이미지-텍스트 데이터로 텍스트 시간 추론 과제를 합성해 학습하면, 비디오 없이 LongVA-7B TempCompass가 +5.3 오른다. (학회 표기는 초록 페이지에 없다. 기존 표의 "ICLR 2025"는 별도 확인이 필요하다.) | "지각은 되는데 잇지 못한다"(통합 논문)의 가장 가까운 선례다. T3는 병목을 LLM의 시간 개념에서 찾는다. 우리는 같은 모델이 부분(구간·장면)은 맞히고 조합만 못 한다는 것을 단일 forward와 분해 비교로 직접 보인다(H14 DnV, KTH 합성 80.5 vs 직접 71.2). "프레임 캡션을 글로 주면 순서 문제를 푼다"는 사실과 반대다. office-ff가 HTML §2로 확인한 바로는(직접 원문을 읽지는 않음), GPT-4o 프레임 캡션을 글로 줘도 Qwen2-7B·LLaMA3-8B가 Referring·Grounding·Order를 많이 틀리고, 시각 특징에 단 LSTM probe는 거의 완벽히 맞힌다. 그래서 결론이 "병목은 LLM"이다. 우리와 같은 방향의 선례이고, 차이는 다음과 같다: 같은 모델이 상태 질문에는 답한다는 것, 식 연산자로 조합하면 회복된다는 것(KTH 합성 80.5 vs 직접 71.2), 순서를 끄거나 뒤집는 대조, 움직임 영역, 실제 영상. ICLR 2025는 proceedings PDF가 있는 것까지 확인됐다(office-ff). |

# 채택 논문 비교표 (2026-12-02, 메인 표 후보)
사용자 결정(2026-12-02)에 따라 정한 기준:
- 직접 비교는 **학회 본 회의에 채택된**, 방법이 정립된 연구만 한다.
- 채택 근거는 arXiv Comments 필드 또는 학회 페이지다. 워크숍 논문과 채택 기록이 없는 논문은 뺀다.
- 수치는 모두 원문 표에서 같은 표의 "베이스 → 방법"으로 옮겼다.
- 채점 방식이 다르다. 우리는 보기 log-likelihood를 단일 forward로 계산하고, 다른 논문은 대부분 생성 후 파싱하거나 CoT를 쓴다. 그래서 절대 수치는 같은 모델·같은 프레임일 때만 비교한다.

## 표 A. 같은 모델·같은 프레임 (Qwen3.5-2B, 8프레임): 직접 비교 가능
| 행 | 출처 | TC-MC | TC-YN | TC-CM | Vino-T | Vino-V | Vino-G | TOMATO | macro |
|---|---|---|---|---|---|---|---|---|---|
| 베이스 (VT-Contrast 논문 보고) | EMNLP 2026 | 67.34 | 71.02 | 77.45 | 34.0 | 20.4 | 7.6 | 25.74 | 43.36 |
| VT-Contrast (논문 보고) | EMNLP 2026 | 70.00 | 74.97 | 80.17 | 41.2 | 25.0 | 11.4 | 31.47 | 47.74 |
| 　Δ (논문) | | +2.66 | +3.95 | +2.72 | +7.20 | +4.60 | +3.80 | +5.73 | **+4.38** |
| 베이스 (우리 측정) | 본 연구 | 67.47 | 70.65 | 78.44 | 36.40 | 22.00 | 7.80 | 27.16 | 44.27 |
| LM-only (NExT-QA 정답 SFT, seed 2개) | 본 연구 | 67.41 | 69.94 | 80.08 | 38.10 | 22.50 | 9.30 | 30.36 | 45.38 |
| TSI (tsn, seed 1–3) | 본 연구 | 68.59 | 73.64 | 80.53 | 48.67 | 22.40 | 12.33 | 30.32 | 48.07 ± 0.41 |
| 　Δ (우리 베이스 대비) | | +1.12 | +2.99 | +2.09 | **+12.27** | +0.40 | +4.53 | +3.16 | +3.79 |
| TSI + M (cam, seed 1–3) | 본 연구 | 70.06 | 74.06 | 80.86 | 48.60 | 25.60 | 13.67 | 33.00 | 49.41 ± 0.54 |
| 　Δ (우리 베이스 대비) | | +2.59 | +3.41 | +2.42 | **+12.20** | +3.60 | +5.87 | +5.84 | **+5.13** |

참고:
- 베이스가 논문 43.36, 우리 측정 44.27로 0.9점 다르다. 프로토콜 세부가 다르기 때문이다.
- 우리가 VT-Contrast를 재현했을 때는 성능이 오히려 내려갔다(λ = 1에서 macro 41.44). 위 논문 행은 논문 레시피의 결과다.
- TSI의 Δ에는 NExT-QA 정답 SFT의 몫이 섞여 있다.
  - TOMATO +3.16은 대부분 LM-only(+3.20)에서 온다.
  - Vino-T +12.27 중 TSI의 몫은 LM-only 대비 +10.57이다.

## 표 B. 다른 모델: 자기 베이스 대비 변화만 참고
| 방법 | 학회 | 학습 방식 | 모델 (프레임) | TempCompass | Vinoground (T / V / G) | TOMATO | 기타 |
|---|---|---|---|---|---|---|---|
| **T3** (2410.06166) | ICLR 2025 | 텍스트만 쓰는 시간 QA SFT (GPT-4로 생성) | LongVA-7B (32) | MC 55.9 → 61.2 (+5.3). 차원별: 순서 +11.6, 속성 변화 +16.4, 방향 +2.4, 속도 −0.4, 동작 −1.5 | – | – | Video-MME 52.6 → 55.0 (128f) |
| **ArrowRL** (2506.03340) | NeurIPS 2025 | GRPO + 역재생 보상 | Qwen2.5-VL-7B (≤16, Vino 4fps) | 73.8 → 75.5 (+1.7, MC·YN·CM 5,536문항 합산) | 46.2/31.4/16.4 → 48.8/42.4/27.2 (+2.6/+11.0/+10.8) | – | TVBench +1.5 |
| | | | Qwen2-VL-7B | 72.3 → 74.8 (+2.5) | 40.0/31.6/14.4 → 46.6/33.6/20.0 (+6.6/+2.0/+5.6) | – | TVBench +2.9 |
| | | | LLaVA-OV-7B (16) | 69.6 → 70.7 (+1.1) | 42.2/29.0/14.8 → 43.4/31.2/17.6 (+1.2/+2.2/+2.8) | – | NExT-QA 77.11 → 78.11 |
| **Video-R1** (2503.21776) | NeurIPS 2025 | CoT SFT + T-GRPO | Qwen2.5-VL-7B (16) | 72.2 → 72.6 (+0.4). 32f에서 72.6 → 73.2 | – | – | MVBench 57.4 → 62.7 |
| **TEMPLE** (2503.16929) | AAAI 2026 | 교란 영상의 자기 생성 DPO를 SFT 앞에 (DPO 25,540쌍 = 4단계 × 6,385, SFT LLaVA-Video 6만 개, ViT 학습) | Qwen2-VL-2B (≤64) | MC 베이스 64.6 / SFT 65.0 / TEMPLE 64.6 (베이스 대비 0.0, SFT 대비 −0.4) | T 26.4 / 27.4 / 28.0 (+1.6, SFT 대비 +0.6). V·G는 2B 자기 데이터 행이 없음 | – | Video-MME 55.2 / 54.6 / 55.1, MLVU 57.7 / 60.0 / 60.2 (논문 표 1) |
| | | | Qwen2-VL-7B | MC 69.6 / 70.8 / 71.4 (+1.8, SFT 대비 +0.6) | T 34.0 / 34.6 / 37.2 (+3.2, SFT 대비 +2.6) | – | Video-MME 60.4 / 60.7 / 61.0, MLVU 64.5 / 64.6 / 65.8 |
| | | | Qwen2.5-VL-7B (부록 표 5, 베이스 행 없음, SFT 대비) | MC 73.67 → 73.29 | 43.8/27.2/12.6 → 44.0/29.2/15.0 | – | 같은 모델의 표 2는 SFT 42.8/28.8/14.6 → TEMPLE 44.2/25.8/12.4로 서로 다르다 |
| **CounterVid / MixDPO** (2601.04778) | EMNLP 2026 | 생성한 반사실 영상으로 DPO | Qwen2.5-VL-3B (≤32) | MC 65.8 → 67.0 (+1.2), YN 68.4 → 69.6 (+1.2), CM 76.2 → 77.2 (+1.0) | – | – | NExT-QA MC 75.2 → 76.7 |
| | | | Qwen2.5-VL-7B | MC +0.5, YN +0.4, CM +4.0 | – | – | |
| **Visual Jigsaw** (2509.25190) | ICLR 2026 | GRPO로 섞은 클립 순서 맞히기 | Qwen2.5-VL-7B (16) | MC 71.77 → 73.10 (+1.33) | 12.60 → 15.20 (+2.6, 열이 하나뿐이라 세부 점수 불명, Group으로 추정) | 25.87 → 27.56 (+1.69) | TVBench +1.39, MotionBench +1.31 |
| **SynRL** (2603.17693) | CVPR 2026 | 합성 영상 CoT SFT + GRPO | Qwen3-VL-4B | – | 40.8 → 43.2 (+2.4, 세부 점수 불명) | 32.1 → 36.7 (+4.6) | TVBench +1.7, MVBench +1.7 |
| | | | Qwen3-VL-8B | – | 43.4 → 47.6 (+4.2) | 33.2 → 38.1 (+4.9) | |
| **VECTOR / MECoT** (2512.08979) | WACV 2026 | 서술 SFT + 추론 시 CoT | LLaVA-OV-7B (32) | 64.11 → 66.53 (+2.42) | – | – | MVBench +0.86 |
| **TAI** (2610.01595) | NeurIPS 2026 | 학습 없음(추론 시 보정) | Qwen2.5-VL-7B (16) | 73.4 → 75.6 (+2.2). 차원별: 순서 +3.9, 속성 +6.6, 방향 +2.3, 속도 +0.9, 동작 −1.7 | – | – | TVBench +2.0 |

뺀 논문:
- 채택 기록 없음: ORDO(2611.28097, 2026-12-02 사용자 결정), TimeWarp(2510.03955), CRPO(2605.21988), VistaDPO(2504.13122), TPO(2501.13919)
- 워크숍만: Temporal-RLT(2506.01908, NeurIPS 2025 워크숍 oral)
- 채택됐지만 우리 벤치마크 보고 없음: SPOD(ACM MM 2026)

## TSI의 위치 (2026-12-02 읽기)
- **같은 조건(표 A)**:
  - macro Δ는 TSI +3.79, VT-Contrast 논문 +4.38, TSI+M +5.13이다.
  - TSI가 앞서는 곳: Vino-T(+12.27 vs +7.20), Vino-G(+4.53 vs +3.80)
  - TSI가 뒤지는 곳: TC 세 형식, Vino-V(+0.40 vs +4.60), TOMATO(+3.16 vs +5.73)
  - TSI+M은 Vino-V(+3.60 vs +4.60)만 빼면 VT-Contrast 논문과 비슷하거나 앞선다.
- **다른 모델(표 B, 변화량만)**:
  - Vinoground Text: TSI +12.3이 채택 논문 범위(+1.2~+6.6)보다 크다. TSI의 가장 뚜렷한 강점이다.
  - Vinoground Video: TSI +0.4가 ArrowRL(+2.0~+11.0), TEMPLE(+2.0)보다 작다. TSI의 약점이다.
  - TempCompass: 채택 논문 대부분이 +0.4~+2.5다(T3만 +5.3이고, 순서와 속성 변화 차원에서 나온다). TSI MC +1.1은 중간 이하, TSI+M +2.6은 상위권이다.
  - TOMATO: Visual Jigsaw +1.7, SynRL +4.6이다. TSI +3.2는 대부분 LM-only 몫이고, TSI+M은 +5.8이다.
  - 2–4B 소형 모델에서는 TEMPLE 2B(MC 0.0, Vino-T +1.6), CounterVid 3B(+1.0~+1.2)보다 TSI의 변화량이 크다. 다만 베이스, 프레임, 채점이 모두 다르다.
- **같은 조건 재구현 후보**(리뷰어가 요구할 공정 비교):
  - TEMPLE: AAAI 2026이고 2B로 검증됐다. 자기 생성 데이터를 쓰고 외부 모델이 없어서 TSI와 가장 가까운 경쟁자다.
  - T3: ICLR 2025이고 텍스트만 쓴다. 생성 데이터가 공개됐는지 확인해야 한다.

---

# knowing 근거 원문 점검과 동시기 연구 (2026-12-04 20:40, 원문 HTML 확인, 일부는 요약 경유)
포지션("이미 안다, 쓰지 않을 뿐이다")의 근거가 우리 설정과 얼마나 맞는지 점검한다.

| 논문 (학회) | 모델 | "신호가 있다"를 보인 방법 | 데이터·과제 | 우리 설정과의 차이 |
|---|---|---|---|---|
| T3 (ICLR 2025) | LongVA-7B, VILA-8B | 1층 LSTM probe(hidden 128). 대상은 LLM에 들어가기 직전의 시각 토큰 임베딩이다(LLM hidden state 아님). 정확도 "대부분 > 90%"이고, 수치는 그림에만 있다 | 합성 영상: 사건 이어 붙이기(2·3개 순서), 모양·밝기 변화, referring, grounding | 입력 단계의 신호다. 결론은 "LLM이 시간 개념을 못 다룬다"이고, knowing-not-using이 아니다. 해법은 GPT-4로 만든 텍스트 시간 QA SFT다. 한계로 "강한 LLM에게는 너무 쉽다"를 적는다(우리 9B 결과와 같은 방향) |
| Before It Fades / TAI (NeurIPS 2026) | Qwen2.5-VL-7B, Qwen3-VL-8B, InternVL2.5-8B (+Molmo2-O-7B, Gemma4-12B) | probe가 아니다. last token에서 층별로 정방향과 역재생 hidden state의 차이 ‖h_fwd − h_rev‖/‖h_fwd‖를 잰다. 깊이 약 71%(Qwen2.5-VL L20)에서 정점이고 이후 약해진다. 공간 질문과 무관 질문 대조, attention knockout 인과 검정을 함께 한다 | TempCompass에서 역재생하면 정답이 뒤집히는 예/아니오 50쌍(우리 σ 홀수 문항과 같은 논리) | 가장 가깝다. 다만 "차이가 있다"는 보였지만 "읽어 낼 수 있다(선형 decodable)"는 보이지 않았다. 개입은 학습 없는 주입이다(1.3–1.7배 forward, 모델별 β). TempCompass 73.4→75.6, TVBench 44.6→46.6, AoTBench 54.5→57.7. 학습 방법 ArrowRL과 비슷하고 쌓으면 더해진다 |
| SPOD (ACM MM 2026) | Qwen2.5-VL-7B, VideoLLaMA2-7B, Video-LLaVA-7B (+72B) | 기하 분석: 프레임 구별도 분산, 프레임 간 차이의 SVD. 순서·방향을 예측하는 probe도, 억눌림 지표도 없다 | 환각 벤치(VidHalluc, EventHallusion, VideoMMMU) | 우리 벤치와 다르고 역재생 대조도 없다. 근거로는 가장 약하다 |
| Map the Flow (ICLR 2026) | LLaVA-NeXT-7B-Video-FT 등 | attention knockout과 logit lens. 프레임 간 상호작용은 초중반층, 시간 개념은 중간층 이후에 형성된다 | TVBench 5개 과제(action antonym·sequence, scene transition, moving direction, object count) | "어디서 형성되는가"를 보인다. 쓰지 않는다는 주장은 아니다 |

**정리**
- 신호는 시각 토큰(T3)과 중간층 activation(TAI, Map the Flow)에 있다. 출력 직전에 약해진다(TAI).
- 우리 모델(Qwen3.5)과 우리 문항에서 "선형으로 읽힌다"를 보인 연구는 없다.
- knowing은 인용으로 전제하되, 같은 모델·같은 문항에서 최소한의 재확인이 있으면 단단해진다. 후보는 TAI식 층별 프로파일과 정점층 선형 probe다.

**동시기 연구 (arXiv만, 비교 대상 규칙상 제외. 새로움 판단에는 반영한다)**
- TemporalJudge, "From Knowing to Judging Temporal Relations in Video LLM-as-a-Judge via Self-Generated Comparisons" (2611.41711, 2026-11-30, KAIST, 학회 미기재)
  - 방식: base 모델이 직접 쓴 구간 묘사(3구간)를 쓰고, 순서 라벨은 구성상 정해진다. 순열 negative와 content negative를 쓴다. LoRA r64, 순위 손실이다.
  - 프레임은 "knowing vs judging"이다. QA에서 순서를 맞혀도 단독 주장 판정은 틀린다. hidden state 선형 probe AUC는 0.62다.
  - 역재생하면 order AUC가 우연 수준 아래로 내려가는 대조가 있다.
  - 목적은 judge 점수다. QA는 오르지 않는다(TempCompass MC 74.11→71.96, NExT-QA −0.72).
  - **TSI와 데이터 구성 원리가 거의 같다.** 차이는 세 가지다. 우리는 QA 단일 forward의 시간 사용(σ)을 올리고, 보류 벤치로 일반화하며, VT-Contrast와 이중 해리를 보이고, 2B와 9B 규모를 비교한다.
- 자기 생성 데이터 학습 계열의 학회 확인 결과:
  - Video-STaR(ICLR 2025): 기존 라벨로 자기 답을 걸러 재학습한다.
  - VideoSAVi(COLM 2025): 자기 비평으로 선호 쌍을 만든다.
  - TPO(2501.13919): 학회 미확인.
