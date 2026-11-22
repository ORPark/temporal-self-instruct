# VT-Contrast 재현과 개선 — 계획, 가설, 판정 기준 (결과 보기 전에 작성)

작성: 2026-11-22. 대상 논문: *The Shape of Time: Video-Token Contrast for Temporal Understanding in VideoLMs* (Shi et al., EMNLP 2026, arXiv 2609.04110).

## 0. 이 컴퓨터에서의 설정 (모든 비교 대상에 동일하게 적용)

| 항목 | 값 | 논문/공식 코드와의 차이 |
|---|---|---|
| 모델 | **Qwen3.5-2B** (fp16, 6GB GPU에 학습 가능한 최대 크기) | 논문은 0.8B/2B/4B. 4B는 fp16 가중치만 8.7GB라 GTX 1060 6GB에 올라가지 않음. 4-bit로 양자화하면 모델 자체가 달라져서 제외 |
| 미세조정 | LoRA r=16, α=32, dropout 0.05. LLM의 모든 선형층(DeltaNet in_proj_qkv/in_proj_z/out_proj, attention q/k/v/o, MLP gate/up/down) | 공식 코드 기본값은 full FT, 옵션은 LoRA r=8 |
| 비전 인코더 | 고정(frozen), slot 단위 특징을 미리 계산해 캐싱 | 동일(LoRA가 LLM에만 붙음) |
| 학습 데이터 | NExT-QA (LLaVA-Video-178K 0–30초 서브셋, MC+OE) | 논문은 SSv2(gated, Qualcomm 라이선스라 사용 불가) |
| 프레임 | 학습·평가 모두 균등 8프레임(구간 중앙), H×W ≤ 360×360 | 논문은 lmms-eval 기본값(FPS 샘플 후 상한) |
| 평가 방식 | 보기마다 log-likelihood를 계산해 최댓값 선택, thinking 끔. 생성 출력의 형식이 맞는지(첫 토큰이 유효한 보기인지)도 따로 기록 | 논문은 greedy 생성 후 파싱 |
| 벤치마크 | TempCompass(MC, Y/N, Caption Matching), Vinoground(Text, Video, Group, 쌍 단위), TOMATO | TempCompass Captioning은 GPT-3.5 채점이 필요해서 제외 |

같은 프로토콜 안에서의 **상대 비교**가 목적이다. 절대 수치를 논문 표와 직접 비교하지 않는다.

## 1. 선행연구(VT-Contrast)가 놓쳤을 수 있는 지점 — 가설

**H1. 내용 지름길 (last-slot content shortcut).** 표현은 *마지막 slot* 토큰의 평균이다. 순열 negative가 마지막 자리에 다른 slot을 데려오면, 마지막 slot 토큰의 *내용 자체*가 바뀐다. 그러면 시간 순서를 전혀 통합하지 않아도 anchor와 구분된다. 8프레임 = 4 slot에서 hard range(역전 비율 ≤ 0.5)의 순열은 14개이고, 그중 9개(64%)가 마지막 slot을 바꾼다. 마지막 slot이 그대로인 순열(5개)만이 "앞쪽 이력이 어떤 순서였나"를 마지막 토큰에 담도록 강제한다.
- 예측 H1a (학습 없이 진단): 베이스 모델에서, Kendall 거리가 같을 때 마지막 slot이 바뀐 negative가 안 바뀐 negative보다 1−cos가 훨씬 크다(2배 이상).
- 예측 H1b (학습): negative를 "마지막 slot 고정" 순열로만 구성하면(history-only), 논문 방식과 비교해 시간 차원 하위셋에서 같거나 더 좋다.

**H2. 표현과 답의 간극 (representation–readout gap).** 손실은 비디오 토큰 표현만 바꾼다. 답은 질문 토큰이 그 표현을 읽어서 만든다. 논문은 표현 공간이 분리됐다는 것(Fig. 4)만 보였고, *답 분포*가 순서에 민감해졌는지는 보이지 않았다.
- 예측 H2a: VT-Contrast 후 표현 분리(1−cos)는 크게 늘지만, 답 수준의 순서 민감도(원본 영상과 역재생 영상 사이 보기 분포의 변화)는 적게 는다.
- 예측 H2b: 답 수준 contrast를 넣으면(시간 의존 질문에서 정답 log p가 순서를 섞은 영상보다 원본 영상에서 margin 이상 높도록) 벤치마크로 더 잘 전이된다.

**H3. 학습 없는 대안과 비교하지 않음.** 같은 반사실(순서를 섞은 영상) 아이디어를 추론 시점에 쓰는 temporal contrastive decoding, 즉 `s(V) − α·s(V_perturbed)`와 비교하지 않았다.
- 예측: 베이스 모델에 TCD를 적용하면 Vinoground, TempCompass direction/order가 오르고 action(정적 차원)은 떨어진다. α는 테스트셋에서 고르지 않고 {0.5, 1.0}으로 미리 고정한다.

**H4. 통계적 신뢰도.** 논문은 seed 1회 결과만 보고했다. Vinoground(500쌍)와 TempCompass 하위과제에서 1~3pt 차이는 잡음 범위일 수 있다. 모든 비교에 paired bootstrap 95% CI와 McNemar 검정을 붙인다.

**H5. 정적 문항 희석.** 벤치마크에는 정적 문항(TempCompass action 등)이 섞여 있다. VT-Contrast의 이득이 정말 시간 이해에서 나온다면, direction/order/speed/attribute_change에 몰리고 action에서는 없어야 한다. 논문은 차원별로 나눠 보지 않았다.

## 2. 실험 순서

1. **E0 베이스라인** (학습 없음): Qwen3.5-2B를 원본/역재생/셔플 세 조건으로 평가 → H3(TCD), H5(차원별), 답 수준 순서 민감도의 기준선.
2. **E1 진단** (학습 없음): 베이스 모델에서 slot 순열 23개 전부에 대해 last-slot 표현의 cos 측정 → H1a.
3. **E2 학습**: 동일한 데이터·step·seed·LoRA에서 손실만 바꾼다.
   - (a) LM-only (λ=0)
   - (b) VT-Contrast 재현 (hard range (0, 0.5], τ=0.1, λ=0.1, layer 21–24, last-slot 평균 풀링, positive = 마지막 아닌 slot 하나 drop)
   - (c) history-only negatives (H1b)
   - (d) 답 수준 contrast (H2b)
4. **E3**: 모든 모델에 대해 동일 평가 + TCD 결합.
5. 결과를 보고 다음 가설을 세운다(반복).

## 3. 판정 기준 (미리 고정)

- 헤드라인 지표 7개: TempCompass MC/YN/CM, Vinoground Text/Video/Group, TOMATO. 이 7개의 단순 평균을 **macro**라 부른다.
- "A가 B보다 낫다"의 조건: macro 차이 > 0 이면서, paired bootstrap(문항 재표집, Vinoground는 쌍 단위 재표집, 2000회) 95% CI가 0을 포함하지 않는다. 둘 중 하나라도 어긋나면 "차이 없음"으로 적는다.
- 시간 하위셋 = TempCompass의 direction + order + speed + attribute_change (MC/YN/CM 합산). 정적 하위셋 = action.
- 예측이 틀리면 틀렸다고 적는다. 실패 샘플은 직접 읽어서 기록한다.
