# 실험 로그 (시간순, 결과 그대로)

## E1. H1a 진단 — 베이스 모델의 last-slot 표현 (2026-11-22 19:32)
설정: Qwen3.5-2B 베이스, TempCompass 영상 150개, 8프레임 = 4 slot, 표현 = layer 21–24 출력의 last-slot 토큰 평균, 순열 23개 + drop-one positive 3개 전부.

| 구분 | 1−cos (anchor 대비) | n |
|---|---|---|
| positive (마지막 아닌 slot 하나 drop) | 0.0029 | 450 |
| negative, 마지막 slot 고정 (history-only) | 0.0027 | 750 |
| negative, 마지막 slot 변경 | 0.0455 | 2700 |

Kendall 거리별: hist kn=0.167/0.333/0.5 → 0.0014/0.0033/0.0041, cont kn=0.167…1.0 → 0.030…0.056.

| negative 풀 | 크기 | 베이스 InfoNCE (τ=0.1) | 우연 수준 ln(n+1) | P(positive가 모든 negative보다 가까움) |
|---|---|---|---|---|
| hard (0,0.5] (논문) | 14 | 2.535 | 2.708 | 0.00 |
| history-only | 5 | 1.793 | 1.792 | 0.00 |
| content-changed ∩ hard | 9 | 2.011 | 2.303 | 1.00 |

**판정: H1a 지지** (예측 "2배 이상" → 실제 16.9배, 같은 Kendall 거리에서 22배).
- 베이스 표현은 이력 순서 정보를 거의 갖고 있지 않다(history 풀 손실 = 우연 수준).
- 논문 hard 풀의 9/14는 학습 전부터 내용만으로 풀린다.

## E2/E3 예측 (결과 보기 전, 2026-11-22 19:40 작성)
공통 학습 설정: NExT-QA 1,200샘플(150 step × accum 8), LoRA r16, lr 1e-4 cosine, seed 1234, fp16 + GradScaler.
contrast 변형은 모두 stop-grad view(anchor에만 gradient), M=4, τ=0.1, λ=0.1, layer 21–24. 정확한 gradient(GradCache)는
샘플당 약 20초라 본 비교에서 제외하고, 근사 확인용으로 따로 남긴다.

| 비교 | 예측 |
|---|---|
| TCD(rev) on base vs base | 시간 하위셋 +, action(정적) ≈ 또는 −, macro + |
| LM-only vs base | macro +1~3 (형식·도메인 적응) |
| VT-Contrast vs LM-only | macro +0~1, 95% CI가 0을 포함할 가능성이 높음 (H4) |
| AoT 보조 QA vs LM-only | TempCompass direction/order, TOMATO direction에서 + |
| history-only vs VT-Contrast | 같거나 + (H1b) |
| frame-level negative vs VT-Contrast | direction(역재생 유형)에서 + (H6) |

## E0 (부분). 베이스 + TCD — TempCompass (2026-11-22 20:05)
| 방법 | MC | Y/N | CM | 시간 하위셋 | action |
|---|---|---|---|---|---|
| 베이스 (본 프로토콜, 8f) | 67.47 | 70.65 | 78.44 | 65.98 | 92.50 |
| 논문 Qwen3.5-2B 8f (참고) | 67.34 | 71.02 | 77.45 | – | – |
| TCD(rev, α=0.5) | 69.81 | 72.89 | 80.71 | 68.90 | 92.50 |
| TCD(rev, α=1.0) | 70.57 | 73.58 | 81.24 | 69.99 | 91.69 |
- 본 프로토콜의 베이스 수치가 논문 표와 ±1pt 이내로 맞는다 → 평가 파이프라인 검증.
- 답 수준 순서 민감도(원본 vs slot 역재생): 시간 문항 flip 22.4%, JS 0.048 / 정적 문항 flip 1.8%, JS 0.002.
- CM은 생성 첫 토큰이 보기 라벨인 비율이 33%(나머지는 캡션 내용으로 바로 답함). likelihood 채점이라 정확도에는 영향 없음.

## E0 (최종). 베이스 + TCD(slot 역재생) — 전체 (2026-11-22 21:16)
| 방법 | TC-MC | TC-YN | TC-CM | Vino-T | Vino-V | Vino-G | TOMATO | macro |
|---|---|---|---|---|---|---|---|---|
| 베이스 | 67.47 | 70.65 | 78.44 | 36.40 | 22.00 | 7.80 | 27.16 | 44.27 |
| TCD α=0.5 | 69.81* | 72.89* | 80.71* | 44.40* | 20.00* | 8.80 | 28.30* | 46.42* |
| TCD α=1.0 | 70.57* | 73.58* | 81.24* | 47.80* | 20.00 | 10.20* | 29.25* | 47.52* |
| 논문 2B 베이스 8f (참고) | 67.34 | 71.02 | 77.45 | 34.0 | 20.4 | 7.6 | 25.74 | – |
| 논문 VT-Contrast 2B 8f (참고, 학습함) | 70.00 | 74.97 | 80.17 | 41.2 | 25.0 | 11.4 | 31.47 | – |
\* paired bootstrap 95% CI가 0을 포함하지 않음. macro 차이: α=0.5 +2.14 [+1.5, +2.8], α=1.0 +3.25 [+2.4, +4.1].

- **H3 지지**: 학습 없는 TCD가 7개 중 6개 지표에서 유의하게 개선. 이득은 시간 차원(attribute +9.0, order +3.6, direction +3.5)에 몰리고 action은 92.5→91.7.
- **Vino-Video만 하락**: 베이스가 Video 질문의 91.9%를 "A(앞 구간)"로 답함(정답 중 A는 48.2%) → 위치 편향. 이어 붙인 영상을 통째로 역재생하면 구간 위치가 바뀌어 TCD가 시간 정보가 아닌 위치 선호를 뺀다.
