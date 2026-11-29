# 4. 지표, 통계, 판정 기준

이 연구는 두 가지를 따로 잰다. 하나는 **정확도**(얼마나 맞히나)이고, 다른 하나는 **시간 사용**(답이 영상의 시간 순서에 따라 바뀌나)이다. 이 문서는 두 지표의 정의, 통계 방법, 단계별 판정 기준을 정리한다.

## 4.1 정확도와 macro

- TempCompass MC/YN/CM과 TOMATO: 문항 정확도(%).
- Vinoground Text/Video/Group: **쌍 단위** 점수(%). 한 쌍의 두 문항을 모두 맞혀야 1이다([03_benchmarks.md](03_benchmarks.md) 3.3).
- **macro** = 위 7개 지표의 단순 평균(`src/vtc/analysis.py: headline`).
- 기본 예측은 원본 영상의 보기 점수 argmax다(`predict(rule="orig")`). 디코딩 방법은 같은 점수에 다른 규칙을 적용한다.

## 4.2 통계: paired bootstrap

- 두 모델(또는 규칙)을 **같은 문항**에서 비교한다. 문항마다 정답 여부의 차이를 구하고, 문항을 복원 추출(2,000회)해 차이의 95% 구간을 얻는다(`analysis.paired_bootstrap`).
- Vinoground는 쌍(4문항)을 한 단위로 재표집한다. 지표가 쌍 단위이기 때문이다.
- macro의 구간은 재표집마다 7개 지표 차이의 평균을 다시 계산해 얻는다.
- "A가 B보다 낫다" = 차이 > 0이고 **CI 하한 > 0**이다. CI가 0을 포함하면 "차이 없음"으로 적는다.
- 여러 seed를 묶을 때(15단계, `scripts/judge_seeds.py`): seed별 paired 차이를 평균하고, **모든 seed에서 같은 문항 표본**을 함께 재표집해 CI를 낸다.

## 4.3 σ 규칙: 역재생하면 답이 어떻게 바뀌어야 하나

`src/vtc/sigma_rules.py`는 정답 라벨이나 영상을 보지 않고 **보기와 질문 텍스트만으로** 역재생 사상 σ를 정한다. 결과를 보기 전(2026-11-23 15:10)에 고정했다.

**텍스트 시간 반전 R(text)**
1. `from A to B` → `from B to A` (순서만 바꾸고 단어는 바꾸지 않는다. 둘 다 하면 두 번 뒤집힌다)
2. `A, then B` / `A and then B` / `first A, then B` → `R(B), then R(A)`
3. `A before B` → `R(B) before R(A)`, `A after B` → `R(B) after R(A)`
4. 그 밖에는 **시간-홀수 반의어 사전**으로 단어를 바꾼다. 예: left↔right, up↔down, clockwise↔counterclockwise, rising↔falling, increasing↔decreasing, growing↔shrinking, opening↔closing, towards↔away from, zoom in↔zoom out, entering↔leaving, appearing↔disappearing, filling↔emptying, assembling↔disassembling, putting on↔taking off, picking up↔putting down, pushing↔pulling 등
   - 속도, 개수, 색, 물체 이름 같은 시간-짝수 단어는 사전에 일부러 넣지 않았다.

**σ 만들기**
- 보기 j에 대해, R(보기 j)를 정규화한 문장이 보기 k와 같으면 σ[j] = k다. R이 보기를 바꾸지 않으면 σ[j] = j다.
- 어떤 보기의 역상이 보기 안에 없으면 그 문항은 **무효**(σ 없음)로 측정에서 뺀다.
- Yes/No 문항은 R이 질문 텍스트를 바꾸면 σ = 교환(yes↔no), 아니면 항등이다.

**예시**
아래는 `outputs/sigma/rules_v2.jsonl`의 실제 값이다.
| 문항 (qid) | 보기 | σ |
|---|---|---|
| TC MC attribute_change (mc935) | A. decreasing / B. staying constant / C. increasing | [2, 1, 0]: A↔C, B는 그대로 |
| TOMATO rotation (to709) | A. Clockwise then counter-clockwise / B. Clockwise throughout / C. Counter-clockwise then clockwise / D. Counter-clockwise throughout / E. No rotation | [0, 3, 2, 1, 4]: B↔D. **A와 C는 고정점**("CW then CCW"를 뒤집으면 "CCW의 반대 then CW의 반대" = 다시 "CW then CCW"), E는 그대로 |
| TC YN order (yn300) | "Do the dolphins swim towards the shore, followed by getting fed with fish?" | [1, 0]: "towards"가 바뀌므로 yes↔no 교환 |
| TC MC action (mc475) | A. swimming and taking bath / B. swimming and drinking / C. eating and drinking | [0, 1, 2]: 항등(시간-짝수) |
| TC MC direction (mc809) | A. Taking a left turn / B. Going straight / C. Taking a right turn / D. Going backward | **무효**: "backward"의 역상 "forward"가 보기에 없다. 측정에서 빠진다 |
| TC MC order (mc651) | A. A bird flying onto the back of a hippo / … (사건 네 개) | **무효**: "What event happens first"는 보기 단위 반전으로 표현되지 않는다 |

**버전**
- **v1**(`outputs/sigma/rules.jsonl`): 2026-11-24 이전의 모든 수치가 이 버전이다.
- **v2**(`outputs/sigma/rules_v2.jsonl`): "counter-clockwise / anti-clockwise" 표기를 하나로 합쳤다. v1에서는 이 표기 차이 때문에 TOMATO rotation 286문항이 전부 무효였다. v1과 v2가 다른 문항은 TOMATO rotation 286개와 TempCompass direction 18개뿐이다.
- 측정 범위(v2, Vinoground Video 제외): **시간-홀수 2,408문항, 시간-짝수 3,170문항**. v1에서는 홀수가 2,104문항이었다.

**알려진 한계**
- 사전에 없는 시간-홀수 표현은 "항등"으로 오판된다. 위험이 비대칭이라, 홀수를 짝수로 오판하면 순서 신호가 지워진다.
- TC yn/speed 일부 문항("same speed as", "fast-forward")은 역재생해도 답이 바뀌지 않아야 하는데 σ = 교환으로 잡힌다(14단계 R 판정에서 발견). 규칙은 동결했으므로 고치지 않고 주의만 남겼다.

## 4.4 시간 사용 지표

원본 영상의 답을 po, slot 역재생 영상의 답을 pr이라 하자(둘 다 보기 점수 argmax).

| 지표 | 정의 | 뜻 |
|---|---|---|
| **σ 반응** (홀수 hit) | 시간-홀수 문항에서 pr = σ(po)인 비율 | 역재생에 맞게 답이 바뀐 비율. 베이스 26.8%(v1) |
| **짝수 유지율** | 시간-짝수 문항에서 pr = po인 비율 | 무작정 답을 바꾸지 않는가(안전 지표). 베이스 88.7% |
| **moved hit** | 홀수 문항에서 σ(po) ≠ po이고 pr = σ(po)인 비율 | 원본 답이 실제로 옮겨져야 하는 경우에 맞게 옮긴 비율. **순서 사용의 순수한 부분** |
| **고정점 hit** | σ(po) = po이고 pr = po | 순서를 안 봐도 생기는 hit |
| **stay** | σ(po) ≠ po인데 pr = po | 순서를 참조하지 않음 |
| **wrong move** | σ(po) ≠ po이고 pr ∉ {po, σ(po)} | 순서를 쓰지만 틀리게 씀 |

**왜 moved hit인가 (14단계 G 분석에서 발견)**: TOMATO rotation의 σ hit은 거의 전부 고정점 hit이었다(moved hit 0~2%). G 방법의 "움직임 σ +2.38"은 고정점 보기("CW then CCW")를 더 자주 고른 결과였다. 그래서 15단계 판정은 moved hit을 쓴다.

**15단계 분석의 핵심 숫자** (lm → tsi_norev, v2)
- moved hit 전체: 17.6 → 26.4. TSI 효과는 진짜다.
- 실패 문항은 대부분 **stay**이고 wrong move는 거의 0이다. 순서를 쓸 때는 맞게 쓰고, 대부분은 아예 안 쓴다.

**초기 지표 (참고)**: 답 수준 순서 민감도로 원본과 역재생 보기 분포의 Jensen–Shannon 거리(JS)와 "답이 바뀐 비율"(flip)도 썼다. σ를 쓰지 않는 단순 민감도라서 올바른 방향인지는 알 수 없다.

## 4.5 학습 중 지표

- `outputs/train/<run>/log.jsonl`에는 5 step마다 각 손실 항(lm, tsi, cam, sp, con 등)의 창 평균이 기록된다.
- **판단 토큰 손실**(`scripts/count_aux.py`): 보조 QA 손실은 정답 토큰 3개(`답`, `<|im_end|>`, 줄바꿈)의 평균이다. 창 평균 × 3을 판단 토큰 손실로 보고, 구간(1–50, 51–100, 101–150 step)별로 표본 수 가중 평균한다.
  - 우연 수준은 ln 2 = 0.693이다(2지선다). 이 값 근처에 머물면 "학습되지 않음"이다.
  - 예: tsi_norev의 TSI 판단 손실은 0.669 → 0.294 → 0.285로 학습된다. comp_v2의 움직임 QA는 0.84 → 0.60 → 0.78로 학습되지 않았다.

## 4.6 단계별 판정 기준 (모두 결과 전에 고정)

| 단계 | 비교 | 통과 조건 |
|---|---|---|
| 초기 (E2, H15) | 처리 vs LM-only | macro 차이 > 0이고 CI 하한 > 0 |
| P7–P11 (TSI 검증) | 가설별 | 로그의 각 사전 등록 참조. 예: P11 "swap < TSI: 홀수 σ −5pt 이상 또는 macro CI < 0" |
| 4단계 (움직임 라벨) | comp vs 같은 seed tsi_norev | 움직임 σ(v2) ≥ 기준 +5pt, macro ≥ 기준, dev ≥ 기준 −1pt. **2 seed 모두** 통과 |
| 14단계 (TSI+) | arm vs 같은 seed tsi_norev | 사용 개선: 홀수 σ(v2) ≥ +3pt이고 CI 하한 > 0. 또는 성능 개선: macro CI 하한 > 0. 안전 조건: 짝수 유지 ≥ −3, dev ≥ −1, 사용 개선으로 통과할 때는 macro ≥ −0.5. seed 1234에서 미달이면 확정 미달. F부터는 홀수 σ 대신 moved hit |
| 15단계 (진행 중) | arm vs 같은 seed tsn (seed 1, 2, 3) | 사용 개선: moved hit 묶음 CI 하한 > 0이고 세 seed 모두 > 0. 성능 개선: macro 묶음 CI 하한 > 0이고 세 seed 모두 > 0. 안전 조건: 짝수 유지 묶음 ≥ −3, dev 묶음 ≥ −1, 사용 개선으로 통과할 때는 macro 묶음 ≥ −0.5 |

판정 스크립트:
- `scripts/judge_comp.py --pair T:B [--dev Tdev:Bdev] --out ...`: 같은 seed 두 run. 홀수 σ(v1, v2), moved hit, 움직임 부분집합, 짝수 유지, macro, dev를 출력한다.
- `scripts/judge_seeds.py --pair T1:B1 --pair T2:B2 --pair T3:B3 --dev ... --out ...`: seed 묶음 판정. 미리 정한 하위 집단(움직임 영역, 사건 영역, 카메라 문항, 물체 움직임 문항)도 출력한다.

## 4.7 MoDirect 분해: 시간 부분과 편향 부분

KTH 좌우 2지선다에서 d = log p(Left) − log p(Right)를 원본(d_o)과 역재생(d_r)으로 잰다.
- **시간 부분** r = 정답 부호 × (d_o − d_r) / 2: 시간 방향에 따라 뒤집히는 몫
- **편향 부분** b = (d_o + d_r) / 2: 방향과 무관하게 Left를 선호하는 몫

정확도가 올라도 b만 움직였다면 시간 사용이 아니다. 예를 들어 TSI의 KTH 이득은 r이 크게 늘었고(시간 사용), comp_v2의 추가 이득은 대부분 b였다(편향 이동).

## 4.8 순서 진단 probe: 영상 성분과 순서 무관 성분 (14단계)

`scripts/probe_order.py`. TSI 캡션 쌍(c1이 먼저)마다 두 형식으로 margin을 잰다.
- **D 형식**(서술): S(y) = 답 뒤 모든 토큰의 log-prob 합. margin = S("First, c1. Then, c2.") − S("First, c2. Then, c1."). 질문은 `Describe what happens in this video, in order.`
- **Q 형식**(yes/no): s(x, y) = lp("yes") − lp("no"), 질문은 `Does "x" happen before "y" in this video?\nAnswer yes or no.`. margin = s(c1, c2) − s(c2, c1)

원본(orig)과 slot 역재생(rev) 영상에서 각각 잰 뒤 나눈다.
- **영상 성분** v = (orig − rev) / 2: 영상 순서에서 오는 부분
- **순서 무관 성분** t = (orig + rev) / 2: 텍스트만으로 생기는 선호(지름길)
- cons = 원본에서 > 0이고 역재생에서 < 0인 비율

이것으로 "학습 형식에서 순서를 잘 읽는 것이 영상 덕분인가, 텍스트 지름길인가"를 가른다. 14단계에서는 영상 성분이었고(지름길 아님), 학습 영역 안의 순서 읽기가 벤치마크로 옮겨 가지 않는 것이 문제였다.

## 4.9 지각-조합 격차 (자매 저장소)

[ORPark/sparse-motion-research](https://github.com/ORPark/sparse-motion-research)의 분석이다. 모델에게 장면(slot)마다 상태를 따로 묻고, 그 판독을 규칙(연산자)으로 합쳐 답을 만든다(합성 답). 이것을 영상 전체를 보고 바로 답하게 한 것(직접 답)과 비교한다.
- **격차** = 합성 답 정확도 − 직접 답 정확도.
- 격차가 크면 "부분 상태는 지각하는데 조합을 못 한다"는 뜻이다(perceive states, fail to compose).
- TSI는 Vinoground에서 이 격차를 +5.50 좁혔다(직접 답만 오르고 판독은 그대로).
