# 3. 벤치마크: 무엇을 요구하는가

헤드라인 평가는 시간 이해 벤치마크 세 개(TempCompass, Vinoground, TOMATO)다. 여기에 일반 영상 QA 안전 지표(NExT-QA dev)와 보조 평가(MVBench 일부, MoDirect, 움직임 질문 직접 평가)가 있다. 아래 예시는 모두 실제 문항을 우리 프로토콜의 입력 그대로 옮긴 것이다(질문 끝의 지시문 포함).

공통 프로토콜(모든 방법에 동일):
- 8프레임 균등 추출, H×W ≤ 360², slot 4개, 시스템 프롬프트 없음, thinking 끔.
- 보기마다 log-likelihood를 계산해 최댓값을 고른다(생성 후 파싱하지 않음).
- 원본(`orig`)과 slot 역재생(`rev`) 두 조건을 평가한다. 시간 사용 지표는 이 둘의 비교로 계산한다.

## 3.1 헤드라인 지표 7개와 macro

| 벤치마크 | 지표 | 문항 수 | 단위 |
|---|---|---|---|
| TempCompass | MC 정확도 | 1,580 | 문항 |
| TempCompass | Yes/No 정확도 | 2,453 | 문항 |
| TempCompass | Caption Matching 정확도 | 1,503 | 문항 |
| Vinoground | Text score | 500쌍(문항 1,000) | 쌍 |
| Vinoground | Video score | 500쌍(문항 1,000) | 쌍 |
| Vinoground | Group score | 500쌍 | 쌍 |
| TOMATO | 정확도 | 1,484 (영상 있는 문항) | 문항 |

**macro** = 위 7개의 단순 평균이다. 베이스 모델은 44.27이다.

---

## 3.2 TempCompass — 시간 차원 다섯 가지를 세 가지 형식으로

**무엇을 재나**: 같은 영상에 대해 시간 측면을 다섯 가지 **차원**으로 나눠 묻는다. 영상 410개, 문항 5,536개다. 정적 대조군(action)이 함께 있어서 "시간 문항만 좋아졌는가"를 확인할 수 있다.

| 차원 | 묻는 것 | 시간 필요 여부 |
|---|---|---|
| action | 무슨 동작인가 | 정적 (한 장으로도 풀림) |
| speed | 빠르기, 슬로모션 여부, 두 대상의 속도 비교 | 시간 필요, 역재생에는 대부분 불변 |
| direction | 움직임·카메라 방향, 회전 방향 | 시간 필요, 역재생하면 반대 |
| order | 사건의 순서 | 시간 필요, 역재생하면 반대 |
| attribute_change | 상태 변화(커진다, 색이 바뀐다 등) | 시간 필요, 역재생하면 반대 |

시간에 따라 답이 갈리도록 영상 변형도 포함되어 있다. id에 `_reverse`가 붙은 영상은 원본을 거꾸로 튼 영상이고, `_concat_*`는 두 영상을 위아래로 붙여 속도를 비교하게 만든 영상이며, `A_B_0` 형태는 서로 다른 영상 두 개를 이어 붙인 것이다.

### 형식 1: Multi-choice (MC, 1,580문항)
질문 끝에 `Please directly give the best option:`를 붙이고 보기 글자(A/B/C/D)를 채점한다.

```
[direction, 영상 1024867412_reverse, 정답 A]
What direction is the car driving?
A. Taking a left turn
B. Going straight
C. Taking a right turn
D. Going backward
Please directly give the best option:
```
```
[order, 영상 1091090295, 정답 A]
What event happens first in the video?
A. A bird flying onto the back of a hippo
B. A bird flying away from the back of a hippo
C. A hippo pokes its head out of water
D. A hippo puts its head into water
Please directly give the best option:
```
```
[speed, 영상 1062609286_concat_0, 정답 C]
What can be said about the speed at which the battery charge above is increasing?
A. faster than the battery charge below
B. slower than the battery charge below
C. at an equal speed as the battery charge below
Please directly give the best option:
```
```
[attribute_change, 영상 1062609286_reverse, 정답 A]
What is happening to the battery charge?
A. decreasing
B. staying constant
C. increasing
Please directly give the best option:
```
```
[action, 영상 1069338034, 정답 C]
Which action is observed in the video?
A. swimming and taking bath
B. swimming and drinking
C. eating and drinking
Please directly give the best option:
```

### 형식 2: Yes/No (YN, 2,453문항)
질문 끝에 `Please answer yes or no:`를 붙이고 `yes/Yes`와 `no/No`를 채점한다.
```
[order, 정답 yes]   Do the dolphins swim towards the shore, followed by getting fed with fish?
[direction, 정답 yes]   Is the child turning towards the man?
[attribute_change, 정답 no]   Is the background transforming into pink?
[speed, 정답 yes]   Is the speed of the video slow motion?
[action, 정답 yes]   Is boxing the physical activity that the two men are engaged in?
```

### 형식 3: Caption Matching (CM, 1,503문항)
두 문장 중 영상에 맞는 것을 고른다. 보기 라벨은 `Option 1/2`, `Caption A/B`, `Sentence A/B` 등으로 섞여 있고, 라벨 문자열 자체를 채점한다.
```
[direction, 정답 Sentence B]
Which sentence better captures the essence of the video?
Sentence A: The trains are moving towards each other.
Sentence B: The trains are moving away from each other.
Please directly give the best option:
```
```
[order, 정답 Option 2]
Which description is a more suitable match for the video?
Option 1: The woman presents her expressions first, followed by the man.
Option 2: The woman and man are showing their expressions simultaneously.
Please directly give the best option:
```

차원별 문항 수(MC / YN / CM): action 338 / 592 / 297, speed 317 / 537 / 291, direction 335 / 494 / 327, order 302 / 382 / 300, attribute_change 288 / 448 / 288.

참고:
- 원 벤치마크의 Captioning 형식은 GPT 채점이 필요해서 제외했다.
- CM에서 생성 첫 토큰이 보기 라벨인 비율은 33%뿐이다(나머지는 캡션 내용으로 바로 답함). log-likelihood 채점이라 정확도에는 영향이 없다.
- 베이스 모델은 action 92.5%, direction 55%, order 78% 수준이다. 정적 인식은 강하고 시간 차원은 약하다.
- 라이선스: CC BY-NC 4.0(연구용).

---

## 3.3 Vinoground — 같은 단어, 다른 순서의 반사실 쌍

**무엇을 재나**: 500개의 **반사실 쌍**이다. 두 캡션은 같은 단어로 이루어지고 사건의 순서(또는 대상, 시점)만 다르다. 두 영상(pos, neg)은 각각 한 캡션에 맞는다. 순서를 보지 않으면 절대 둘 다 맞힐 수 없게 설계되어 있다.

| 범주 | 쌍 수 | 무엇이 바뀌나 |
|---|---|---|
| action | 257 | 두 동작의 순서 |
| object | 160 | 대상의 상태 변화 순서 |
| viewpoint | 83 | 카메라 시점 변화의 순서 |

### Text score (영상 하나 → 캡션 둘 중 고르기)
```
[t241_pos: 영상 241_pos, 정답 A]
Which caption best describes this video?
A. a man shoves plaster onto his shovel before he fills a gap on the wall with some of it
B. a man fills a gap on the wall with plaster before he shoves some of it onto his shovel
Answer with the option's letter from the given choices directly.

[t241_neg: 영상 241_neg(반대 순서 영상), 같은 보기, 정답 B]
```
쌍 하나의 Text score는 pos 영상과 neg 영상 **둘 다** 맞혀야 1이다.

### Video score (캡션 하나 → 영상 둘 중 고르기)
원 벤치마크와 같이 두 영상을 **2초 검은 화면으로 이어 붙인 영상**(`vinoground_concat`)을 만들고 앞 구간과 뒤 구간 중 고르게 한다. 다만 원 논문은 두 영상에서 같은 수의 프레임과 검은 프레임 1장 이상을 뽑고, 우리는 8프레임을 균등하게 뽑는다. 그래서 한 구간에 3–4프레임이 들어가고 검은 프레임은 약 60%의 문항에만 들어간다. 항상 앞 구간만 골라도 Video score는 22.0(110/500쌍)이다.
```
[v241_pos: 이어 붙인 영상 241(pos 다음 neg), 정답 A]
Which video segment matches this caption? Note: The video contains two segments separated by a 2-second black frame. Caption: a man shoves plaster onto his shovel before he fills a gap on the wall with some of it
A. First segment (before black frame)
B. Second segment (after black frame)
Answer with the option's letter from the given choices directly.
```
쌍 하나의 Video score는 두 캡션 질문을 **둘 다** 맞혀야 1이다.

### Group score
같은 쌍에서 Text와 Video를 **모두** 맞혀야 1이다. 가장 엄격한 지표다.

다른 예:
```
[object, t290_pos, 정답 B]
A. the biker was riding on a flat terrain before he was riding down the stairs
B. the biker was riding down the stairs before he was riding on a flat terrain

[viewpoint, t401_pos, 정답 A]
A. the camera zoomed out onto the chef's body before it zoomed onto the chef's hands stirring in a bowl
B. the camera zoomed onto the chef's hands stirring in a bowl before it zoomed out onto the chef's body
```

참고:
- 무작위 선택 기준은 Text 25%, Video 25%, Group 약 6%(쌍 단위 두 문항을 모두 맞혀야 하므로)다.
- 베이스 모델은 Video 문항의 92%를 "앞 구간(A)"으로 답한다. 이 위치 편향 때문에 Video score가 무작위 수준이다(E0d, H14 참고).
- 라이선스: 학술 연구 전용.

---

## 3.4 TOMATO — 한 장으로는 못 푸는 시각 시간 추론

**무엇을 재나**: 문항 1,484개(우리 로더 기준 고유 영상 id 1,397개)다. 프레임 한 장이나 순서를 섞은 프레임으로는 풀 수 없도록 만든 문항이다. 보기는 최대 6개 이상이고, 마지막에 `Answer with the option's letter from the given choices directly.`를 붙인다. 시연 유형은 사람 595, 물체 656, 시뮬레이션 233개다.

| 추론 유형 | 문항 수 | 묻는 것 |
|---|---|---|
| direction | 403 | 이동·카메라 방향(두 단계 포함) |
| count | 292 | 동작 횟수 |
| rotation | 286 | 회전 방향(시계/반시계, 단계 변화) |
| shape&trend | 223 | 손으로 그린 모양, 궤적의 형태 |
| velocity&frequency | 210 | 속도 변화(가속/감속/일정) |
| visual cues | 70 | 시각 단서의 순서(어느 악기가 두 번째로 울리나 등) |

```
[rotation, 사람, 정답 B]
Which direction(s) does the person's hand rotate in?
A. Clockwise then counter-clockwise.
B. Clockwise throughout.
C. Counter-clockwise then clockwise.
D. Counter-clockwise throughout.
E. No rotation.
Answer with the option's letter from the given choices directly.
```
```
[direction, 시뮬레이션, 정답 F]
What is the direction of the game character's movement from the video?
A. Downwards then leftwards
B. Leftwards then rightwards.
C. Downwards then rightwards
D. Downwards then upwards
E. Leftwards then downwards.
F. Rightwards then downwards.
Answer with the option's letter from the given choices directly.
```
```
[velocity&frequency, 물체, 정답 B]
What is the fan blade's rotational speed pattern?
A. Not moving at all.
B. Constant speed.
C. Accelerating.
D. Decelerating.
```
```
[visual cues, 물체, 정답 C]
Which musical instrument is the second sounding instrument?
A. Neither instrument produces any sound.
B. Guitar.
C. Trumpet.
D. Both instruments begin simultaneously.
```
```
[count, 사람, 정답 E]
From the person's perspective, how many spin(s) do they make throughout the entire video?
A. 1   B. 3   C. 5   D. 0   E. 2   F. 4
```

참고:
- rotation 보기에는 역재생해도 같은 서술이 되는 **고정점** 보기가 있다("Clockwise then counter-clockwise"를 거꾸로 하면 다시 "시계 다음 반시계"). 그래서 σ 반응을 잴 때 이 보기를 따로 다룬다([04_metrics.md](04_metrics.md) 4.4).
- 라이선스: CC BY-SA 4.0.

---

## 3.5 NExT-QA — 학습 데이터와 dev(안전 지표)

**학습**: LLaVA-Video-178K의 `0_30_s_nextqa` 부분집합(30초 이하 일상 영상의 MC + 서술형 QA)이다. 특징이 있는 영상은 1,308개, 행은 10,988개다. 한 run은 이 중 1,200행을 쓴다. 학습 문항 예시:
```
What happens to the girl after the man put her back on the ground?
Options:
A. look at her hands.
B. stands up again.
C. get up.
D. sit down.
E. she falls down.
(정답 E)
```
**dev**: 학습에 쓰지 않는 영상 490개의 MC 1,936문항(`nextqa_dev`)이다. 원래 지시문 "Please provide your answer by stating the letter followed by the full option."을 "Answer with the option's letter from the given choices directly."로 바꿔 쓴다.
- 용도 1: 디코딩 하이퍼파라미터를 시험 데이터 없이 고르는 데 썼다(E0e).
- 용도 2: 학습 방법이 일반 영상 QA를 망가뜨리지 않는지 보는 안전 지표다(기준 대비 −1pt 이내).
- NExT-QA 질문 대부분은 역재생해도 답이 그대로다(σ 항등). 그래서 시간 대조 디코딩(RCD)은 여기서 오히려 손해다(−0.9).

## 3.6 보조 평가

### MVBench 부분집합 (held-out, 6단계)
학습·설계 어디에도 쓰지 않은 벤치마크로, 전이 여부를 확인하는 데 썼다. 세 과제만 쓴다.
| 과제 | 문항 | 묻는 것 |
|---|---|---|
| AS (Action Sequence) | 188 | 사람이 한 동작의 순서 |
| MD (Moving Direction) | 200 | CLEVRER 합성 영상 물체의 이동 방향 |
| ST (Scene Transition) | 200 | 장면이 무엇에서 무엇으로 바뀌었나 |

### MoDirect (움직임 방향 직접 답)
자매 저장소 [ORPark/sparse-motion-research](https://github.com/ORPark/sparse-motion-research)가 만든 움직임 방향 평가다.
- **KTH**(n=899): 실사 사람 걷기·뛰기 영상을 좌우 2지선다로 묻는다.
- **TOMATO 방향**(n=403): TOMATO direction 문항의 직접 답이다.
- 좌·우 편향을 분리하려고 "시간 부분 r"과 "편향 부분 b"로 분해해 본다([04_metrics.md](04_metrics.md) 4.7).

### 움직임 질문 직접 평가 (`scripts/eval_motion_qa.py`)
4단계 움직임 라벨(161개 clean, 289개 v2)을 학습과 같은 템플릿으로 묻는다. 2지선다(라벨 방향열 vs 시간 반전 방향열)다. "학습한 형식에서 방향을 배웠는가"를 본다.

### 순서 진단 probe (`scripts/probe_order.py`, 14단계)
TSI 캡션 쌍 240개(학습에 본 영상 120, 안 본 영상 120)에서 학습 형식(서술 D, yes/no Q)의 순서 선호를 원본·역재생으로 재고, 영상 순서 성분과 순서 무관 성분으로 나눈다([04_metrics.md](04_metrics.md) 4.8).
