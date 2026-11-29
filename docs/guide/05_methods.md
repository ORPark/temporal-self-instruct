# 5. 방법 전체 정리

이 문서는 지금까지 시도한 **모든 방법**을 같은 틀로 정리한다: 목적, 데이터, 정확한 프롬프트, 손실 식, 하이퍼파라미터, 실행 인자, 결과 요약. 공통 입력 형식과 학습 설정은 [02_setup.md](02_setup.md)에 있다(시스템 프롬프트 없음, thinking 끔, 8프레임 = 4 slot, LoRA r16/α32, lr 1e-4 cosine, 150 step × 8, seed 1234 기본).

표기:
- V: 원본 영상, R V: slot 역재생 영상(시각 표시는 증가 유지)
- log p(y | V, q): 질문 q, 영상 V에서 보기 y의 log-likelihood
- o = log-softmax(원본 보기 점수), p = log-softmax(교란 영상 보기 점수). 보기 위에서 정규화한다
- 손실의 CE는 정답 토큰(`답<|im_end|>\n`)의 평균 cross-entropy

방법은 두 부류다.
- **A. 추론 시 방법(학습 없음)**: 성능을 올리지만 "모델이 단일 forward에서 시간을 쓰는가"라는 연구 질문에는 답하지 않는다. 성능 결과로 따로 보고한다.
- **B. 학습 방법**: 단일 forward(디코딩 기법 없음)에서 시간 사용과 정확도를 올리는 것이 목표다.

---

## A. 추론 시 방법 (학습 없음)

### A1. RCD / TCD — 역재생 대비 디코딩
- **아이디어**: 원본 점수에서 역재생 영상의 점수를 빼서 "순서와 무관하게 끌리는 보기"를 지운다(contrastive decoding의 시간 버전).
- **식**: score(y) = o(y) + α · (o(y) − p(y)), p는 slot 역재생 점수. α ∈ {0.5, 1.0}이고 결과 전에 고정했다. 기본은 α = 1이다.
- 이름: 처음에는 TCD(temporal contrastive decoding)라 불렀고, 역재생을 쓴 버전을 RCD라 부른다.
- 코드: `analysis.predict(recs, rule="tcd", alpha, pert="rev")`
- **결과**: 베이스 macro 44.27 → 47.52(+3.25 [+2.4, +4.1]). 오답이 시간 반사실로 구성된 벤치마크에서만 이득이다. NExT-QA dev에서는 −0.87이다(σ가 항등인 질문이 대부분이라).

### A2. deb — 보기 순서 편향 제거
- **아이디어**: 모델이 특정 위치(A 등)를 선호하는 편향을 없앤다.
- **방법**: 보기 라벨은 제자리에 두고 내용만 역순으로 다시 배치해 한 번 더 채점한다(`--perturb optrev`). 원래 순서로 되돌려 두 log-softmax를 평균한다. Yes/No에는 해당하지 않는다.
- **결과**: 단독 +0.53. deb + RCD α=1은 48.84(+4.57 [+3.3, +5.8])로 두 효과가 더해진다. NExT-QA dev에서도 +4.4다.

### A3. Flip test(REqD)와 hybrid
- **아이디어**: 역재생은 답을 σ대로 바꾼다. 원본과 역재생을 "같은 답"끼리 짝지어 더하면 순서와 무관한 편향이 상쇄된다.
- **식**: score(y) = log p(y | V) + log p(σ(y) | R V). 가산 모델 Δ_V = b + o, Δ_R = b − o(b 편향, o 순서 증거)에서 Flip은 2o, RCD α=1은 b + 3o다.
- σ는 처음에 Qwen3.5-2B가 텍스트만 보고 추론하게 하려 했지만 유효 순열이 3~11%뿐이라 쓸 수 없었다. 그래서 규칙 σ(`sigma_rules.py`)를 쓴다.
- **hybrid**(사후 규칙): σ가 확실히 교환인 문항에는 Flip, 나머지에는 RCD α=1을 쓴다(`rules_2opt`: 두 보기가 모두 시간-홀수면 서로를 역상으로 보는 보완 규칙). 8프레임에서 만든 규칙이라 판정은 16프레임 표본 밖에서 했다(P4 지지, +1.92 [+0.6, +3.2]).
- **결과**: Flip 단독은 RCD보다 −2.57이다(σ 오판 때문). hybrid 8f는 50.26(사후 탐색)이다.

### A4. TSD — 시간을 정적 질문으로 분해
- **아이디어**: 모델은 정적 인식에 강하고 순서에 약하다. 순서 보기("A, then B", "A before B", "from A to B")를 정적 질문 두 개로 바꾼다.
- **방법**: 보기에서 (앞 사건 A, 뒤 사건 B)를 파싱한다(`src/vtc/decompose.py`). 영상을 앞 절반 H1(slot 0–1)과 뒤 절반 H2(slot 2–3)로 나눈다.
  - 프롬프트: `Does this video show the following: {E}? Answer yes or no.`
  - z(E | H) = log p(yes) − log p(no)
  - s = [z(A|H1) − z(A|H2)] + [z(B|H2) − z(B|H1)]. 순서를 뒤집은 보기는 정확히 −s가 되어 사건 존재 편향이 상쇄된다.
  - 최종 점수 = 기존 규칙 점수 + β·s (β = 1)
- 코드: `scripts/tsd_probe.py`, `analysis.add_tsd`
- **결과**: 원본 + TSD 48.48(+4.21), hybrid + TSD 50.71. Vino-T 문항 정확도 78%(베이스 59%)다. 시간 논리를 사람이 짜 넣은 방법이라 연구 질문의 답은 아니다.

### A5. Vinoground Video 전용 방법
형식 전용 방법이라 일반 방법 수치와 분리해 보고한다.
- **segswap**: 이어 붙인 영상의 두 구간 순서를 바꾼 영상으로도 채점한다(정답 문자 반전). 평균하면 "앞 구간" 위치 편향이 없어진다(92% → 48%).
- **segrev**: 각 구간을 제자리에서 역재생한 반사실로, 구간 위치를 유지하는 RCD다.
- **Divide-and-Verify(DnV)**: 검은 프레임에서 영상을 두 구간으로 나눈다. 구간마다 `Does the following caption describe this video? Caption: {caption}\nAnswer yes or no.`의 z = log p(yes) − log p(no)를 구하고, 구간을 역재생한 z_rev도 구한다. 답은 argmax_k (z_k − z_k,rev)이다. 16프레임 특징을 써서 구간마다 slot 약 4개가 남게 한다(`scripts/vino_dnv.py`).
- **결과**: Vino-Video 22.0 → 43.4(+21.4 [+15.6, +26.8]). 구간 하나에서 캡션 검증은 되지만 한 영상 안의 두 구간 비교는 못 한다는 진단 증거다.

---

## B. 학습 방법

모든 학습 방법은 L = L_LM + Σ λ_k · L_k 형태다. L_LM은 NExT-QA 정답 CE다. 보조 손실은 같은 1,200개 주 표본에 붙는 추가 forward로 계산한다. 결과의 "σ"는 단일 forward 홀수 σ 반응이다(v1, n=2104; 4단계 이후는 v2).

### B1. LM-only (기준)
- 데이터: NExT-QA 1,200 표본. 질문과 정답은 원 데이터 그대로다(MC는 글자+내용, 서술형은 문장).
- 손실: L = L_LM.
- 실행: `train.py --out outputs/train/lm --steps 150 --accum 8 --lr 1e-4 --rank 16 --lam 0`
- 결과: macro 45.77(베이스 대비 +1.49), σ 27.4%, 짝수 88.3%, dev 75.72. 이득은 Vinoground·TOMATO 쪽이다.

### B2. VT-Contrast (논문 재현)
- **원 논문**: *The Shape of Time: Video-Token Contrast for Temporal Understanding in VideoLMs* (Shi et al., EMNLP 2026). 영상 토큰 표현이 slot 순서를 구분하도록 대조 학습한다.
- **표현** r(U): 디코더 21–24층(1부터 셈) 출력의 평균에서 **마지막 slot의 영상 토큰**들을 평균 풀링한다(`core.Capture`, `last_slot_positions`).
- **anchor**: 원본 영상 + 질문의 r. gradient는 anchor 쪽으로만 흐른다.
- **positive**: 마지막이 아닌 slot 하나(d ~ 균등 {0, …, T−2})를 뺀 영상(순서 유지)의 r.
- **negative**: slot 순열 풀에서 M = 4개를 뽑는다. 기본 풀 `hard`는 정규화 Kendall 거리가 (0, 0.5]인 순열(T = 4에서 14개)이다. 중복은 log(중복 수)를 logit에 더해 처리한다.
- **손실**: L_con = −log [exp(cos(a, p)/τ) / (exp(cos(a, p)/τ) + Σ_n exp(cos(a, n)/τ))], τ = 0.1. view(positive, negative)는 stop-grad이고, 정확한 gradient(GradCache, `--neg_grad 1`)는 표본당 20초라 쓰지 않았다.
- L = L_LM + λ · L_con. λ = 0.1(논문 값, `vtc`)과 λ = 1.0(`vtc_l1`).
- 실행: `train.py --out outputs/train/vtc_l1 --lam 1.0 --neg_mode hard --M 4 --tau 0.1 --layers 21-24`
- **결과**:
  - λ=0.1: contrast 손실이 150 step 동안 학습 전 수준(1.41~1.46)이다. macro 45.26(−0.51).
  - λ=1.0: contrast가 학습되고(con_acc 0.3 → 0.7), 학습 안 쓴 영상에서도 표현이 이력 순서를 구분한다(P(history negative가 positive보다 멂) 0.33 → 0.75). 그러나 macro 41.44(−4.33), σ 18.2%, 답의 순서 민감도는 1/3이다. **knowing ↑, using ↓**.

### B3. VT-Contrast 변형: history-only, frame_hist
- **history-only**(`--neg_mode history`): 마지막 slot을 고정한 순열만 negative로 쓴다(5개). 마지막 slot 내용이 바뀌는 "내용 지름길"을 막기 위해서다(E1에서 hard 풀의 9/14가 학습 전부터 내용만으로 풀렸다).
- **frame_hist**(`--neg_mode frame_hist`): 마지막 slot 고정 + 이력 slot 순열 + slot 내부 2프레임 반전(frame 역재생 특징에서 slot을 가져온다)이다.
- λ = 1, M = 4.
- **결과**: history-only macro 44.49(−1.28), σ 22.6%이고 contrast는 우연 수준(1.612 ≈ ln 5)에 고정됐다. frame_hist 44.41, σ 22.3%. 세 negative 설계 모두 LM-only보다 시간 사용을 낮춘다.

### B4. AoT 보조 QA (arrow of time)
- 데이터: 주 표본마다 50% 확률로 같은 영상의 정방향 또는 frame 역재생 인코딩(시각 표시는 증가)을 50/50으로 보여 준다.
- 프롬프트: `Is this video playing forward or in reverse?\nAnswer with "forward" or "reverse".` 정답은 `forward` 또는 `reverse`다.
- 손실: L = L_LM + 1.0 · CE_aot. 인자: `--aot_lam 1.0 --aot_frac 0.5`
- 결과: AoT 판단 손실이 150 step 내내 우연 수준(≈ 0.75)이라 학습되지 않았다. macro 45.22(−0.55), σ 27.3%.

### B5. ans — 답 수준 역재생 margin
- 아이디어: 정답의 log-prob이 순서를 바꾼 영상보다 원본 영상에서 margin 이상 높도록 한다.
- 대상: 질문에 시간 키워드가 있는 표본만이다(`before, after, first, then, end of, beginning, start, begin, finally, last, while, when, during, next, later, earlier, previous, afterwards, until, once`).
- 손실: gap = mean log p(y* | V) − mean log p(y* | R V)(정답 토큰 평균), L_ans = max(0, m − gap), m = 1. L = L_LM + 0.5 · L_ans. 두 forward 모두에 gradient가 흐른다.
- 인자: `--ans_lam 0.5 --ans_margin 1 --ans_pert rev --ans_temporal_only 1`
- 결과: 학습 중 gap이 끝까지 0 근처다. macro 45.83(+0.06), σ 30.7%. 정답이 시간에 의존하지 않는 NExT-QA 질문에 대조를 걸면 배울 것이 없다.

### B6. TCD-SD — 역재생 대비 디코딩을 가중치로 증류
- 교사: 고정 베이스(adapter 끔)의 원본 분포 l_V와 역재생 분포 l_R(전체 어휘, 정답 위치별).
- 목표 분포: q ∝ exp(l_V + α(l_V − l_R)), α = 1. 단 p_V ≥ β · max p_V(β = 0.1)인 토큰만 남긴다.
- 손실: L_sd = 정답 위치 평균 KL(q ‖ p_student). L = L_LM + 1.0 · L_sd. 모든 질문에 적용한다.
- 인자: `--sd_lam 1.0 --sd_alpha 1.0 --sd_beta 0.1`
- 결과: macro 45.05(−0.72), σ 28.5%. NExT-QA 질문은 역재생해도 분포가 거의 같아 증류할 신호가 적다.

### B7. TSI — Temporal Self-Instruct (핵심 방법)
**아이디어**: 시간에 의존하는 정답을 외부 라벨 없이 만든다. 모델에게 영상 앞 절반과 뒤 절반을 따로 묘사하게 하면, 두 묘사의 순서는 구성상 정해진다(앞 절반 묘사가 먼저다). 이걸로 순서 퀴즈를 만들어 학습한다.

**데이터 만들기** (`scripts/gen_half_captions.py`)
1. 학습 풀 영상 818개(dev 제외)마다 베이스 모델에 **앞 절반(slot 0–1, 그 slot의 시각 표시만)**을 넣고 캡션 c1을 만든다.
   - 프롬프트: `Describe the main action in this video in one short sentence.`
   - greedy, 최대 24토큰, 시스템 프롬프트 없음, thinking 끔
2. 뒤 절반(slot 2–3)으로 c2를 같은 방식으로 만든다.
3. 필터: 두 캡션의 정규화 단어 집합 Jaccard < 0.6인 쌍만 쓴다(617개 영상). 같은 사건을 다르게 말한 쌍은 여전히 섞여 있다(예: "A boy rides a wave on a surfboard" ‖ "A man is surfing on a wave").

실제 캡션 쌍 예시(`outputs/tsi/half_captions.jsonl`)
| 영상 | c1 (앞 절반) | c2 (뒤 절반) |
|---|---|---|
| 6141596533 | A baby sits on the floor reading a book. | A baby crawls on a mat on the floor. |
| 13486822104 | A pigeon lands on another pigeon. | Two pigeons are walking on a wet ground. |
| 2704413711 | A dog runs across a parking lot. | A person walks a dog in a parking lot. |

첫 영상이면 퀴즈는 `Does "a baby crawls on a mat on the floor" happen before "a baby sits on the floor reading a book" in this video?\nAnswer yes or no.`가 되고 정답은 `no`다.

**표본 구성** (`train.py`, 주 표본마다)
- 영상이 TSI 풀에 있으면 확률 `tsi_frac` = 0.5로 TSI 표본을 하나 더한다(seed 1234에서 446개).
- 역재생 반전: 확률 `tsi_rev_prob`로 영상을 slot 역재생하고 앞·뒤 역할을 바꾼다. `tsi`는 0.5, **`tsi_norev`는 0**(기준 레시피)이다.
- 50%는 yes/no다. (x, y) = (앞, 뒤) 또는 (뒤, 앞)이 50/50이고, 앞 것이 먼저면 정답 `yes`다.
  ```
  Does "{x}" happen before "{y}" in this video?
  Answer yes or no.
  ```
- 50%는 2지선다다. 참 순서가 A인지 B인지는 50/50이다.
  ```
  Which option describes the order of events in this video?
  A. {앞}, then {뒤}
  B. {뒤}, then {앞}
  Answer with the option's letter from the given choices directly.
  ```
  인용 안의 캡션은 첫 글자를 소문자로 바꾸고 끝 마침표를 뗀다.
- 영상: 4 slot 전체(반전이 없으면 원래 순서).

**손실**: L = L_LM + 1.0 · CE_tsi(1토큰 정답 + `<|im_end|>` + 줄바꿈). KL이 아니라 hard-label CE다.

**실행**: `train.py --out outputs/train/tsi_norev --tsi_lam 1.0 --tsi_frac 0.5 --tsi_path outputs/tsi/half_captions.jsonl --tsi_rev_prob 0`

**결과**
- tsi(반전 50%): macro 48.21(+2.44 [+1.4, +3.5]), σ 37.2%.
- tsi_norev: macro 48.65(+2.89 [+1.8, +4.0]), σ 36.6%(v1) / 38.1%(v2), moved hit 26.4%(lm 17.6%), 짝수 85.3%, dev 75.93.
- 학습 중 TSI 판단 손실은 0.67 → 0.29로 학습된다.
- seed 2에서도 재현된다(tsi_norev_s2 − lm_s2 macro +3.06).
- 역재생 반전은 필요 없다(P8). 캡션 없는 순서 맞히기(swap)는 효과가 없다(P11). 효과는 **상태 묘사를 시간 위치에 묶는 감독**에서 온다.

### B8. swap — 캡션 없는 대조군 (P11)
- 주 표본마다 50% 확률로 같은 영상의 두 절반을 바꾸거나(50%) 그대로 둔다.
- 프롬프트: `The two halves of this video may have been swapped.\nIs this video shown in its original order? Answer yes or no.` 정답은 원래 순서면 `yes`, 바뀌었으면 `no`다.
- 손실: L = L_LM + 1.0 · CE_swap. 인자: `--swap_lam 1.0 --swap_frac 0.5`
- 결과: swap 손실은 내내 우연 수준이다. macro 44.85(−0.92), σ 25.3%. TSI와 달리 효과가 없다.

### B9. comp — TSI + 움직임 방향 라벨 (4단계)
- **라벨**(자매 저장소 `unified/motion_labels.py`, 모델 자신의 출력만 사용)
  1. subject = 모델 자신의 앞 절반 캡션의 명사구(예: "woman", "boy in a blue shirt")
  2. 프레임마다 베이스 모델의 박스 grounding: `Locate the {subject} in this image and output its bounding box in JSON format.`(프레임 한 장씩, 0–1000 좌표)
  3. 박스 중심의 궤적에 방향 연산자를 적용해 left/right/up/down(및 두 단계)을 라벨로 만든다.
  - v1(`comp`): 단일 방향(축 이동 ≥ 0.15, 다른 축의 2배 이상)과 두 단계 라벨, 517개 영상.
  - v2(`comp_v2`): 이미지의 90% 이상인 박스("못 찾음" 응답)를 결측 처리하고 두 단계 라벨을 끈다. 289개 영상, KTH 정밀도 98.4%.
  - clean(`comp_clean`): 프레임 간 중심 이동 > 0.3인 영상을 뺀다.
- **표본**: TSI aux 표본이 라벨 있는 영상에 걸리면 확률 `motion_share`(v1 0.5, v2 1.0)로 사건 QA 대신 움직임 QA를 쓴다(같은 aux 예산).
  - yes/no: `Does {the subject} move {left | right | up, then left …} in this video?\nAnswer yes or no.`
  - MC: `In which direction does {the subject} move in this video?\nA. {Left}\nB. {Right}\nAnswer with the option's letter from the given choices directly.`
  - 방해 보기는 시간 반전 방향열(순서를 뒤집고 방향을 반대로)이다.
- **결과**: v1은 움직임 σ −1.76으로 미달이다. v2는 seed 1234에서 +5.46으로 통과했지만 seed 2에서 +1.50이라 **최종 미달**이다. 움직임 QA 판단 손실은 0.84 → 0.60 → 0.78로 학습되지 않았다.

### B10. 14단계 TSI+ — TSI 고도화 네 방법 (모두 seed 1234 미달)
기준은 `tsi_norev`다. 판정 기준은 [04_metrics.md](04_metrics.md) 4.6에 있다.

**R: 라벨 정제** (`scripts/refine_tsi.py`, `tsip_r`)
- 베이스 모델이 생성과 같은 프롬프트로 각 캡션을 양쪽 절반에서 채점한다. lp(c | H)는 캡션 토큰 평균 log-prob이다.
- g1 = lp(c1 | 앞) − lp(c1 | 뒤), g2 = lp(c2 | 뒤) − lp(c2 | 앞). **min(g1, g2) > 0.1**인 쌍만 쓴다(483개 영상).
- 예산을 맞추려고 tsi_frac = 0.65(aux 444, 기준 446)로 둔다.
- 결과: macro +0.52 [−0.21, +1.27], σ +1.95 [+0.54, +3.41](기준 +3 미달), moved hit +1.29 [+0.08, +2.57]. 처음으로 moved hit CI가 0을 넘었지만 작다.

**G: 자기 생성 서술 teacher forcing** (`tsip_g`, `--tsi_gen_lam 1`)
- 같은 TSI 표본에서 추가 질문 `Describe what happens in this video, in order.`에 대해 `First, {c1}. Then, {c2}.` 전체 토큰 CE를 더한다(원래 순서 영상, λ_gen = 1).
- 결과: macro +0.32, σ +0.21. 학습 형식(서술) 안의 순서 읽기는 커지지만 yes/no 형식으로도, 벤치마크로도 옮겨 가지 않는다.

**P: G + 선호 손실(DPO)** (`tsip_p`, `--tsi_gen_lam 1 --tsi_pref_lam 1 --tsi_pref_beta 0.1`)
- y_w = `First, c1. Then, c2.`, y_l = `First, c2. Then, c1.`. 참조 모델은 고정 베이스(adapter 끔)이고, 답 토큰 log-prob 합을 쓴다.
- L_DPO = −log σ(β[(log π(y_w) − log π_ref(y_w)) − (log π(y_l) − log π_ref(y_l))]), β = 0.1. G의 CE를 함께 둔다.
- 결과: macro −0.01, σ −0.25. 학습 영역 안의 순서 선호는 가장 크다(probe 영상 성분 +28.4). 지름길이 아니라 영상 순서에서 온 것이지만 벤치마크로는 0이다.

**F: 세밀 입도 (slot 단위)** (`scripts/gen_slot_captions.py`, `tsip_f`, `--tsi_unit slot`)
- slot 하나(2프레임)마다 캡션을 만든다(같은 프롬프트). 4×4 행렬 lp[i][k] = lp(캡션 i | slot k 단독)를 구한다.
- 쌍 (i < j)은 lp[i][i] − max_{k≥j} lp[i][k] > 0.1이고 lp[j][j] − max_{k≤i} lp[j][k] > 0.1일 때만 쓴다(반복 사건의 모순 라벨 방지). 705개 영상, 2,914쌍이다.
- aux 표본마다 쌍 하나를 고르게 뽑는다. tsi_frac = 0.45(aux 459)다.
- 결과: macro −0.79 [−1.55, −0.02](하락, Vinoground text 50.4 → 46.8), moved hit +0.83. 입도 가설은 지지되지 않는다.

### B11. 15단계 — 움직임 영역으로의 확장 (진행 중, seed 1, 2, 3)
분석 결과 실패는 대부분 "움직임 질문에서 순서를 참조하지 않음(stay)"이었다([06_experiments.md](06_experiments.md) 6.9). 그래서 기준 위에 **답이 공간 상태의 slot 순서에 달린** 보조 QA를 더한다.

**공통**
- `--exclude_dev 1`: 학습 행을 영상 810개(7,118행)로 제한한다.
- 기준 `tsn_s{1,2,3}`은 tsi_norev 레시피 그대로다(TSI QA 437/478/450개).
- 새 QA는 자기 rng 흐름(M: seed + 101, S: seed + 202)을 쓴다. 그래서 같은 seed에서 LM 행과 TSI QA는 기준과 똑같다.
- 새 QA 손실은 주 backward 뒤에 따로 backward한다. λ = 1, 답 토큰 CE다.

**M: 합성 카메라 움직임 QA** (`scripts/make_cam_motion.py`, `--cam_lam 1.0 --cam_frac 0.4`)
- 영상마다 계열 하나(pan, tilt, zoom, 영상 id의 crc32 mod 3)를 정하고 두 방향을 같은 프레임으로 만든다.
- slot마다 다른 창을 잘라 평소 크기로 되돌린다. NExT-QA 프레임은 이미 360²로 저장되어 있어서 실제로는 잘라 낸 창을 **확대**한다. 두 방향에 같은 처리라 방향 단서에는 영향이 없다. 창은 **slot 안에서는 같고 slot 사이에서만** 바뀐다. 그래서 움직임 정보는 slot 순서에만 있다.
  - pan/tilt: 창 크기 0.7 × 0.7, 오프셋이 4 slot 동안 0 → 0.3으로 선형 이동(pan right = 창이 오른쪽으로 = 카메라가 오른쪽으로 돈다)
  - zoom: 중앙 창의 변이 1.0 → 0.6(zoom in), 그 반대가 zoom out
- 고정 비전 인코더로 인코딩해 `nextqa_cam_f8/<vid>__<variant>.pt`로 저장한다(810 × 2 = 1,620개).
- 질문(방향, 형식, 답 위치 각각 1/2). 방해 보기는 항상 시간 반전된 움직임이다.
  ```
  Does the camera {move to the left | move to the right | move up | move down | zoom in | zoom out} in this video?
  Answer yes or no.
  ```
  ```
  How does the camera move in this video?
  A. The camera moves to the left.
  B. The camera moves to the right.
  Answer with the option's letter from the given choices directly.
  ```
- 예측: 움직임 영역 moved hit +2~5(카메라 문항 +5~10), 통과 확률 약 40%.

**S: 위치 상태 self-instruct** (`scripts/make_spatial_labels.py`, `--sp_lam 1.0 --sp_frac 0.8`)
- 베이스 모델의 프레임별 박스(B9와 같은 grounding)로 slot 상태를 정한다. 두 프레임 모두 박스가 있고(90% 이상 박스는 결측) 중심 차이가 축마다 0.15 이하일 때만 두 중심의 평균을 쓴다.
- 항목
  - bind: 시작·끝 slot에서 x < 0.35 → left, x > 0.65 → right, y < 0.35 → upper, y > 0.65 → lower
  - move: |Δ| ≥ 0.15이고 다른 축의 2배 이상
  - 368개 영상, bind 534, move 60
- 질문
  ```
  At the {beginning | end} of the video, is/are the {subject} on the left side or the right side of the frame?
  Answer left or right.
  ```
  ```
  Does/Do the {subject} move {to the left | to the right | up | down} in this video?
  Answer yes or no.
  ```
  ```
  Which way does/do the {subject} move in this video?
  A. to the left
  B. to the right
  Answer with the option's letter from the given choices directly.
  ```
- 예측: 움직임 영역 moved hit +0~2, 통과 확률 약 15%(움직임 라벨이 얇다).

---

## C. 방법 한눈에 비교 (단일 forward, seed 1234)

| 방법 | 보조 감독의 정답이 시간 순서에 의존? | 학습됐나 (보조 손실) | macro vs LM-only | 시간 사용 |
|---|---|---|---|---|
| VT-Contrast λ=1 | 표현 수준 (정답 없음) | 예 | −4.33 | 감소 (18.2%) |
| history-only / frame_hist | 표현 수준 | 아니오 | −1.28 / −1.35 | 감소 |
| AoT | 예 (정/역방향) | 아니오 (우연) | −0.55 | 변화 없음 |
| ans | 정답은 시간 무관 | 아니오 (gap ≈ 0) | +0.06 | 소폭 (30.7%) |
| TCD-SD | 분포 증류 | 신호 적음 | −0.72 | 변화 없음 |
| swap | 예 (절반 순서) | 아니오 (우연) | −0.92 | 감소 |
| **TSI** | **예 (자기 캡션의 순서)** | **예** | **+2.44 ~ +2.89** | **증가 (36.6~38.1%)** |

공통 교훈: 보조 감독이 (1) 정답이 시간 순서에 의존하고 (2) 실제로 학습될 때만 시간 사용이 오른다. 14·15단계는 TSI의 그 감독을 더 잘 만들거나 다른 영역으로 넓히는 시도다.
