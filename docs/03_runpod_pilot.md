# 19단계: 9B 규모, Runpod 한 번으로 끝내기 (2026-12-04 00:30 초안, 사용자 승인 전, 결과 전)

> 아래의 2026-11-23 파일럿 절차서는 이 계획으로 대체한다. 실행 스크립트는 `scripts/runpod/scale9b.sh`이다.

## 목적
- **H19a**: TSI가 9B에서도 의미 있는가(TSI − LM-only).
- **H19b**: M(카메라 움직임)이 9B에서도 TSI 위에 더해지는가(TSI+M − TSI).
- **H19c**: 2B TSI의 병목이 캡션 품질인가. 9B가 쓴 캡션으로 2B를 학습한다(로컬).
- 같은 세션에서 보류 벤치마크(MotionBench dev, TVBench)까지 본다. V는 2B 18b/18c 판정이 통과 또는 경계일 때만 같은 pod에 이어 붙인다(`V=tvr|tv2`).

## 설계
- **pod 1회, 재개 가능 스크립트**(단계마다 `.done` 표시).
  1. NExT-QA 프레임 → 9B 특징 → 9B 반쪽 캡션. 캡션은 바로 `results/half_captions_9b.jsonl`로 받아 둔다.
  2. 벤치마크 프레임, 9B 특징, 카메라 합성 클립(`make_cam_motion.py`, 9B 비전)
  3. base 평가(orig + rev), dev
  4. `lm`, `tsn`, `cam` × seed 1–3(seed 교차 순서). 학습 직후 평가와 dev를 돈다.
  5. 보류 벤치마크: base와 9개 run
  6. (조건부) V arm과 기준 vseg_cam
- **레시피**: 로컬과 같다. `--steps 150 --accum 8 --lr 1e-4 --rank 16 --lam 0 --exclude_dev 1`
  - tsn: `--tsi_lam 1.0 --tsi_frac 0.5 --tsi_rev_prob 0`
  - cam: tsn + `--cam_lam 1.0`
  - bf16, GPU 메모리 40 GB 이상이면 gradient checkpointing을 끈다(같은 계산, 속도만 다름).
- **TSI 캡션은 9B 자신의 것이다**(self-instruct). 프레임(480×270, 8장), 절반 분할(프레임 0–3, 4–7), 프롬프트, greedy 디코딩은 2B와 같다.
- **H19c 로컬 run** `tsn9c_s{1,2,3}`: tsn 레시피에 `--tsi_path outputs/tsi/half_captions_9b.jsonl`만 바꾼다. TSI 표본 수는 `match_frac.py`로 같은 seed의 tsn에 가장 가까운 0.05 단위 tsi_frac에 맞춘다(14단계 R 규칙).

## 판정 (결과 전 고정, `judge_seeds.py`, 같은 seed 기준, 3 seed)
- **H19a**: tsn − lm
  - 사용 개선: 홀수 moved hit 묶음 CI 하한 > 0, 세 seed 모두 > 0
  - 성능 개선: macro 묶음 CI 하한 > 0, 세 seed 모두 > 0
  - 안전 조건: 짝수 유지 ≥ −3, dev ≥ −1. 사용 개선으로 통과할 때는 macro ≥ −0.5도 요구한다.
  - 통과 = 안전 조건 + (사용 또는 성능)
- **H19b**: cam − tsn, 기준은 H19a와 같다.
- **H19c**: tsn9c − tsn(2B, 로컬), 기준은 H19a와 같다.
  - 통과하면 2B TSI의 병목에 캡션 품질이 포함된다고 쓴다.
  - CI가 0을 포함하면 캡션 품질은 주 병목이 아니라고 쓴다(14단계 R과 함께 읽는다).
- **보류 벤치마크** (`judge_heldout.py`, 기술용): tsn − lm, cam − lm, cam − base. 두 벤치마크 모두에서 CI 하한 > 0이면 "9B에서도 설계에 쓰지 않은 벤치마크로 일반화된다"고 쓴다.
- 경계 규칙(2026-11-30)을 적용한다.

## 결과 전 예측
- 9B base는 2B base보다 macro +8~15 높다.
- H19a: moved hit +3~+8, macro +0.5~+2, 통과 확률 약 55%. base가 강해진 만큼 2B(+8 안팎)보다 작다.
- H19b: moved hit +4~+8, macro +0.5~+1.5, 통과 확률 약 60%.
- H19c: moved hit +0~+2, macro ±0.7, 통과 확률 약 20%.
- 9B 캡션의 Jaccard < 0.6 통과 수는 650–720이다(2B 617/818).
- 보류 벤치마크 cam − base: MotionBench −1~+2, TVBench +1~+4.

## 자원과 중단 규칙
- **GPU**: RTX A6000 48 GB, community, $0.33/h. 12-04 00:20 get-capacity 조회 기준 재고 Low이고, 잔액은 $18.03이다.
  - 없으면 L40S 48 GB community $0.79/h를 쓴다. 이 경우 V는 빼야 잔액 안에 든다.
- **추정 (A6000)**: 본편 약 29시간(약 $9.6), V를 붙이면 약 8시간(약 $2.6) 추가.
- **첫 학습이 끝나면 시간을 재서 비용을 다시 계산하고 보고한다.** 추정의 2배를 넘으면 멈추고 원인을 본다.
- 끝나면 pod를 바로 정지하고 삭제한다.
- 디스크: container 200 GB(모델 19 GB, 프레임 약 13 GB, 9B 특징 약 40 GB, 여유).

## 실행 기록 (19단계)
- 2026-12-04 00:54–12:04: RTX A6000 community($0.33/h) 재고를 20분마다 확인했으나 한 번도 나지 않았다. get-capacity의 통합 재고는 secure 재고만 있어도 Low로 나오므로 community 여부는 get-gpu-type(cloud=COMMUNITY)으로 판정해야 한다.
- 2026-12-04 12:17 KST: 사용자 승인("시작")으로 pod 생성.
  - pod id `8fg20hnbgpz3u7`, A40 48 GB, SECURE, EU-SE-1, $0.59/h
  - 이미지 runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404(템플릿 runpod-torch-v280)
  - /workspace 180 GB, 호스트 CUDA 13.2
- 첫 실행은 setup에서 실패했다(PEP 668: 시스템 Python에 pip 설치 거부). `PIP_BREAK_SYSTEM_PACKAGES=1`로 고쳐(cc5f55f) 12:23 KST에 다시 시작했다. setup 41초, 모델·NExT-QA 다운로드 29초.
- pod 안의 runpodctl은 1.14.15라 `pod stop` 문법이 없고, pod 범위 키로 `get pod`가 Unauthorized다. 따라서 AUTO_STOP을 신뢰할 수 없다. 끝나거나 실패하면 로컬 감시가 알리고, MCP `pod-action stop` 또는 terminate로 직접 끈다.
- 실측 단계 시간(A40, UTC 로그):
  - 준비: NExT-QA 프레임·특징 + 9B 캡션 ~50분, 벤치 프레임 ~25분, 벤치 특징 16분, cam_data 6분
  - eval_base(orig+rev) 38분, dev_base 4.5분, train_lm_s1 13분(150 step, gc 0, 메모리 26 GB)
- 비용 재계산 (14:33 KST, 첫 학습 끝): 로컬 2B 학습 시간 비(lm 46분 : tsn 64분 : cam 81분)로 9B tsn 약 18분, cam 약 23분을 추정했다.
  - seed 하나: 학습 약 54분 + 평가 3 × 38분 + dev 3 × 4.5분 ≈ 3시간
  - 남은 본편 ≈ 8.8시간, 보류 벤치(데이터·특징 약 50분 + 실행 10개) ≈ 3.5–4시간
  - 합계 남은 시간 약 12.5시간(약 $7.4)
  - 이미 쓴 금액은 $1.35(잔액 $18.03 → $16.68, get-balance)이고, 예상 총액은 약 $8.8이다. 초안 추정(A6000 29시간, $9.6)보다 적어 중단 규칙에 걸리지 않는다.
  - V 팔을 추가하면 약 5.5–6시간(약 $3.5)이 더 든다. 이를 더해도 잔액 안에 들어간다.
  - 평가(orig+rev, 38분)가 전체 시간의 약 2/3를 차지한다.
- 19:10 KST 중간 관찰(사용자 질문, 판정 아님). 판정 규칙은 바꾸지 않았다. 결과는 `outputs/eval/9b/`에 있다.
  - 9B base macro는 52.5로, 2B base 44.3보다 +8.2 높다.
  - H19a(seed 1–2): macro +0.84 [−0.03, +1.71], moved hit +1.41 [+0.44, +2.41]. moved hit의 seed별 값은 −0.08과 +2.91이다.
  - H19b(seed 1만): macro +1.08 [+0.20, +2.10], moved hit +7.72, 카메라 문항 +20.0, even stay −2.78(안전 조건 −3에 가깝다).
  - **9B가 상식으로 순서를 맞히는가 (역재생 반응, 기술용)**
    - 지표: TSI와 형식이 가장 비슷한 Vinoground text 1,000문항에서, 역재생했을 때 고른 캡션이 바뀌는 비율이다.
    - 2B: base 20.3, lm 24.5, tsn_s1 46.4
    - 9B: base 47.8, lm 53.3/50.8, tsn 59.8/60.0 (seed 1/2)
    - 해석:
      - 2B base는 영상 방향과 관계없이 거의 같은 답을 고른다(상식·문장 사전지식).
      - 9B base는 이미 2B가 TSI 학습 뒤에 도달한 수준이다.
      - 9B에서도 TSI는 이 형식에서 lm보다 +6.5/+9.2를 더하지만, 움직임 계열로는 번지지 않는다(event +2.81, motion +0.54).
    - 9B는 LM-only 학습만으로도 base 대비 moved hit +4.61이다(2B는 +0.17).

---

# 9B 규모 파일럿 (Runpod) — 실행 절차서

> **2026-11-23 보류: 통합 논문 설계 확정 후 통합 arm으로 재설계.** (Pod 미생성. 조회 시점 계정에 Pod·네트워크 볼륨·엔드포인트 없음, 잔액 $18.03)

목적: 2B에서 본 두 결과가 9B에서도 성립하는지 한 번에 확인한다.
1. **Knowing ≠ Using**: VT-Contrast(λ=1)는 last-slot 표현의 순서 분리(knowing)를 올리지만 단일 forward의 시간 사용(using)을 올리지 못한다.
2. **TSI**: 시간 의존 정답 감독은 using과 정확도를 함께 올린다.

## 시작 조건 (로컬 관문)
- **P9 (seed 2 반복)**: 2B에서 TSI s2 vs LM-only s2도 시간 사용(홀수 σ 반응) +5pt 이상, 시간 하위셋 +. 통과하지 못하면 파일럿을 보류한다.
- 파일럿 조건(ARMS)은 로컬 결과로 정한다:
  - 기본: `lm tsi vtc_l1`
  - P8 실패(역재생 반전 없이도 같은 효과) → `tsi_norev` 추가
  - P11 실패(캡션 없는 swap 대조군이 TSI와 같음) → `swap` 추가
- 로컬 축소판 테스트 `scripts/runpod/smoke_local.sh` 통과(0.8B, fp32, gc 끔으로 전체 경로 실행).

## Pod 사양 (2026-11-23 카탈로그 조회 기준, 생성 시점에 다시 조회)
| 항목 | 값 |
|---|---|
| GPU | A100 SXM 80GB, Secure cloud, $2.19/h, 재고 MEDIUM (US-KS-2, US-MD-1, US-MO-1, US-WA-1) |
| 대안 | H100 SXM 80GB, $4.39/h, 재고 HIGH |
| 이미지 | Runpod 공식 PyTorch 템플릿, CUDA ≥ 12.8 (`minCudaVersion` 12.8) |
| 디스크 | container disk 120GB (데이터 ~20GB, 9B 특징 ~20GB, 모델 19GB, 여유) |
| 포트 | 22/tcp (SSH, scp용), 필요하면 8888 (Jupyter) |
| 잔액 | $18.03 (2026-11-23 조회) |

## 실행 순서
```bash
# 0) 로컬: 코드 묶음 (데이터·산출물 제외, git에 있는 파일만)
git archive -o vtc_code.tgz HEAD
# 1) Pod 생성 (위 사양) → SSH 주소/포트 확인 (TCP 22 노출)
# 2) 코드 전송
scp -P <port> -i ~/.ssh/runpod_ed25519 vtc_code.tgz root@<ip>:/workspace/
# 3) Pod 안에서
cd /workspace && mkdir vtc && tar xzf vtc_code.tgz -C vtc && cd vtc
bash scripts/runpod/setup.sh
nohup env ARMS="lm tsi vtc_l1" bash scripts/runpod/pilot.sh > pilot.out 2>&1 &
tail -f logs/pilot.log            # 단계별 START/DONE
# 4) 끝나면 로컬로 결과 가져오기
scp -P <port> -i ~/.ssh/runpod_ed25519 root@<ip>:/workspace/vtc/pilot_results_Qwen_Qwen3.5-9B.tgz .
# 5) Pod 중지·삭제 (켜져 있는 동안 계속 과금)
```

## 예상 시간과 비용 (A100 기준, 추정)
| 단계 | 추정 |
|---|---|
| 설치 + 모델(19GB)·데이터(~17GB) 다운로드 + 프레임 추출 | 30–45분 |
| 9B 비전 특징 인코딩 (영상 약 5,100개) | 10–20분 |
| 베이스 평가 + dev | 10–15분 |
| TSI 자기 묘사 생성 (818개 영상) | 10–15분 |
| 학습 3개 × (학습 10–15분 + 평가 10–15분 + dev 3분) | 70–100분 |
| 표현 진단 4개 | 10분 |
| **합계** | **약 2.5–3.5시간 ≈ $5.5–7.7** |

중단 규칙: 어떤 단계든 추정의 2배를 넘기면 멈추고 원인을 본다(잔액 $18).

## 판정 기준 (9B 결과 보기 전에 고정)
- R1 (knowing ≠ using 재현): VT-Contrast λ=1이 베이스 대비 P(history 분리) 증가 **그리고** 홀수 σ 반응이 LM-only 이하.
- R2 (TSI 재현): TSI가 LM-only 대비 홀수 σ 반응 +5pt 이상 **그리고** 단일 forward macro 상승(paired bootstrap CI가 0 초과).
- R3 (부작용): TSI의 NExT-QA dev 정확도가 LM-only의 −1pt 이내.
- 두 가지(R1, R2) 모두 재현되면 규모 확장(다른 모델 계열)을 계획하고, 하나라도 실패하면 2B 결론을 "2B 한정"으로 낮춘다.

### 9B 캡션 (2026-12-04 12:55 KST, 학습 결과 전)
- `outputs/tsi/half_captions_9b.jsonl`: 영상 818개(2B와 같은 집합), 약 20분(A40).
- Jaccard < 0.6 통과: **592개**(2B 617개). 예측 650–720은 틀렸다.
- 9B 캡션은 더 길고(평균 11.4단어, 2B 10.2), 두 절반이 같은 장면 요소를 더 자주 공유한다(Jaccard 중앙값 0.39, 2B 0.36).
- 무작위 4쌍을 보면 내용 정확도는 비슷하거나 조금 낫다. 예: "a dog falls down", "jumps on top of".
- H19c(로컬 tsn9c)의 표본 수는 사전 등록대로 `match_frac.py`로 tsn에 맞춘다.
- 2026-12-04 21:50 H19c 큐 등록(로컬): tsn9c_s1–3. 9B 캡션(`outputs/tsi/half_captions_9b.jsonl`)을 쓰고, tsi_frac은 `match_frac.py` 결과 0.50/0.55/0.55다. 각 seed는 train → eval(orig, rev) → dev 순서이고, 20단계 작업 뒤, tv2/tvr 앞에 넣었다.
  - 사용자 제안(결정 전): 본문은 9B("큰 모델은 신호가 있고, SI가 그것을 쓰게 한다"), 2B는 부록("자체 지각 한계 → 9B 묘사로 증류"). 9B probe와 H19c 결과를 보고 정한다.

## 19단계 판정 (2026-12-04 23:00, 3 seed, 사전 등록 기준)
`judge_seeds.py` → `outputs/judge/stage19_h19a.json`, `stage19_h19b.json`. 평가 결과는 `outputs/eval/9b/`에 있다.

**H19a: TSI − LM-only (9B): 통과 (성능 기준)**
| 지표 | pooled [95% CI] | seed 1 / 2 / 3 |
|---|---|---|
| macro | **+1.29 [+0.46, +2.09]** | +0.46 / +1.23 / +2.17 |
| 홀수 moved hit (전체) | +2.20 [+1.38, +3.02] | −0.08 / +2.91 / +3.78 |
| 사건 계열 moved hit | +4.18 [+2.84, +5.58] | +1.62 / +4.00 / +6.91 |
| 움직임 계열 moved hit | +0.97 [−0.11, +2.02] | −1.15 / +2.23 / +1.82 |
| 짝수 유지 | −0.83 [−1.46, −0.19] | |
| NExT-QA dev | −0.28 [−0.76, +0.21] | |
- 성능 기준(macro CI 하한 > 0, 세 seed 모두 > 0)과 안전 조건(짝수 ≥ −3, dev ≥ −1)을 만족하여 **통과**다.
- 사용 기준은 pooled CI는 0 위지만 seed 1이 −0.08이다. seed별 값이 0을 걸치므로 경계 규칙상 "경계"이고, 규칙 문언으로는 미달이다.
- 효과는 사건 순서 계열에 몰려 있다. 움직임 계열은 CI가 0을 포함한다.

**H19b: TSI+M − TSI (9B): 통과 (사용 + 성능)**
| 지표 | pooled [95% CI] | seed 1 / 2 / 3 |
|---|---|---|
| macro | **+0.86 [+0.23, +1.49]** | +1.08 / +0.77 / +0.74 |
| 홀수 moved hit (전체) | **+7.53 [+6.42, +8.65]** | +7.72 / +8.47 / +6.40 |
| 움직임 계열 | +9.15 [+7.69, +10.64] | |
| 카메라 문항 | +16.71 [+13.33, +20.00] | |
| 물체 움직임 문항 | +6.70 [+5.22, +8.26] | |
| 짝수 유지 | −2.09 [−2.82, −1.37] | −2.78 / −1.70 / −1.80 |
| NExT-QA dev | −0.17 [−0.64, +0.29] | |

**예측 대조**
- 9B base는 2B보다 macro +8.2 높다(예측 +8~15, 맞음).
- H19a: moved hit +3~+8은 틀렸다(+2.20). macro +0.5~+2는 맞았다(+1.29). 통과 확률 예측은 약 55%였다.
- H19b: moved hit +4~+8(+7.53)과 macro +0.5~+1.5(+0.86) 모두 맞았다.
- 보류 벤치(MotionBench, TVBench)는 pod에서 진행 중이다.

### 12-05 01:20 보류 벤치 데이터 단계 수동 복구
- TVBench HF 다운로드(`snapshot_download`, hub 2.5.0, xet 경로)가 50개 파일 중 20개째(egocentric_sequence zip)에서 멈췄다. 15:30 UTC 이후 46분 동안 쓰기가 0이었다. 남은 원본은 약 21 GB다.
- 조치: `scale9b.sh`와 `knowing9b.sh`를 SIGKILL로 내렸다(종료 trap 미실행, pod 정지 없음). 데이터 단계는 아래처럼 나눠 채웠다.
  - MotionBench: 원본이 pod에 다 있어 pod에서 `extract_motionbench.py --budgets 8`(96 workers)을 돌렸다.
    - 16:44 UTC까지 1,924개였다. 이후 분당 약 3개로 느려졌고, 21:51에 2,774개에서 1시간 넘게 새 파일이 없었다.
    - 진척 감시 없이 완료 신호만 기다려 약 5시간(~$3) GPU가 놀았다.
    - 추출을 끄고 남은 1,244개는 로컬 프레임(8프레임분, 494 MB)을 올렸다. 기존 2,774개는 pickle 로드로 검증했다.
  - TVBench 9개 과제 전체(2,205개): 로컬 stage 17 프레임(같은 추출 코드, 같은 json; md5 일치)에서 8프레임분만 남겨 업로드했다(616 MB, 약 0.46 MB/s).
  - 원본이 있던 3개 과제를 pod에서 추출하는 방법도 시도했지만 중단했다. 네트워크 디스크(mfs)에서 MotionBench 추출과 읽기를 다퉈 4분에 1개였고, MotionBench도 분당 100개에서 25개로 느려졌다.
- 그다음 `logs/.done_data_ho`를 직접 만들고 `scale9b.sh`(AUTO_STOP=1)와 `knowing9b.sh`를 다시 띄운다. 완료된 단계는 건너뛴다.
- 프레임은 모델과 무관하다(9B 특징은 pod에서 `encode_feats.py`로 새로 만든다). 따라서 결과는 pod에서 직접 추출한 것과 같다.

## 19단계 보류 벤치마크 결과 (2026-12-05 13:20 KST, 3 seed, 기술용)
실행: `scale9b.sh` ho_* 10개 run 모두 rc=0, ALL_DONE 04:02 UTC. run마다 MotionBench dev 4,017문항, TVBench 2,205문항을 채점했다. `judge_heldout.py` → `outputs/judge/stage19_9b_heldout.json`. 결과 파일은 `outputs/eval/9b/*_ho`에 있고, 묶음은 `outputs/9b/`에 있다.

**정확도 (run 평균)**

| 그룹 | MotionBench | TVBench |
|---|---|---|
| base | 59.72 | 53.83 |
| LM-only (lm_s1–3) | 60.84 (59.97, 61.46, 61.09) | 54.91 (56.10, 54.24, 54.38) |
| TSI (tsn_s1–3) | 60.36 (59.85, 60.52, 60.72) | 55.15 (54.88, 55.19, 55.37) |
| TSI+M (cam_s1–3) | 59.83 (59.65, 59.80, 60.04) | 55.36 (55.33, 55.19, 55.56) |

**비교 (문항별 run 평균 차이, 문항 부트스트랩 95% CI)**

| 비교 | MotionBench | TVBench | 2B (TVBench) |
|---|---|---|---|
| TSI − LM-only (사전 등록) | −0.48 [−1.02, +0.05] | +0.24 [−0.68, +1.22] | +3.33 [+1.93, +4.71] |
| TSI+M − LM-only (사전 등록) | **−1.01 [−1.75, −0.27]** | +0.45 [−0.50, +1.47] | |
| TSI+M − base (사전 등록) | +0.11 [−0.94, +1.17] | +1.53 [−0.11, +3.08] | +3.67 [+1.71, +5.61] |
| TSI − base | +0.64 [−0.34, +1.66] | +1.32 [−0.45, +3.04] | +3.14 [+1.18, +5.13] |
| LM-only − base | **+1.12 [+0.18, +2.06]** | +1.07 [−0.57, +2.72] | −0.18 |
| TSI+M − TSI | −0.53 [−1.11, +0.08] | +0.21 [−0.63, +1.06] | |

**사전 등록 읽기 규칙**: 두 벤치마크 모두에서 CI 하한 > 0이면 "9B에서도 설계에 쓰지 않은 벤치마크로 일반화된다"고 쓴다.
- 규칙 문언으로는 세 비교 모두 **미달**이다.
- TSI+M − base TVBench는 하한 −0.11로 0에 걸친다. seed 셋 모두 base보다 높다(+1.50, +1.36, +1.72). 경계 규칙상 이 칸은 **경계**다. 같은 비교의 MotionBench(+0.11)는 차이가 없으므로, 두 벤치마크 조건은 경계 판정과 무관하게 충족하지 않는다.
- 따라서 문장은 이렇게 쓴다: **"9B에서는 TSI가 설계에 쓰지 않은 두 벤치마크에서 LM-only보다 높지 않다."** 2B의 TVBench +3~4점은 9B에서 재현되지 않았다.

**예측 대조**: TSI+M − base는 MotionBench −1~+2(+0.11, 맞음), TVBench +1~+4(+1.53, 맞음)다.

**범주별 (기술용, 결과 후에만 봄)**
- 학습한 arm 모두 base 대비 TVBench unexpected_action(+11~+15)과 object_count(+8.6~+10.4)가 오른다. LM-only도 같으므로 TSI 효과가 아니라 LoRA 학습 공통 효과다.
- TSI − LM-only에서 CI가 0 위인 범주는 scene_transition +3.42 [+0.36, +6.67] 하나다. 2B에서는 egocentric_sequence +13.8, scene_transition +11.5였다.
- TSI+M − TSI: moving_direction +2.16 [+0.29, +4.17]만 0 위다(2B +10). action_localization은 −3.75 [−6.46, −1.04]다.
- TSI+M − LM-only의 MotionBench 하락은 Motion Recognition −1.08 [−2.14, −0.07]과 Location-related Motion −1.77 [−3.79, +0.24]에서 나온다.

**해석 (결과 후)**
- 9B의 H19a 통과(macro +1.29)는 설계 벤치마크(TempCompass, Vinoground, TOMATO)에만 해당한다. 효과는 사건 순서 계열 moved hit(+4.18)에 몰려 있었다. 보류 벤치마크에는 옮겨 가지 않는다.
- 9B에서는 NExT-QA LoRA만으로도 MotionBench가 +1.1 오른다. TSI와 M은 그 위에 더하지 못하고, M은 MotionBench를 오히려 깎는다.
- 원인 후보와 확인 방법:
  - (a) 9B base가 이미 TVBench 순서 과제를 잘 쓴다(2B base 44.8 → 9B 53.8). 확인: 9B knowing probe의 probe − output 차이. 차이가 작으면 쓸 여지가 작다.
  - (b) TSI 문항 형식(두 캡션 순서 MC/yes-no)이 설계 벤치마크 형식과 겹친다. 확인: 9B 보류 벤치에서 "순서" 과제(action_sequence, egocentric_sequence, Action Order)만 따로 본다. 현재 값은 −0.38, −1.33, −0.97로 오르지 않는다.

### pod 종료 (2026-12-05 13:21 KST)
- KNOWING_DONE(04:15 UTC) 뒤 결과를 모두 로컬로 받았다: `outputs/9b/`(결과 묶음 9 MB, 어댑터 9개 묶음 1.34 GB, 로그), `outputs/eval/9b/*_ho`, `outputs/knowing/9b_{base,lm_s1,tsn_s1}/probe.npz`(각 775 MB, zip 검사 정상). 내려받기 속도는 약 5.5–6 MB/s였다.
- pod 8fg20hnbgpz3u7을 terminate했다. get-pod 조회는 404(pod not found)다. 가동 시간은 약 25시간(12-04 03:17 – 12-05 04:21 UTC)이고 A40 $0.59/h로 약 $14.8이다. 남은 잔액은 $2.54다.
- 9B 영상 특징(`data/feats`)은 받지 않았다. 필요하면 `encode_feats.py`로 다시 만든다.

## H19c 판정: 9B 캡션으로 학습한 2B TSI − 원래 2B TSI (2026-12-05 18:45, 3 seed, 사전 등록 기준)
`judge_seeds.py --pair tsn9c_sK:tsn_sK --dev tsn9c_sK_dev:tsn_sK_dev` → `outputs/judge/stage19_h19c.json`. tsn9c는 같은 2B 레시피에 TSI 캡션만 9B가 쓴 반쪽 캡션(`outputs/tsi/half_captions_9b.jsonl`)으로 바꾼 것이다.

**H19c: 통과 (사용 기준)**
| 지표 | pooled [95% CI] | seed 1 / 2 / 3 |
|---|---|---|
| macro | +0.14 [−0.40, +0.67] | +0.41 / −0.55 / +0.57 |
| 홀수 moved hit (전체) | **+1.77 [+1.04, +2.52]** | +1.29 / +1.20 / +2.82 |
| 움직임 계열 moved hit | +1.73 [+0.90, +2.59] | +1.01 / +2.09 / +2.09 |
| 사건 계열 moved hit | +1.84 [+0.54, +3.10] | +1.73 / −0.22 / +4.00 |
| 카메라 문항 | +3.29 [+1.28, +5.30] | |
| 물체 움직임 문항 | +1.13 [+0.17, +2.12] | |
| 홀수 σ 정답 | +2.13 [+1.32, +2.96] | +2.20 / −0.62 / +4.82 |
| 짝수 유지 | −0.55 [−1.06, +0.03] | −0.41 / +0.22 / −1.45 |
| NExT-QA dev | +0.29 [−0.19, +0.78] | −0.05 / +0.83 / +0.10 |
- 사용 기준(moved hit CI 하한 > 0, 세 seed 모두 > 0)과 안전 조건(짝수 ≥ −3, dev ≥ −1, 사용 통과 시 macro ≥ −0.5)을 만족한다. 성능 기준(macro)은 미달이다.
- 사전 등록 문장: **"2B TSI의 병목에 캡션 품질이 포함된다."** 다만 크기는 작다. 2B TSI − LM-only의 moved hit는 +8.7이었는데, 캡션을 9B 것으로 바꾸면 +1.8이 더해진다. macro는 움직이지 않는다.
- 예측 대조: moved hit +0~+2(+1.77, 맞음), macro ±0.7(+0.14, 맞음). 통과 확률을 약 20%로 봤는데 통과했다.
- 14단계 R(grounding 필터로 잡음 캡션 쌍 제거, 미달)과 함께 읽으면: 잡음 쌍을 걸러내는 것으로는 부족했고, 캡션 자체가 좋아지면 답이 재생 방향을 따라 움직이는 비율이 조금 오른다. 벤치마크 정확도로는 이어지지 않는다.

---

# 36단계: Qwen3.5-4B 한 번의 pod 세션 (2026-12-15 15:25 KST 준비, pod 미생성)

**배경 (12-15)**
- 사용자가 본문 표에 9B 대신 4B를 넣자고 제안했다. 이유는 9B에 VT-Contrast와 TAI 행이 없다는 것이다.
- 제안한 구성: 본문 표는 0.8B·2B·4B로 한다. VT-Contrast 논문과 같은 모델 세트다. 9B는 크기 경향 분석과 한계 절로 옮기고, 지우지는 않는다.
- 사용자 요청: "4B 예산 알려주고 준비도 해줘". 4B는 fp16 가중치만 8.7GB라 로컬 6GB GPU에서는 못 돌린다.

**pod에서 돌릴 것** (`scripts/runpod/scale4b.sh`, 단계마다 `logs/.done_*`로 재개 가능)
- 베이스 평가와 NExT-QA dev
- LM-only, TSI, TSI+M, VT-Contrast × seed 1–3. 학습, 평가(원래·역재생), dev를 seed끼리 번갈아 돈다.
  - 레시피는 로컬 0.8B·2B와 9B pod와 같다: 150 step × 8, lr 1e-4, LoRA r16, `--exclude_dev 1`, TSI는 역재생 없이(`--tsi_frac 0.5 --tsi_rev_prob 0`), TSI+M은 `--cam_lam 1.0`.
  - TSI 캡션은 4B가 직접 만든다(`gen_half_captions.py`, 9B와 같은 방식).
  - VT-Contrast는 0.8B·2B와 같다(λ 1, M 4, hard 음성, τ 0.1). 표현 층만 **29–32층**이다. 4B는 32층이라 마지막 4층이고, 0.8B·2B의 21–24층(24층 중 마지막 4층)과 같은 상대 위치다. gradient checkpointing을 켠다(결과는 같다).
- TAI: 베이스 probe → profile(`knowing_analyze.py --layers 1`; L_src와 τ̂만 필요하다) → β 0.7로 본 벤치마크와 NExT-QA dev, 강도 곡선용 β 0.15와 0.3(28단계와 같다)
- 보류 벤치마크: 베이스, 12개 run, TAI
  - 프레임은 pod에서 내려받지 않는다. 9B 때 TVBench 다운로드가 멈췄기 때문이다.
  - 로컬 8프레임 pickle을 묶어(`pack_ho_frames8.py` → `data/_upload/ho_frames8.tgz`, 2.1GB, md5 285e04fb…) 학습하는 동안 올린다. 9B 때 업로드 속도(약 0.46 MB/s)로 약 80분이다.
  - `scale4b.sh`는 `/workspace/ho_frames8.ok`를 기다린다. 60분이 지나도 없으면 실패로 끝난다.
- 로컬 실행: `bash scripts/runpod/launch4b.sh <ip> <port>`
  - 코드 묶음(git archive + `outputs/sigma/rules_v2.jsonl`, TAI probe가 읽는다)을 올린다.
  - `scale4b.sh`를 `setsid nohup`으로 띄운다.
  - 보류 벤치마크 프레임을 올리고, md5를 확인한 뒤 `.ok`를 만든다.
- DRY 실행(로컬 사본)에서 명령 94개가 rc 0으로 끝까지 나왔다.

**GPU 가격과 재고** (12-15 15:00 KST, `list-gpu-types`, POD, CUDA ≥ 12.8)

| GPU | VRAM | cloud | $/h | 재고 |
|---|---|---|---|---|
| A40 | 48GB | secure | 0.59 | MEDIUM (CA-MTL-1, EU-SE-1) |
| RTX A6000 | 48GB | secure | 0.69 | LOW (EU-SE-1) |
| RTX 4090 | 24GB | secure | 0.89 | MEDIUM |
| L40S | 48GB | secure | 1.09 | LOW |
| RTX 3090 Ti | 24GB | community | 0.27 | LOW (CUDA 12.9) |
| A40, RTX A6000, RTX 4090, RTX 3090, A5000, L4, L40S | | community | | NONE |

잔액 $2.53, pod 없음(`get-balance`, `list-pods`).

**시간 추정** (A40 기준. 9B 실측 × 약 0.55. 4B는 LLM 연산이 9B의 약 절반이다)

| 단계 | 9B 실측 (A40) | 4B 추정 |
|---|---|---|
| 준비(설치, 데이터, 특징, 캡션, 카메라 클립) | 73분 | 약 1시간 |
| 베이스 평가 + dev | 42분 | 약 25분 |
| LM-only·TSI·TSI+M × 3 seed (학습 + 평가 + dev) | 8시간 22분 | 약 4.6시간 |
| VT-Contrast × 3 seed | – | 약 2시간 |
| TAI (probe, profile, β 0.7 본 벤치마크와 dev, β 0.15·0.3) | probe 5.5분 | 약 2.4시간 |
| 보류 벤치마크 (특징 + 13개 run + TAI) | 특징 27분, run당 33분 | 약 5.5시간 |
| **합계** | | **약 16시간** |

**예산**
- A40 secure $0.59/h: 16시간이면 약 $9.4다. 1.5배로 늘어도 약 $14다.
- RTX 3090 Ti community $0.27/h: 24GB라 모든 학습에 gradient checkpointing을 켜고 평가 배치를 16으로 줄인다. 약 18–20시간, $5–5.5다. 다만 재고가 LOW이고 이 조합은 아직 써 본 적이 없다.
- 디스크(volume) 요금은 따로 붙는다.
- 충전 권장: $15. 잔액과 합쳐 약 $17.5가 되고, A40으로 약 29시간 돌릴 수 있다.

**운영 규칙** (9B 때 얻은 교훈)
- 첫 `train_lm_s1`과 `eval_lm_s1`이 끝나면 실측으로 비용을 다시 계산해 보고한다. 추정의 2배를 넘으면 멈추고 원인을 본다.
- 완료 신호만 기다리지 않는다. 25분 동안 진척이 없으면 알리는 감시를 붙인다(9B 때 GPU가 약 5시간 놀았다).
- pod 안 runpodctl은 권한이 없었다. 그래서 ALL_DONE 후 결과를 받고 Runpod 도구로 pod를 종료한다. 멈춘 pod도 디스크 요금이 나간다.
- pod 생성은 사용자가 충전하고 승인한 뒤에 한다. 생성 직전에 재고와 가격을 다시 읽는다.

### 12-15 16:00 KST 36단계 pod 생성과 시작
- 사용자가 $20를 충전했다. 생성 직전 잔액은 $22.53이었고, A40 secure는 $0.59/h, 재고 MEDIUM(CA-MTL-1 LOW, EU-SE-1 LOW)이었다(`get-balance`, `get-gpu-type`).
- pod는 `intvcrcll9kbzu`(vtc-scale4b)다. 사양:
  - CA-MTL-1, A40 48GB, vCPU 9, 시스템 RAM 50GB
  - 템플릿 runpod-torch-v280(`runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`), 호스트 CUDA 13.2
  - container disk 30GB, `/workspace` 150GB(네트워크 파일시스템)
  - 22/tcp만 연다. Jupyter는 끈다.
  - `stopAt` 2026-12-16 12:58 UTC(생성 후 30시간, 비용 상한)
- SSH: `ssh root@63.141.33.201 -p 22095 -i ~/.ssh/runpod_ed25519`. 포트는 stop/start 때마다 바뀐다.
- 처음 띄울 때 실패했다. pod 네트워크 디스크가 Windows uid의 chown을 거부해 tar가 실패했다. `--no-same-owner`로 고치고, 압축 해제와 실행 시작을 다른 ssh 호출로 나눴다(c0814de). 07:00 UTC에 `scale4b.sh`가 시작됐다(`AUTO_STOP=0`, `WORKERS=8`).
- 로컬 감시: 실패, 종료, `DONE eval_lm_s1`(비용 점검), ALL_DONE, 보류 벤치마크 업로드 대기, 25분 정지를 알린다.
