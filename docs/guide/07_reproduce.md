# 7. 재현 방법: 설치부터 판정까지

데이터와 산출물은 용량과 라이선스 때문에 저장소에 없다. 아래 순서대로 만들면 된다. 명령은 저장소 루트에서 실행하고, Windows에서는 Git Bash 기준으로 `.venv/Scripts/python`을 쓴다(Linux는 `python`).

## 7.1 환경

```bash
python -m venv .venv
.venv/Scripts/python -m pip install --upgrade pip
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu121   # GPU에 맞는 CUDA 빌드
.venv/Scripts/python -m pip install "transformers==5.22.2" "peft==0.22.0" accelerate huggingface_hub av pandas pyarrow pillow numpy
# 선택 (속도): flash-linear-attention, kernels  — 없으면 PyTorch 대체 구현으로 같은 결과
```
- 모델과 정밀도는 환경 변수로 바꾼다. 기본은 `VTC_MODEL=Qwen/Qwen3.5-2B`, `VTC_DTYPE=fp16`이다. 클라우드 9B 파일럿은 `VTC_MODEL=Qwen/Qwen3.5-9B VTC_DTYPE=bf16`이다.
- 한글 출력을 위해 `PYTHONIOENCODING=utf-8`을 권장한다.

## 7.2 데이터 받기와 프레임 추출

```bash
PY=.venv/Scripts/python
$PY scripts/download.py model2b tempcompass vinoground vinoground_concat tomato_meta nextqa
# TOMATO 영상은 part 1~3, NExT-QA 영상 압축은 prep_all.sh가 받으면서 바로 프레임을 뽑고 지운다(디스크 절약)
bash scripts/prep_all.sh

# TempCompass, Vinoground 원본 영상 프레임 (8, 16프레임을 함께 저장)
$PY scripts/extract_frames.py data/raw/tempcompass/tempcompass_videos.zip data/frames/tempcompass 8,16
$PY scripts/extract_frames.py data/raw/vinoground/vinoground_videos.zip data/frames/vinoground 8,16
```
- `extract_frames.py`는 압축 파일 안의 영상을 디스크에 풀지 않고 바로 디코딩한다. 구간 중앙 프레임을 뽑고 H×W ≤ `VTC_MAXPIX`(기본 460²)로 줄여 JPEG로 저장한다(영상당 pkl 하나).
- TOMATO는 `VTC_IDMODE=relpath`(하위 폴더를 id에 포함)를 쓰고, NExT-QA는 `VTC_MAXPIX=129600`(360²)을 쓴다.

## 7.3 비전 특징 캐싱

```bash
for s in tempcompass vinoground vinoground_concat tomato nextqa; do
  $PY scripts/encode_feats.py $s 8                # slot 단위 특징
  $PY scripts/encode_feats.py $s 8 --reverse 1    # frame 역재생 특징 (<store>_rev)
done
```
- 저장 위치는 `data/feats/Qwen3.5-2B/<store>_f8/<vid>.pt`다. 학습 행은 특징이 있는 NExT-QA 영상(1,308개)에서만 만든다.

## 7.4 평가

```bash
# 베이스: 원본 + slot 역재생 (+ 보기 순서 역순: deb용)
$PY scripts/eval_bench.py --out outputs/eval/base --perturb orig,rev,optrev
# 학습한 어댑터
$PY scripts/eval_bench.py --out outputs/eval/<run> --perturb orig,rev --adapter outputs/train/<run>/adapter
# NExT-QA dev (안전 지표)
$PY scripts/eval_bench.py --out outputs/eval/<run>_dev --benches nextqa_dev --perturb orig --adapter outputs/train/<run>/adapter
# 표와 디코딩 규칙 비교
$PY scripts/report.py base=outputs/eval/base lm=outputs/eval/lm --rules orig,tcd:rev:1.0
```
- `--perturb`: `orig`, `rev`(slot 역재생), `frev`(frame 역재생), `optrev`(보기 내용 역순), `feat_<이름>`(미리 만든 반사실 특징 store).
- 평가 배치는 기본 16이다(`--max_batch`). 결과를 비교할 때는 바꾸지 않는다.
- 시간: GTX 1060에서 세 벤치마크 orig + rev 약 97분, dev 약 9분.

## 7.5 TSI 데이터 만들기

```bash
$PY scripts/gen_half_captions.py --out outputs/tsi/half_captions.jsonl          # 앞·뒤 절반 캡션 (818개 영상)
# 14단계
$PY scripts/refine_tsi.py --src outputs/tsi/half_captions.jsonl --out outputs/tsi/half_captions_grounded.jsonl     # R
$PY scripts/gen_slot_captions.py --src outputs/tsi/half_captions.jsonl --out outputs/tsi/slot_captions.jsonl       # F
$PY scripts/refine_tsi.py --unit slot --src outputs/tsi/slot_captions.jsonl --out outputs/tsi/slot_captions_grounded.jsonl
# 15단계
$PY scripts/make_cam_motion.py                       # M: 합성 카메라 움직임 특징 1,620개 + outputs/tsi/cam_motion.jsonl
$PY scripts/make_spatial_labels.py                   # S: 자매 저장소의 nextqa_ground8.jsonl에서 위치 항목
```
`make_spatial_labels.py`는 [ORPark/sparse-motion-research](https://github.com/ORPark/sparse-motion-research)의 `outputs/unified/base/nextqa_ground8.jsonl`(베이스 모델의 프레임별 박스)을 읽는다. 기본 경로는 `~/sparse-motion-research/...`이고 `--src`로 바꿀 수 있다.

## 7.6 학습 명령 (방법별)

공통 인자: `--steps 150 --accum 8 --lr 1e-4 --rank 16`. seed는 `--seed`(14단계까지 기본 1234, 15단계는 1, 2, 3)다.
```bash
T="$PY scripts/train.py --steps 150 --accum 8 --lr 1e-4 --rank 16"
$T --out outputs/train/lm --lam 0                                                       # LM-only
$T --out outputs/train/vtc_l1 --lam 1.0 --neg_mode hard --M 4                           # VT-Contrast λ=1 (λ=0.1이 논문 값)
$T --out outputs/train/vtc_hist --lam 1.0 --neg_mode history --M 4                      # history-only
$T --out outputs/train/vtc_frame --lam 1.0 --neg_mode frame_hist --M 4                  # frame_hist
$T --out outputs/train/aot --lam 0 --aot_lam 1.0                                         # AoT
$T --out outputs/train/ans --lam 0 --ans_lam 0.5 --ans_pert rev                          # 답 수준 margin
$T --out outputs/train/tcd_sd --lam 0 --sd_lam 1.0                                       # TCD-SD
$T --out outputs/train/tsi --lam 0 --tsi_lam 1.0 --tsi_rev_prob 0.5                      # TSI (반전 50%)
$T --out outputs/train/tsi_norev --lam 0 --tsi_lam 1.0 --tsi_rev_prob 0                  # TSI 기준 레시피
$T --out outputs/train/swap --lam 0 --swap_lam 1.0                                       # swap 대조군
$T --out outputs/train/comp_v2 --lam 0 --tsi_lam 1.0 --tsi_rev_prob 0 \
   --motion_path <sparse>/outputs/unified/base/motion_labels_v2.jsonl --motion_share 1.0 # 움직임 라벨
# 14단계
$T --out outputs/train/tsip_r --lam 0 --tsi_lam 1.0 --tsi_rev_prob 0 --tsi_path outputs/tsi/half_captions_grounded.jsonl --tsi_ground_min 0.1 --tsi_frac 0.65
$T --out outputs/train/tsip_g --lam 0 --tsi_lam 1.0 --tsi_rev_prob 0 --tsi_gen_lam 1.0
$T --out outputs/train/tsip_p --lam 0 --tsi_lam 1.0 --tsi_rev_prob 0 --tsi_gen_lam 1.0 --tsi_pref_lam 1.0 --tsi_pref_beta 0.1
$T --out outputs/train/tsip_f --lam 0 --tsi_lam 1.0 --tsi_rev_prob 0 --tsi_unit slot --tsi_path outputs/tsi/slot_captions_grounded.jsonl --tsi_ground_min 0.1 --tsi_frac 0.45
# 15단계 (s = 1, 2, 3)
C="--lam 0 --tsi_lam 1.0 --tsi_frac 0.5 --tsi_path outputs/tsi/half_captions.jsonl --tsi_rev_prob 0 --exclude_dev 1"
$T --out outputs/train/tsn_s$s  --seed $s $C
$T --out outputs/train/cam_s$s  --seed $s $C --cam_lam 1.0 --cam_frac 0.4
$T --out outputs/train/spat_s$s --seed $s $C --sp_lam 1.0 --sp_frac 0.8
```
- 모든 인자는 `outputs/train/<run>/args.json`에 저장된다. 같은 seed의 run끼리 인자 차이를 비교하면 "한 가지만 바꿨는지" 확인할 수 있다.
- 보조 표본 수 확인(GPU 불필요): `$PY scripts/count_aux.py outputs/train/<run> ...`. 로그 창과 재현 결과의 불일치가 0이어야 한다.
- 새 arm의 예산 맞추기: `$PY scripts/match_frac.py --ref outputs/train/tsi_norev --set key=value ...`가 기준과 aux 수가 가장 가까운 `tsi_frac`을 출력한다.

## 7.7 판정

```bash
# 같은 seed 두 run (14단계까지)
$PY scripts/judge_comp.py --pair tsip_r:tsi_norev --pair tsip_r:lm --dev tsip_r_dev:tsi_norev_dev --out outputs/judge/stage14_r_s1234.json
# seed 묶음 (15단계)
$PY scripts/judge_seeds.py --pair cam_s1:tsn_s1 --pair cam_s2:tsn_s2 --pair cam_s3:tsn_s3 \
    --dev cam_s1_dev:tsn_s1_dev --dev cam_s2_dev:tsn_s2_dev --dev cam_s3_dev:tsn_s3_dev --out outputs/judge/stage15_cam.json
# 문항 단위로 실패 읽기
$PY scripts/sigma_disagree.py tsi_norev tsip_r 10
# 학습 형식 순서 진단
$PY scripts/probe_order.py --runs tsip_r --summary tsi_norev,tsip_r
```

## 7.8 작업 큐 쓰기 (긴 실험)

```bash
# 큐 실행기 시작 (한 번만, 백그라운드)
nohup bash scripts/queue_runner.sh > /dev/null 2>&1 &
# 작업 추가: "<이름> <명령>" 한 줄씩
echo "train_x $PY scripts/train.py --out outputs/train/x ..." >> jobs/queue.txt
echo "eval_x $PY scripts/eval_bench.py --out outputs/eval/x --perturb orig,rev --adapter outputs/train/x/adapter" >> jobs/queue.txt
# 진행 확인
tail logs/queue.log           # START / DONE 시각과 종료 코드
tail logs/job_train_x.log     # 5 step마다 손실 JSON
```
- 큐는 GPU 한 장을 순서대로 쓴다. 실행 중에도 `jobs/queue.txt` 뒤에 줄을 추가할 수 있다.
- `STOP` 한 줄을 넣으면 실행기가 끝난다.

## 7.9 새 실험을 추가할 때의 체크리스트

1. 가설, 바꾸는 것 하나, 판정 기준, 결과 전 예측을 `docs/01_log.md`에 적고 커밋한다(`[단계] ...`).
2. 기준 run과 같은 seed, 같은 데이터 순서를 쓴다. 새 보조 손실은 별도 rng 흐름을 쓰게 만들어, 기준의 표본을 바꾸지 않는다.
3. 짧은 스모크 테스트(`--steps 3 --log_every 1`)로 새 코드 경로를 먼저 확인한다.
4. 라벨을 새로 만들면 학습 전에 직접 읽어 보고(무작위 표본) 기록한다.
5. 결과는 판정 스크립트로 내고, 예측과 대조해 그대로 적는다. 실패 문항을 읽는다.
