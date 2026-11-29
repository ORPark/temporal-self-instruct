# 2. 실험 환경과 파이프라인

모든 방법이 같은 파이프라인 위에서 비교된다. 이 문서는 영상이 모델에 들어가는 방식, 점수를 매기는 방식, 학습 설정을 처음부터 끝까지 설명한다.

## 2.1 하드웨어와 소프트웨어

| 항목 | 값 |
|---|---|
| GPU | NVIDIA GTX 1060 6GB 한 장 (Windows 11) |
| 정밀도 | fp16 (학습은 fp16 + GradScaler) |
| 라이브러리 | transformers 5.22.2, peft 0.22.0, torch(CUDA) |
| 커널 | `causal_conv1d`, `flash-linear-attention`이 없어 PyTorch 참조 구현으로 대체된다(느리지만 결과는 같다) |

6GB라는 제약 때문에 아래 설계가 나왔다.
- 4B 모델은 fp16 가중치만 8.7GB라 올라가지 않는다. 그래서 2B를 쓴다. 4-bit 양자화는 모델이 달라지므로 쓰지 않는다.
- 비전 인코더 출력을 미리 계산해 디스크에 저장(캐싱)한다. 학습과 평가 때는 LLM만 GPU에 올린다.
- 배치 1에 gradient accumulation 8을 쓰고, gradient checkpointing을 켠다.

## 2.2 모델: Qwen3.5-2B

- `Qwen/Qwen3.5-2B`. 언어 모델은 Gated DeltaNet(선형 어텐션) 층과 일반 어텐션 층이 섞인 하이브리드 구조다.
- 비전 인코더는 ViT다. 영상의 **연속 2프레임을 시간 방향으로 합쳐**(temporal patch 2) 한 묶음의 토큰을 만든다. 이 묶음이 **slot**이다.
- 공간 방향으로는 2×2 패치를 합쳐 토큰 수를 줄인다. 영상 크기가 480×256이면 그리드는 16×30이고, slot당 토큰은 16×30/4 = 120개다.

## 2.3 영상이 모델에 들어가는 방식

### 프레임 추출 (`scripts/extract_frames.py`, `src/vtc/core.py: load_video`)
- 영상 전체를 N개의 같은 구간으로 나누고, 각 구간 **가운데** 프레임을 뽑는다(`sample_idx`: i번째 프레임 = int((i + 0.5)·n / N)).
- 기본 N = 8이다(16프레임 실험은 보조 자료).
- 크기는 H × W ≤ 360 × 360 화소가 되도록 비율을 유지해 줄이고, 각 변을 32의 배수로 맞춘다. 원본이 더 작으면 키우지 않는다.

### 특징 캐싱 (`scripts/encode_feats.py`)
- 고정된 비전 인코더로 8프레임을 인코딩해 slot 단위 특징을 저장한다. 텐서 모양은 `[4 slot, slot당 토큰 수, 2048]`이다.
- 저장 위치는 `data/feats/Qwen3.5-2B/<store>_f8/<video_id>.pt`이고, slot마다의 타임스탬프도 함께 저장한다.
- `--reverse 1`은 프레임 8장을 뒤집은 뒤 인코딩한다(frame 역재생, store 이름 뒤에 `_rev`).
- LoRA는 LLM에만 붙으므로 모든 모델 변형이 같은 특징을 공유한다.

### 입력 텍스트 형식 (`VTModel.prompt_text`)
Qwen 채팅 템플릿을 그대로 쓴다. **시스템 프롬프트는 없고**, thinking은 끈다(`enable_thinking=False`, 빈 `<think>` 블록이 들어간다). 아래는 실제로 만들어지는 문자열이다(slot당 토큰 3개로 줄여 표시).

```
<|im_start|>user
<|vision_start|><1.8 seconds><|vision_start|><|video_pad|><|video_pad|><|video_pad|><|vision_end|><5.3 seconds><|vision_start|>...<|vision_end|><8.8 seconds><|vision_start|>...<|vision_end|><12.3 seconds><|vision_start|>...<|vision_end|><|vision_end|>Does "a man opens the door" happen before "a man sits down" in this video?
Answer yes or no.<|im_end|>
<|im_start|>assistant
<think>

</think>

```
- slot마다 `<t seconds>` 시각 표시와 `<|video_pad|>` 자리표시 토큰이 붙고, 이 자리에 캐싱한 특징이 들어간다.
- 정답(학습 시)은 이 뒤에 `답<|im_end|>\n` 형태로 붙는다. yes/no 문항의 정답 토큰은 `yes` 또는 `no`이고, MC 문항은 `A`, `B` 같은 글자다.

### slot 순서 바꾸기 (`VTModel.video_variant`)
- 특징을 slot 단위로 재배열해 "순서를 바꾼 영상"을 만든다. 비전 인코더를 다시 돌릴 필요가 없다.
- **slot 역재생**(`rev`): 순서를 [3, 2, 1, 0]으로 바꾼다. 시각 표시는 **원래의 증가 순서를 유지**한다(1.8, 5.3, 8.8, 12.3초). 그래서 모델이 보기에는 시계는 정상으로 흐르는데 내용이 거꾸로 흐르는 영상이다. slot 안의 2프레임 순서는 그대로다.
- **frame 역재생**(`frev`): 프레임을 뒤집어 다시 인코딩한 특징을 쓴다. slot 안 순서까지 뒤집힌다. 대신 비전 특징 자체가 달라져 정적 문항에도 영향이 생긴다(정적 문항의 답이 바뀌는 비율 1.8% → 3.9%). 그래서 기본 반사실은 slot 역재생이다.

## 2.4 점수 매기기: 보기 log-likelihood (`VTModel.score_options`)

- 모델이 답을 생성하게 하지 않는다. 보기마다 **log p(보기 텍스트 | 영상, 질문)**을 계산하고 가장 큰 보기를 고른다.
- 보기에 표면형이 여러 개면 logsumexp로 합친다. yes/no는 `["yes", "Yes"]`, `["no", "No"]`이다.
- 영상과 질문 앞부분(prefix)의 KV 캐시를 한 번 계산해 여러 질문·보기에 재사용한다(평가 배치 16).
- 장점: 형식 오류(보기 밖의 답)가 없고, 원본과 역재생 영상의 보기 점수를 바로 비교할 수 있다. 이 점수가 디코딩 방법(RCD 등)과 σ 반응 측정의 재료다.
- 생성했을 때 첫 토큰이 유효한 보기인지도 따로 기록한다(형식 유효성).
- `scripts/eval_bench.py`는 문항마다 교란 조건별 점수(`s_orig`, `s_rev`, `s_frev`, `s_optrev` …)를 jsonl로 저장한다.

## 2.5 학습 설정 (모든 학습 방법에 공통)

| 항목 | 값 |
|---|---|
| 학습 데이터 | NExT-QA, LLaVA-Video-178K의 `0_30_s_nextqa` 부분집합(MC + 서술형 QA). 특징이 있는 영상 1,308개 중 학습 풀 818개와 dev 490개로 나뉜다 |
| 표본 수 | 150 step × gradient accumulation 8 × 배치 1 = **1,200개 QA 표본**. 행 전체를 seed로 섞은 뒤 앞에서부터 쓴다 |
| LoRA | r = 16, α = 32, dropout 0.05. 대상은 LLM의 모든 선형층: Gated DeltaNet의 `in_proj_qkv`, `in_proj_z`, `out_proj`, 어텐션 `q/k/v/o_proj`, MLP `gate/up/down_proj`. 비전 인코더는 고정. 학습 파라미터 1,563만 개(0.70%) |
| 최적화 | AdamW, lr 1e-4, weight decay 0, warmup 5%(7 step) 뒤 cosine으로 최저 0.1배까지 감소 |
| 정밀도 | fp16, GradScaler(초기 scale 32), gradient clipping 1.0, gradient checkpointing |
| 주 손실 L_LM | 정답 토큰(`답<|im_end|>\n`, 최대 48토큰)의 평균 cross-entropy |
| 시스템 프롬프트 | 없음. thinking 끔 |
| 시간 | 기준 레시피 약 64분, 최대 메모리 약 4.4GB |

보조 손실이 있는 방법은 `L = L_LM + λ × L_aux` 형태다. 보조 손실과 표본 구성은 [05_methods.md](05_methods.md)에 방법마다 적었다.

### seed와 데이터 순서
- `load_nextqa(seed)`는 모든 QA 행을 `random.Random(seed)`로 섞는다. seed가 같으면 같은 1,200개 표본을 같은 순서로 쓴다.
- 보조 표본(TSI 퀴즈 등)은 `random.Random(seed + 1)` 흐름에서 뽑는다. `scripts/count_aux.py`는 이 흐름을 GPU 없이 다시 돌려 run마다 보조 표본이 몇 개였는지 센다.
- **14단계까지**는 seed 1234가 기본이었다. dev(490개 영상)는 seed 1234의 앞 1,200행이 쓰지 않은 영상으로 만들었다. 그래서 seed 2로 학습하면 dev 영상 일부(290개)를 학습에 쓰게 되는 문제가 있었다.
- **15단계부터**는 seed 1, 2, 3을 쓰고 `--exclude_dev 1`로 학습 행을 seed 1234 앞 1,200행의 영상 810개(7,118행)로 제한한다. 모든 seed에서 dev가 깨끗하고 TSI 캡션도 모든 학습 영상에 있다.

## 2.6 작업 큐와 산출물 위치

- GPU 작업은 `scripts/queue_runner.sh`가 `jobs/queue.txt`를 한 줄씩 읽어 순서대로 실행한다. 한 줄은 `<이름> <명령>`이고, 실행 중에도 뒤에 줄을 추가할 수 있다.
- 로그 위치는 `logs/queue.log`(시작·종료 시각, 종료 코드)와 `logs/job_<이름>.log`(작업 출력)다.

| 경로 | 내용 (git에 올리지 않음) |
|---|---|
| `data/raw/` | 내려받은 벤치마크·학습 데이터 |
| `data/frames/<store>/` | 영상별로 뽑은 프레임(pkl) |
| `data/feats/Qwen3.5-2B/<store>_f8/` | slot 단위 비전 특징 |
| `outputs/train/<run>/` | `args.json`(모든 인자), `log.jsonl`(5 step마다 손실), `adapter/`(LoRA 가중치) |
| `outputs/eval/<run>/` | 벤치마크별 문항 점수 jsonl과 `summary_f8.json` |
| `outputs/judge/` | 판정 스크립트 결과 json |
| `outputs/tsi/` | TSI 캡션, 정제 점수, 15단계 보조 데이터 메타 |
| `outputs/sigma/` | σ 규칙 파일(v1 `rules.jsonl`, v2 `rules_v2.jsonl`) |

## 2.7 실행 이름 규칙

| 이름 | 뜻 |
|---|---|
| `base` | 학습 안 한 베이스 모델 |
| `lm`, `lm_s2` | LM-only (seed 1234, seed 2) |
| `vtc`, `vtc_l1`, `vtc_hist`, `vtc_frame` | VT-Contrast λ=0.1, λ=1, history-only, frame_hist |
| `aot`, `ans`, `tcd_sd`, `swap` | AoT 보조 QA, 답 수준 margin, TCD self-distillation, 캡션 없는 swap 대조군 |
| `tsi`, `tsi_norev`, `*_s2` | TSI(역재생 반전 50%), TSI(반전 없음, 기준 레시피), seed 2 |
| `comp`, `comp_v2`, `comp_clean` | 4단계 움직임 라벨 추가(v1 라벨, v2 라벨, 점프 제거 라벨) |
| `tsip_r/g/p/f` | 14단계 R(라벨 정제), G(자기 서술 teacher forcing), P(G + DPO), F(slot 단위) |
| `tsn_s1..3`, `cam_s1..3`, `spat_s1..3` | 15단계 기준, M(합성 카메라 움직임), S(위치 상태) |
| `*_dev`, `*_mvbench`, `*_modirect` | 같은 모델의 NExT-QA dev, MVBench, MoDirect 평가 |
