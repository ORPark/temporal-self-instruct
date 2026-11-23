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
