# 직전 30개 관측의 센서별 중심화

## 사전 고정한 비교

같은 센서의 절대 수준보다 한 창 안에서의 상대적 변화를 트리가 활용하기 쉬워지는지 확인한다. 이전 [계층형 비교](../diagnosis-hierarchy-20261214/README.md)의 flat 대조군만 비교 기준으로 사용한다. 두 분할의 전체 지표·파라미터·입력·인덱스·정답·가중치 해시를 학습 전에 대조하며, 비교할 대조군도 새로 학습한다.

- 데이터: Training 전용 807,665윈도, 23대. 인접 공백 60초는 고정 탐색 조건이다. 미지정 기록은 과거 동적 센서 이력에만 포함한다. 동결 어휘의 과거 Validation 유래 가능성은 남아 있다.
- 분할 시작 seed 100/2026. 양쪽에 모든 클래스가 있는 첫 로봇 분할을 기존 행 해시와 대조한다. 표본 수는 각각 fit 618,646 / holdout 189,019, fit 628,843 / holdout 178,822. 두 holdout은 재사용했고 독립 표본으로 합치지 않는다.
- 전체 정상 포함, fit 라벨만으로 계산한 `sqrt_balanced`, 수치형 맥락, LightGBM 9클래스, 학습 seed 42, 2스레드, 각 80회. 분할별 full과 중심화 각 1개, 총 4개. 조기 종료·eval_set·추가 seed·임계값·후보 탐색 없음.
- `pdm_runtime.make_feature_matrix`의 첫 150열은 시간 우선으로 batteryLevel, speed, degree, collision, obstacle 순서다. 0부터 시작하는 열 번호로 각 행의 `5*t+s`에서 그 행의 `150+s`만 뺀다. 150~248열은 그대로다. 대상 시점 맥락·정답을 바꾸거나 현재 센서를 추가하지 않는다.
- 다른 행, 라벨, holdout 또는 로봇별 통계로 변환을 학습하지 않는다. 표준편차 나눗셈, FFT/DC 또는 맥락 마스크 없음. 기존 평균과 FFT 등에 절대 수준 정보가 남는다. 개체 정체성 제거, 물리 단위, float32의 정확한 역변환을 보장하지 않는다.
- 249차원이 같아도 중심화 모델은 **같은 정책을 적용한 입력**에서만 사용해야 한다. 모델별 명세와 SHA-256을 저장하고 정책을 다시 적용해 전체 holdout 복원 점수 일치를 검사한다. 운영 모델·온라인 특징·일반 선정 및 승격 조건은 변경하지 않는다.
- 검증 단위는 관측 창이며 독립 고장 건수가 아니다. 20윈도/2로봇 기준 미충족은 그대로 공개한다. 로봇별 지표는 분모가 없는 경우 null이다. 공식 Validation 및 운영 Booster는 이 실험에 쓰지 않으며, 공식 Accuracy 0.9329 / Macro-F1 0.5838과 직접 비교하지 않는다.

## 재현

```bash
python src/benchmark_centered.py \
  --data-dir data/datasets/robot-training-only-20261206-history-60s \
  --reference-report docs/experiments/diagnosis-hierarchy-20261214/hierarchy_report.json \
  --output data/experiments/diagnosis-centered-NEW --data-kind aihub_recorded
```

새 출력 경로에서만 실행한다. 계획을 먼저 기록하고 실패 시 부분 결과를 보존한다. 원본 ZIP과 기존 산출물을 덮어쓰지 않는다. 코드 검증은 `python -m pytest tests/test_benchmark_centered.py -q` 합성 29개 통과. 실제 학습과는 별도다.

사전 확인: 디스크 여유 68GiB, RAM 16GiB, macOS memory_pressure free 45%. 전체 기본 특징 약 767MiB, 가장 큰 fit 행렬 약 597MiB. 전체 중심화 사본을 따로 두지 않고 4,096행씩 필요한 프레임에 복사한다. 모델 4개 및 보고서 쓰기는 256MiB 이내 예상. 원시 배열 로딩, pandas/LightGBM 내부 복사와 학습 메모리는 별도이며 추정치를 최대 RSS 보장으로 해석하지 않는다.
