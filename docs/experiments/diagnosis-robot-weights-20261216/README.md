# 클래스 안에서 로봇별 학습 가중치 조정

## 사전 계획

동일한 고장 유형에서 특정 로봇의 창이 많을 때, 그 로봇의 학습 가중치 비중을 낮추면 다른 로봇의 진단에 도움이 되는지 비교한다. 기존 [12월 15일 실험](../diagnosis-centered-20261215/README.md)의 **full** 대조군을 같은 조건으로 새로 학습한다. 중심화, 센서 추가, 정상 언더샘플링, 임계값 조정은 하지 않는다.

- 실제 AI-Hub Training 전용 807,665창, 로봇 23대. 직전 30개 관측과 대상 시점 맥락, 숫자형 249특징과 9클래스 유지. 미지정은 과거 센서 이력에만 사용. 60초 인접 공백 조건은 고정된 탐색 조건이다. 동결 어휘의 과거 Validation 유래 가능성이 있다.
- 로봇 단위 분할 시작 seed 100 / 2026의 기존 행 해시를 확인한다. fit 618,646 / 628,843창, holdout 189,019 / 178,822창이다. 분할별 fit 18대, holdout 5대다. 두 holdout은 재사용하며 결과를 독립 표본으로 합산하지 않는다.
- 학습 seed 42, 각 80회, 2스레드, 전체 정상 포함. 분할마다 기존 `sqrt_balanced`와 `within_class_robot_sqrt` 하나씩 총 4개. 동일 가중치 분할은 학습을 생략한다. 조기 종료·eval_set·추가 계수·시드·후보 탐색 없음. 운영 Booster와 공식 Validation은 사용하지 않는다.

### 보정식

fit 클래스 c의 창 수를 N, 해당 클래스가 있는 fit 로봇 수를 G, 로봇 g의 창 수를 n_g라 한다. 정상도 같은 규칙을 적용한다.

```text
r_g = clip(sqrt(N / (G * n_g)), 0.5, 2)
m_g = r_g / (sum(n_g * r_g) / N)
w_new = w_sqrt_balanced * m_g
```

클래스마다 행 수로 가중한 배수의 평균이 1이므로 해당 클래스의 가중치 합을 유지한다. 1대뿐이거나 모든 로봇의 관측 수가 같으면 불변이다. 0.5~2는 **정규화 전** 범위다. 최종 배수는 2보다 클 수 있다. ID는 분할·가중치·감사에만 사용하며 모델 입력에는 없다. 가중치 비중은 모델의 실제 영향력이나 특징 중요도가 아니다.

실제 fit 행의 사전 확인에서 E-RBT-S 최다 로봇 비중은 53.91% → 34.54% / 60.53% → 40.21%다. 반면 E-INF-A의 fit은 1대씩(3,147창 / 1창)이라 가중치가 변하지 않는다. 독립 로봇 수는 늘지 않는다. 20창·2로봇 기준 미충족을 숨기지 않으며 일반 선정·공식 비교·운영 승격에는 사용하지 않는다.

### 재현

```bash
python -m pytest tests/test_benchmark_robot_weights.py -q
python src/benchmark_robot_weights.py \
  --data-dir data/datasets/robot-training-only-20261206-history-60s \
  --reference-report docs/experiments/diagnosis-centered-20261215/centered_report.json \
  --output data/experiments/diagnosis-robot-weights-NEW --data-kind aihub_recorded
```

미사용 출력 폴더를 지정한다. 참조 보고서 SHA-256과 분할별 full 모델 명세, 지표·파라미터·입력·행·정답·가중치 해시를 대조하고 두 분할의 기여도와 계획을 먼저 저장한다. 실패 시 부분 결과를 보존한다. 재로딩한 native 모델의 전체 holdout 점수를 원래 점수와 비교한다. 이는 저장·복원 검사이며 새 독립 평가가 아니다.

사전 점검: 디스크 여유 71GiB, RAM 16GiB, macOS memory_pressure free 47%. 기본 행렬 약 767MiB, 최대 fit 프레임 약 597MiB, float64 가중치 두 분할·두 정책 약 19MiB. 원시 배열·학습기 등의 메모리는 별도이며 peak 상한이 아니다. 전날 약 13MiB의 산출물을 참고해 이번 모델과 보고서의 쓰기 용량을 256MiB 이내로 예상한다. 합성 테스트 33개와 실제 결과는 구분한다.
