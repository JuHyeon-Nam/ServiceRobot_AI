# 로봇 분할 민감도 실험

실행일: 2026-12-07. 12-06의 내부 Macro-F1 상승이 다른 로봇 구성에서도 유지되는지 확인하는 **Training 내부 스트레스 실험**. 공식 Validation 평가·독립 최종 테스트·운영 모델 승격과 구분한다.

## 사전 고정 계획

| 항목 | 조건 |
|---|---|
| 데이터 | 전날 생성한 Training 전용807,665윈도·23로봇. 재생성하지 않음 |
| 로봇 분할 | 시작 seed100·2026. 양쪽 클래스 포함 조건의 첫 분할 사용 |
| 학습/샘플링 난수 | 모든 분할에서42로 고정. 분할 난수와 별도 |
| 후보 | 정상 전체/최대3배 × 무가중/제곱근 가중치의4조건 |
| 학습 예산 | 모델별80회·CPU2스레드, early stopping·eval_set 없음 |
| 중복 처리 | 전날 분할 또는 이번 다른 요청과 같으면 건너뜀. 대체 seed 검색 없음 |
| 분석 | 분할별 Accuracy·Macro-F1·오탐·고장→정상 미탐·클래스별 표본·E-INF-E 로봇별 미탐 집중도 |
| 금지 | 공식 Validation 접근, 최고 seed 선정, 자동 모델 선택/승격, 겹치는 결과의 독립 pooled 점수 |

`run_plan.json`은 **첫 학습 전에 저장된 원본 계획**. 입력/코드/참조 보고서 SHA256·요청 순서·실제 fit/holdout 로봇·표본 부족·중복 여부를 포함한다. 시작 seed부터 최대64개 분할 중 클래스가 양쪽에 모두 있는 첫 분할을 찾는 기존 함수 재사용. 모델 점수로 분할을 고르지 않으며 계획이 중복/구성 불가이면 그대로 기록한다.

실제 계획은 새 분할2개·총8회 학습. 두 holdout 사이에 청소로봇03이 겹치므로 서로 배타적인 교차검증 fold가 아니다. 전날 holdout과도 각각1대/2대가 겹친다. 모든 데이터는 이전 탐색 설계 이후 재사용된 Training이며, 이번에 처음 확보한 독립 최종 평가셋이 아니다.

| 시작 seed | fit 로봇/윈도 | holdout 로봇/윈도 | E-INF-A fit/holdout | E-RBT-N holdout | E-RBT-S holdout |
|---|---|---|---|---:|---:|
| 100 | 18대 / 618,646 | 5대 / 189,019 | 3,147 / 1 | 5 | 4 |
| 2026 | 18대 / 628,843 | 5대 / 178,822 | 1 / 3,147 | 4 | 18 |

두 분할 모두 최소20윈도/2로봇 공학 기준 미달. 특히2026 분할은 E-INF-A 학습 표본이1개이므로 고장 학습 대표성의 한계가 크다. 이를 숨기거나 분할을 바꾸지 않는다. 진단용 실행일 뿐 일반 후보 선정 gate 통과가 아니다.

## 실행

```bash
python src/stress_diagnosis.py \
  --data-dir data/datasets/robot-training-only-20261206-history-60s \
  --output data/experiments/diagnosis-stress-20261207-fixed80 \
  --reference-report docs/experiments/diagnosis-benchmark-20261206/diagnostic_report.json \
  --split-seeds 100 2026 --rounds 80 --data-kind aihub_recorded
```

출력은 새 경로만 허용. 원본·NPZ·운영 모델은 수정하지 않음. 참조 보고서가 같은 Training 데이터/메타·재구성 가능한 로봇 분할인지 확인하고 입력/코드 해시를 전후 비교. 실패하면 계획·완료된 개별 결과·실패 로그를 보존하되 최종 완료 보고서는 게시하지 않음.

`benchmark_diagnosis.py --split-seed` 추가로 분할 난수만 별도 지정 가능. 옵션을 생략하면 기존처럼 `--seed`를 재사용하므로 과거 호출 호환 유지. 실험 결과 수치는 실행 완료 후 별도 기록한다.
