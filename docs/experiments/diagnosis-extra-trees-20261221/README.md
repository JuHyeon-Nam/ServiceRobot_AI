# LightGBM extra_trees 단일 옵션 비교

[12월 20일 사전 조건](../diagnosis-sensor-ranks-20261220/README.md)에 따라 [12월 18일 대조군](../diagnosis-run-weights-20261218/README.md)을 새로 학습하고, 같은 창에서 `extra_trees=True`만 추가한 후보를 비교한다. 두 모델 모두 GBDT다. AI-Hub **Training 내부 탐색**이며 이전 모델이나 공식 Validation을 평가하지 않는다.

## 고정 조건

- Training 807,665창·23대. 분할 100과 2026의 fit 618,646 / 628,843창, 보류 189,019 / 178,822창. 각 분할에서 로봇 18대로 학습하고 5대로 평가한다. 보류 집합에 청소로봇03이 겹치므로 합산하거나 독립 검증으로 세지 않는다.
- 수치형 249열, 정상 전량, fit 정답만으로 계산한 `sqrt_balanced` 가중치. 센서별 문턱, 로봇·구간 보정, 추가 변환은 쓰지 않는다. 학습 난수 42, 80회, 2스레드. 분할별 대조와 후보 각 1회, 총 4개. extra_seed 별도 설정·탐색, 조기 종료, eval_set, 자동 승격 없음.
- 데이터·메타·코드·부모 명세 해시, 로봇·행·정답·클래스별 건수·가중치를 확인한 뒤 계획을 먼저 저장한다. 저장된 두 Booster의 실제 설정이 지정한 한 항목에서만 다른지, 복원 점수가 전체 보류 창에서 일치하는지, 기존 대조군의 모델 해시와 전체 지표를 재현하는지 검산한다.
- 9클래스 고정 Macro-F1, Accuracy, 유형별·로봇별 정밀도/재현율/F1/표본 수, 건수형 혼동행렬, 정상 오탐과 고장 미탐, 다른 고장 유형으로 분류한 건수를 구분한다. 동일 창 예측 전환과 로봇 한 대씩 제외한 민감도도 기록한다. 작거나 사라진 표본은 따로 표시한다.

## 학습 재현

```bash
python -m pytest -q tests/test_benchmark_extra_trees.py
python -u src/benchmark_extra_trees.py \
  --data-dir data/datasets/robot-training-only-20261206-history-60s \
  --output data/experiments/diagnosis-extra-trees-NEW
```

새 경로만 허용하며 실패 시 부분 기록을 보존한다. 이전 실험 가중치 파일은 입력이 아니다. 사전 점검 시 RAM 16GiB, macOS memory_pressure free 45%, 디스크 여유 76GiB. 전체 float32 특징 약 767MiB 외에 원시 배열·학습 복사본이 필요하다. 실험 파일 예상 256MiB 미만, 테스트 복사본은 별도 정리한다.

## 동일 창 재예측

학습을 마친 같은 경로에서 실행한다. 네 모델을 다시 불러오고, 각 분할의 보류 창에서 특징을 다시 산출한다. 학습 중에 기록한 지표와 개별 로봇의 혼동행렬을 모두 재현해야 집계를 저장한다.

```bash
python -u src/audit_extra_tree_pairs.py \
  --npz data/datasets/robot-training-only-20261206-history-60s/enhanced_train.npz \
  --folder data/experiments/diagnosis-extra-trees-NEW
```

- 로봇별 행은 [실제 클래스, 대조 예측, 후보 예측, 창 수]다. 각 축의 주변합은 해당 모델의 혼동행렬과 일치해야 한다. 개별 예측이나 센서값을 공개하지 않는다.
- 정상 → 고장은 오탐, 고장 → 정상은 미탐이다. 미탐 해소에는 실제와 다른 고장으로 판정한 경우도 포함되므로 정확한 유형을 맞힌 건수를 따로 센다.
- 각 분할에서 전체 5대와 한 대씩 뺀 나머지 4대의 결과를 기록한다. 후보에서 대조를 뺀 차이는 반올림 전 계산하며 0은 부호 반전이 아니다. Macro-F1은 9유형 고정, 분모 0일 때 F1은 0이다. 실제 표본이 없는 유형은 별도 표시하고 오탐률·미탐률의 분모가 0이면 null을 기록한다.
- 모델을 고정한 관측 민감도다. 한 대를 뺄 때 실제 유형 자체가 사라질 수 있다. 창 수를 물리적 고장 수로 해석하거나 제외 결과를 새 검증 분할로 세지 않는다.
