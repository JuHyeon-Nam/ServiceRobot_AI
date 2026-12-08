# 사용 맥락 특징 제외 실험

실행일: 2026-12-08. E-INF-E의 로봇별 입력 차이를 기술하고, 사용 맥락3개를 제외했을 때의 영향을 고정 조건에서 비교하는 Training 내부 탐색 실험. 공식 Validation·운영 성능 평가와 구분한다.

## 확인한 특징 계약

`build_enhanced_dataset.parse_record`에서 `deviceData.totalOperationData`의 `batteryUse`·`batteryCycleCount`·`distance`를 숫자로 읽는다. 빌더는30개 선행 관측을 X, **정답 시점**의 맥락9개를 S로 저장한다. 세 값의 물리 단위·정확한 누적/초기화 규칙은 현재 코드만으로 확인할 수 없다. 원시 값0과 누락에 대한 기본값0을 혼동하지 않으며, 이번 NPZ는 앞선 엄격 파싱 빌드의 해시와 대응한다.

`pdm_runtime.make_feature_matrix`의249차원 순서:

| 인덱스(0부터) | 특징 |
|---|---|
| 0~149 | batteryLevel·speed·degree·collision·obstacle 5종×30관측 |
| 150~154 | 5종 평균 |
| 155~159 | 5종 표준편차 |
| 160~164 | 마지막10관측 평균−처음10관측 평균 |
| 165~239 | 5종 rFFT 절댓값의 bin0~14(Hz 단위 아님) |
| 240~248 | 정답 시점 맥락9개 |
| **243·244·245** | **batteryUse·batteryCycleCount·distance** |

x/y 좌표는 원시 X에는 있지만 이249차원에는 사용하지 않는다. `diagnosis_features.feature_names`로 순서를 명명하고 메타의 센서/맥락 순서가 다르면 실험을 거부한다. 온라인 계산 코드는 변경하지 않았다.

## 사전 고정 대조 조건

- 데이터: 기존 Training807,665윈도·23로봇. 공식 Validation/기존 운영 Booster 미사용.
- 분할: 전날100·2026의 로봇 구성 그대로 재사용. 새 독립 평가셋이나 추가 CV fold가 아님.
- 학습: 정상 전체 유지·제곱근 가중치·seed42·80회·CPU2스레드, eval_set/early stopping 없음.
- 대조군: full. 실험군: **without_usage_context**,243·244·245열만0으로 고정.
- 총4회 학습. 대조군 재학습은 새 특징 계산 경로와 같은 환경의 쌍 비교를 위한 의도적인 control이며 새 분할 성과로 세지 않음.
- 첫 fit 전에 `run_plan.json` 저장. 마스크 필드/정책은 실제 맥락 감사보다 먼저 고정. 결과에 따라 필드·분할·가중치를 재검색하지 않음.
- 변환에 라벨·정규화 통계·holdout 최솟값/최댓값을 사용하지 않음. 같은 상수 마스크를 fit/holdout 양쪽에 적용.
- 원본 배열/NPZ와 온라인 특징은 보존. 마스크 모델을 나중에 추론할 때도 동일한3열 마스크가 필요하므로,249차원이라는 이유만으로 기존 운영 추론이나 단독 평가에 그대로 연결할 수 없음.

## 실제 맥락 감사

`context_review.json`은 각 분할의 fit 로봇 전체 윈도만으로3필드의 범위를 계산하고, 로봇별 정상/E-INF-E 표본의 사분위수·범위 밖 건수·mainState 코드 빈도를 기술한다. 정규화 fitting·특징 자동 선택·원인 판정은 하지 않는다. 부재 클래스의 값은0으로 채우지 않고 `null`로 둔다.

E-INF-E가 있는4로봇의 관측값:

| 로봇 | E-INF-E 윈도 | batteryUse 중앙값(범위) | batteryCycleCount 중앙값 | distance 중앙값 | mainState |
|---|---:|---|---:|---:|---|
| 배송로봇01 | 4,563 | 125 (32~501) | 0 | 174,911.48 | DELIVERY4,553·STANDBY10 |
| 배송로봇02 | 196 | 138 (138~138) | 1 | 377,266.47 | DELIVERY196 |
| 배송로봇03 | 9,380 | 228 (124~273) | 3 | 479,904.94 | DELIVERY9,380 |
| 배송로봇04 | 134 | 65 (65~65) | 0 | 229,268.75 | OPERATION131·STANDBY3 |

분할100은02/04가 fit,01/03이 holdout.2026은 반대다. 분할100에서는 E-INF-E 학습 표본330개가 두 로봇의 특정 값에 집중한다. 하지만 세 필드의 holdout E-INF-E 값은 **전체 fit 클래스**의 min/max 안에 모두 들어온다. 범위 안이라는 사실이 클래스 조건부 분포 일치나 진단 일반화를 뜻하지 않는다. mainState도 로봇별로 다르며 이번 마스크에서는 유지한다. 위 관측만으로 자산 식별 지름길이나 인과 원인을 확정하지 않음.

## 실행

```bash
python src/ablate_diagnosis.py \
  --data-dir data/datasets/robot-training-only-20261206-history-60s \
  --output data/experiments/diagnosis-ablation-20261208-usage \
  --reference-report docs/experiments/diagnosis-stress-20261207/stress_report.json \
  --rounds 80 --data-kind aihub_recorded
```

새 출력 경로만 허용. 모델/원본/NPZ는 Git에 포함하지 않음. 입력/코드/참조 해시를 전후 비교하고 실패하면 계획·감사·부분 결과는 보존하되 최종 완료 보고서는 게시하지 않음. 합성 검증은 실제 모델 성능과 구분하며, 학습 결과는 완료 후 별도 기록한다. 기존 공식 Accuracy0.9329 / Macro-F1 0.5838·운영 모델/메타·사용자 UI 유지.
