# E-INF-E와 동일 로봇 정상 창의 센서 분포

[12월 19일에 정한 질문](../diagnosis-robot-sensitivity-20261219/README.md): E-INF-E와 정상 창에서 **같은 로봇의 과거 센서값**은 어느 방향으로 얼마나 다른가? [12월 18일 학습 계획](../diagnosis-run-weights-20261218/run_plan.json)의 두 fit만 각각 사용한다. 모델 평가나 특징 선정이 아니다.

## 비교 규칙

- 고정 Training NPZ·메타와 이전 소스·계획·보고서 해시를 확인한다. 기존 fit 로봇 목록으로 인덱스를 만들고 행·정답·로봇 코드·클래스별 건수 해시를 대조한다. E-INF-E가 있는 모든 fit 로봇을 포함한다. 로봇·분할을 합치지 않는다.
- [12월 17일 구간 감사](../diagnosis-fit-runs-20261217/README.md)의 창 수, 구간 수, 긴 세 구간의 비중을 함께 기록한다. 구간을 새로 자르지 않고 이전 전체 라벨 기준을 유지한다. 창 수나 창 쌍 수는 독립 고장 건수가 아니다.
- 직전 30관측의 batteryLevel, speed, degree, collision, obstacle(원래 채널 0·1·4·5·6)에 대해 평균, 모집단 표준편차, 마지막 10개 평균에서 첫 10개 평균을 뺀 값까지 15열을 모두 사용한다. 기존 `pdm_runtime.make_feature_matrix`의 0기반 150:165열이다. 위치·정적 맥락·대상 시점의 새 센서나 진단 설명은 비교하지 않는다.
- 한 로봇 안에서 E-INF-E 창 하나와 정상 창 하나의 모든 조합을 비교한다. 고장 쪽이 큰 쌍을 G, 작은 쌍을 L, 동점을 T로 세어 **(G − L) / (G + L + T)** 를 기록한다. 양수는 고장값이 큰 쌍이 더 많다는 뜻이다. 방향을 뒤집거나 최댓값을 고르지 않는다. 0만으로 두 분포가 같다고 판단하지 않는다.
- 동점은 float32 특징값이 정확히 같은 경우다. 사분위수는 float64에서 선형 보간한다. 그룹별 상수 여부를 기록하고, 표본이 없으면 해당 분포와 비교값은 null이다. 겹치는 이력과 로봇별 운행 조건의 차이가 있으므로 인과·유의성·일반화·분류 성능을 주장하지 않는다.

## 재현

```bash
python -m pytest -q tests/test_sensor_ranks.py
python src/audit_sensor_ranks.py \
  --data-dir data/datasets/robot-training-only-20261206-history-60s \
  --output data/experiments/diagnosis-sensor-ranks-NEW
```

실행 전 RAM 16GiB, macOS memory_pressure free 65%, 디스크 여유 78GiB. NPZ의 원시 배열 검증은 전체 Training 파일에 걸치며 비교 특징은 해당 fit 로봇의 두 라벨만 배치 추출한다. 창 쌍 행렬이나 전체 249열 복사본은 저장하지 않는다. 쓰기 예상 1MiB 미만(일시적 테스트 복사본 별도). 출력은 새 경로만 허용한다.

열별 원시 채널 재계산, 정렬·이진 탐색 건수와 별도 빈도 누적 계산, 사분위수와 정렬 순번 보간의 일치를 검사한다. 합성 검사와 실제 집계는 구분한다.
