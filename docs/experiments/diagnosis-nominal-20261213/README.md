# 명목형 맥락의 고정 예산 비교

## 구현 근거

기존 `benchmark_diagnosis.py`는 `make_feature_matrix_batched`가 만든 float32 DataFrame을 `LGBMClassifier.fit`에 전달하며 `categorical_feature`를 지정하지 않았음.249개 특징 중247열 `context.deviceType`,248열 `context.mainState`는 동결 메타의 명목형 정수 코드. 순서가 있는 물리량으로 가정하지 않고 native categorical 분할과 비교할 필요가 있어 명시적 후보 추가.

[LightGBM 범주형 입력 문서](https://lightgbm.readthedocs.io/en/stable/Advanced-Topics.html#categorical-feature-support)에 따라 범주형 열을 명시적으로 지정. 음수/소수의 native 정수 변환을 허용하지 않고 동결 맵에 존재하는 정확한 정수인지 먼저 검사. 어휘는 이번 실험에서 다시 만들지 않음. 기존 맵이 과거 Validation 어휘를 포함했을 가능성은 그대로 한계로 유지.

`diagnosis_nominal.py`는 대상 두 열의 정책과 코드 검증/관측 범위 집계 담당. `benchmark_diagnosis.py`의 기본값은 기존 numeric이며 명시적 쌍 비교만 허용. 사용 맥락 마스크와 범주형 처리를 동시에 검색하는 구성은 거부. `compare_diagnosis_nominal.py`는 기존12-08 full 대조군 보고서의 입력/분할/라운드/해시를 검증하고 전체 계획을 첫 fit 전에 저장.

## 사전 고정 범위

| 항목 | 조건 |
|---|---|
| 데이터 | Training 전용807,665윈도·23로봇, 미지정 동적 이력만 포함·인접 공백60초 |
| 분할 | 기존100/2026, fit/holdout 로봇과 행 인덱스 SHA256 일치 필수 |
| 비교 | numeric / nominal_context, 총4모델 |
| 특징 | full249개 값 유지, 범주형 후보만247/248열 fit 인자 지정 |
| 표본/가중치 | 정상 전체 / sqrt_balanced, 학습 난수42 |
| 학습 | 각80회, early stopping/eval_set 없음, n_jobs2 |
| 기록 | 클래스/로봇별 P/R/F1/support·건수 행렬·정상 오탐·고장→정상 미탐·모델/입력/코드 해시·실행 로그 |
| 제한 | 기존 탐색 holdout 재사용, 최종 평가나 독립 CV/pooled 점수 아님 |

센서/맥락 값·정답·시간 창·온라인249-feature 계산을 바꾸지 않음. `errorData`의 정답/설명문을 특징에 추가하지 않음. 미등장 범주는 fit 관측 코드와 대조하여 설명용 건수만 저장하고 새 매핑/보간/대체 코드를 만들지 않음. 예측 시 기존 정수 코드를 native LightGBM에 그대로 전달하며 이를 pandas category 정렬 방식과 혼동하지 않음.

동결 맵은1~256개·0부터 연속인 정수 코드만 허용. 이는 이번 저차원 비교의 공학적 제한이지 모든 LightGBM 범주의 한계가 아님. 전체 원본 재해제/재빌드·감사용 DB 재생성 없음. 실행 전 디스크69GiB·시스템 memory_pressure free53% 확인. 고정80회·9클래스·63리프 설정의4개 텍스트 모델/보고서 추가 쓰기는256MiB 이내로 예상. 이는 사전 추정이며 강제 디스크 상한이나 peak RAM 보장이 아님.

## 실행

```bash
python src/compare_diagnosis_nominal.py \
  --data-dir data/datasets/robot-training-only-20261206-history-60s \
  --reference-report docs/experiments/diagnosis-ablation-20261208/ablation_report.json \
  --output data/experiments/diagnosis-nominal-NEW \
  --rounds 80 --data-kind aihub_recorded
```

새 출력 경로만 사용. 모델/대용량 NPZ/원본 ZIP은 Git 미포함. 새 모델에는 별도 `context_encoding`/`fit_arguments` 정책을 기록하며 차원249가 같다는 이유만으로 운영에 연결하지 않음. 자동 선정/승격 없음. 일반 학습의 표본·공식 비교 gate도 유지.

## 코드 검증

신규 합성35개·전체1,120개 통과. 합성 데이터의 실제 LightGBM4회 호출 시 같은 특징 행렬·행·라벨·가중치·생성 파라미터 확인, 후보에만247/248 전달·native Booster 범주형 파라미터 확인·저장 모델 복원. 코드/맵 범위·미등장 범주·분할/참조 해시·출력 보호·입력 변경/학습 실패 보존 검사. 이 결과는 실제 AI-Hub 성능 수치가 아님.

공식 Validation/운영 Booster 미사용. 기준 Accuracy0.9329 / Macro-F1 0.5838 변경 없음. 실제 학습 결과는 완료 후 별도 근거로 기록.

## 실제4회 학습 결과: 후보 미채택

실행 코드 커밋 `eec75e4`. [전체 결과](nominal_report.json)·[사전 계획](run_plan.json)·[루트 이벤트](training_events.jsonl)·[콘솔/측정 로그](training.log). 분할별 전체 클래스/로봇 지표와 로그는 [100](split-100/diagnostic_report.json), [2026](split-2026/diagnostic_report.json)에 보존. 모델4개 각각80회 학습 완료·입력/코드 전후 해시 일치. 두 numeric 대조군의 전체 평가 결과는12-08 full 결과를 재현.

| 내부 분할 | 처리 | Accuracy | Macro-F1 | 정상 오탐률 | 고장→정상 미탐률 | E-INF-E F1 |
|---|---|---:|---:|---:|---:|---:|
|100|numeric|0.909094|0.639874|0.017685|0.450457|0.063729|
|100|nominal_context|0.907808|0.638801|0.018649|0.420903|0.052302|
|2026|numeric|0.965329|0.661094|0.012791|0.173251|0.113312|
|2026|nominal_context|0.952730|0.655103|0.027065|0.146963|0.066901|

두 분할 모두 Macro-F1과 E-INF-E F1 하락. 고장 탐지의 미탐 감소만으로 고장 유형 분류까지 개선됐다고 볼 수 없음. 운영 모델 변경·자동 후보 선정/승격 없음.

| 분할 | 비교 항목 | numeric | nominal_context |
|---|---|---:|---:|
|100|정상 오탐 건수|2,900|3,058|
|100|전체 고장→정상 건수|11,279|10,539|
|100|E-INF-E 정답 건수|462|376|
|100|E-INF-E→정상 건수|10,540|9,802|
|100|E-INF-E→다른 고장 건수|2,941|3,765|
|2026|정상 오탐 건수|2,027|4,289|
|2026|전체 고장→정상 건수|3,526|2,991|
|2026|E-INF-E 정답 건수|143|181|
|2026|정상→E-INF-E 건수|1,549|3,872|

100 분할은 E-INF-E 정상 미탐이 줄어도 다른 고장으로의 오분류가 늘어 해당 유형의 recall/F1이 악화.2026 분할은 recall0.4333→0.5485지만 precision0.0652→0.0356으로 내려가 F1도 악화. 명목형 분할의 적용 여부와 진단 성능 개선 여부를 구분해야 함. 이번 결과는 이 고정 조건에 한정되며 모든 범주형 처리의 무효나 낮은 F1의 원인을 증명하지 않음.

## 검증 및 한계

- [native artifact 확인](artifact_verification.json): 실제 저장 모델4개를 다시 열어249개 특징/80회/파일 SHA256 확인. 범주형 후보의 native 특징247/248과 실제 categorical split914/773개 확인. 수치형 대조군에는 categorical split 없음. 모델 재로딩/구조 검사이며 별도 raw-data 추론 성능 재계산은 아님.
- 두 분할 모두 holdout의 미등장 범주 코드는0개. 따라서 이번 차이를 미지의 범주 때문이라고 설명할 근거는 없음. 클래스별/로봇별 분포 차이나 과적합의 부재까지 증명하지는 않음.
- E-RBT-N은 holdout5/4윈도·F1=1로 두 처리 모두 동일. E-INF-A는 holdout1/3,147윈도지만 각각 한 로봇뿐이며,2026에서는 두 처리 모두 해당 고장 정답0건. E-RBT-S는4/18윈도.20윈도/2로봇 기준 미달을 유지하며 가중치로 독립 고장 자산이 늘어난 것처럼 해석하지 않음.
- 두 분할 학습/평가 루프166.9201초·195.2665초. `/usr/bin/time -l` 벽시계369.63초, 모델/보고서 총13,525,254바이트(약12.9MiB). 이 바이트 수는 생성 파일 본문 합계이며 파일시스템 할당량/최대 쓰기 용량 보장은 아님.
- 외부 측정 래퍼는 macOS `sysctl kern.clockrate: Operation not permitted`로 종료코드1. Python의4회 완료 보고서/완료 이벤트와 입력 전후 해시를 확인했으며 학습 실패로 혼동하지 않음. peak RSS는 해당 측정 도구로 확보하지 못했으므로 추정 수치를 측정값으로 제시하지 않음. 성공처럼 보이게 로그를 지우거나 학습을 재실행하지 않음.
- 공개 근거 정합성4개 추가·전체1,124개 통과. CI는 저장 JSON/로그·건수형 지표·분할/해시 연결·native 확인 기록을 검사하며 원본 데이터 재학습이나 비공개 모델 독립 로딩을 하는 것은 아님. 학습 NPZ/동결 메타/운영3파일 해시 유지. 원본 ZIP은 이번 실험에서 읽거나 수정하지 않았으며 기존 사용자 UI 수정 미포함.

공식 Accuracy0.9329 / Macro-F1 0.5838 변경 없음. 다음은 정상/고장 탐지와 고장 유형 분류를 분리하는 계층형 후보를 검토. 기존249개 값/시간 창을 유지하고, 고정 예산·동일 내부 분할에서 flat 대조군과 비교하는 별도 진단용 실험으로 한정. 보정되지 않은 모델 점수를 실제 고장 확률로 주장하거나 운영에 자동 연결하지 않음.
