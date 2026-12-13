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
