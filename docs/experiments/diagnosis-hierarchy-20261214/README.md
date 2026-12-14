# 계층형 진단의 고정 예산 비교

## 비교 목적

12-13 실험에서 고장→정상 미탐 감소가 정상 오탐과 고장 유형 오분류 증가를 동반. 이를 분리해 측정하기 위해 같은 입력에서 정상/고장 이진 모델과 고장 조건부8유형 모델을 학습하는 별도 후보 구현. 이 구조가 성능을 개선한다는 결론은 아직 없음.

기존 full numeric249개 값·직전30관측·대상 맥락/정답·동결 메타 유지. 원시 센서/정답/시간 창 변경, 명목형 재시도, 공식 Validation 사용 없음. 정상/고장 이진 라벨과 고장 local0..7 라벨은 기존 정답의 명시적 학습용 매핑이며 원본 정답을 수정하지 않음.

## 사전 고정 조건

| 항목 | 조건 |
|---|---|
| 데이터 | Training 전용807,665윈도·23로봇·인접 공백60초 |
| 분할 | 기존100/2026, 로봇 및 행 인덱스 해시 일치 필수 |
| 모델 예산 | 분할당 flat reference/binary/fault_type 각1개, 총6개 |
| 학습 | 각 최대80회·seed42·n_jobs2, eval_set/early stopping 없음 |
| 표본 | flat/binary는 fit 전부, fault_type은 fit의 실제 고장 행만 |
| 가중치 | 각 head fit 라벨로만 sqrt_balanced 계산·10 상한 후 평균1 재정규화 |
| 결합 | 정상=1-p_fault, 고장별=p_fault*q_type, 원래9클래스 순서의 argmax |
| 대조군 | 같은 실행에서 새로 학습한 flat numeric, 이전 전체 지표 재현 여부 기록 |

결합 규칙을 holdout으로 선택하지 않으며 별도 hard gate/임계값을 검색하지 않음. 이진 head가 고장을 선택해도 유형별 점수가 분산되면 최종 joint argmax는 정상일 수 있음. 이 불일치 건수와 이진 탐지의2클래스 지표를 최종9클래스 진단과 구분하여 저장.

각 head의 가중치는 학습 분포와 점수 해석을 바꿈. 정규화 점수라고 해서 보정된 실제 고장 확률이 되는 것은 아님. log-loss/ECE는 실제 모델 점수로 계산하는 탐색 지표이며 calibration 완료나 현장 고장 확률 정확성의 근거로 주장하지 않음. one-hot 가짜 확률 사용 없음.

## 구현과 산출물

`diagnosis_hierarchy.py`: 버전 있는 클래스 순서/normal 위치/local→global 매핑·soft joint 결합·두 native 모델의 해시/차원/목적함수/범주형 여부 검사·복원 추론. 단일 운영 Booster의 대체 파일이 아니라 별도 번들. 잘못된 역할/클래스 순서/해시/반복 수·다른 디렉터리/심볼릭 링크 모델 경로는 거부.

`benchmark_hierarchy.py`:12-13 numeric 참조의 입력/라운드/파라미터/인덱스 해시 확인, 전체 계획 선저장,6회 fit,9클래스 및 이진 지표·건수형 혼동행렬·로봇별 오류·가중치/학습 행/라벨/모델 해시·실행 이벤트 저장. 각 번들을 다시 로드해 전체 holdout의 점수가 원래 두 모델과 정확히 일치하는지 확인. 이는 저장/복원 검증이며 독립 데이터 평가가 아님.

원본 ZIP은 읽거나 해제하지 않음. 기존 NPZ/메타/운영3파일/사용자 UI 미수정. 실행 전 디스크71GiB·memory_pressure free56% 확인. 모델6개/보고서의 추가 쓰기256MiB 이내를 예상하며 강제 디스크/peak RAM 상한은 아님. 메모리에는 전체 원시 NPZ 배열과249-feature 행렬/fit·holdout 프레임이 일시적으로 존재. 외부 time -l 대신 perf_counter/resource.getrusage 사용. RSS는 프로세스 생애 peak이고 측정 루프 시간은 사전 로딩/특징 계산을 제외.

```bash
python src/benchmark_hierarchy.py \
  --data-dir data/datasets/robot-training-only-20261206-history-60s \
  --reference-report docs/experiments/diagnosis-nominal-20261213/nominal_report.json \
  --output data/experiments/diagnosis-hierarchy-NEW \
  --rounds 80 --data-kind aihub_recorded
```

출력은 새 경로만 허용. NPZ/모델은 Git 미포함. 일반 후보 선정/공식 비교/운영 승격 gate 유지, 부족한20윈도/2로봇 support는 진단용 보고서에 그대로 공개. 기존 두 holdout은 탐색에 재사용되며 겹치는 로봇을 독립 pooled 성능으로 합치지 않음. 과거 Validation 어휘 유래 가능성과 독립 고장 자산 부족도 그대로 남음.

## 코드 검증

신규 합성34개 통과. 실제6회 native fit과 fit-only 특징/라벨/가중치·fault-only 행 매핑·전체 holdout 예측·이진/최종 진단 분리·번들 점수 정확 재현·참조/인덱스/파라미터/클래스/모델 해시·실패 보존 검사. 합성 테스트 점수는 실제 AI-Hub 성능이 아님. 실제 결과는 학습 완료 후 별도 기록. 자동 선정/승격 없음. 공식 Accuracy0.9329 / Macro-F1 0.5838 유지.
