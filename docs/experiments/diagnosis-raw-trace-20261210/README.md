# 대표 충돌의 원시 기록 추적

## 범위

12-09 충돌 감사의100/full fit 집합에서 저장 순서상 첫3개 패턴을 선택하고, 각 패턴에서 서로 다른 첫2개 라벨의 대표 행을 추적. 총6개 행·3로봇이며 무작위 표본이나 전체 충돌 검사가 아님. 고른 사례를 결과에 따라 교체하지 않음.

- NPZ 원본 행:268843/268832,337801/337800,458052/458036.
- 입력: Training 전용807,665윈도·23로봇의 동결 NPZ/메타, 저장된 감사 보고서와 읽기 전용 SQLite.
- 원시 입력: 동결 메타의 Training 라벨50개 ZIP 전체. 파일명으로 기록 위치를 가정하지 않고 스트리밍하며 선언한 자산/시각 구간만 보존.
- 비교: 직전30관측의7개 동적 값, 정답 시점9개 맥락, 정답 라벨, 기존249개 모델 특징의 정확한 float32 본문.
- 정답 시점 동적 센서는 비교용 별도 값이며30관측에 추가하지 않음. 기존 온라인 특징·창·라벨·운영 모델은 변경하지 않음.
- `errorData`의 오류 코드는 기존 라벨 파싱에만 사용. 오류 설명/사후 이력은 특징에 사용하지 않음. 실제 고장 발생 시점·코드의 물리 의미·단위까지 검증하는 절차는 아님.

계획은 원시 스캔 전에 `run_plan.json`으로 저장. 참조/DB/입력/코드 해시를 확인하고 원시 ZIP의 크기/해시를 동결 manifest와 대조. 실행 종료 시 다시 확인. DB와 원시 ZIP을 Git에 넣거나 압축 해제하지 않음.

## 자원 제한

NPZ 필수 배열 payload1,536MiB·descriptor128MiB 헤더 검사 후 로딩. ZIP 최대64개·압축 합계3GiB·개별 디렉터리200,000항목·JSON1,000,000개·JSON당8MiB·사례당 후보10,000개 제한. 사례당 최신30개 이력+대상1개만 보존하되 중복 시각 검사용 set은 후보 수만큼 보존. 한 ZIP의 중앙 디렉터리는 메모리에 읽음. 전체 peak RAM/압축 해제량/소요 시간 보장은 아님.

60초는 사전 고정한 인접 관측 공백 조건이며 최적 정책이 아님. 최대 탐색 구간은30×60초. ZIP 안의 순서에 의존하지 않고 시각으로 이력을 구성하며, 대상 포함31관측의 모든 인접 공백을 검사.

## 실행

```bash
python src/trace_diagnosis_raw.py \
  --base-dir "$AIHUB_BASE" \
  --data-dir data/datasets/robot-training-only-20261206-history-60s \
  --reference docs/experiments/diagnosis-conflicts-20261209/conflict_audit.json \
  --database data/experiments/diagnosis-conflicts-20261209/split-100-full.sqlite \
  --output data/experiments/diagnosis-raw-trace-NEW
```

`AIHUB_BASE`는 `Training/02.라벨링데이터`를 포함하는 원본 데이터 루트. 출력은 새 경로만 허용하며 기존 결과 덮어쓰기 금지. SQLite는12-09에 생성한 같은 파일의 해시가 필요. 실행 로그는 `training_events.jsonl`이지만 이번 명령은 학습을 수행하지 않음. CLI는6개 사례가 전부 일치하면0, 비교 불일치는2, 입력/계약/예산 위반은 실패로 종료.

## 코드 검증

새 합성16개·전체1,081개 통과. 합성 fixture는 ZIP 역순, 미지정 이력, 대상 센서 변화, 정확 재구성/DB 본문 대조, 누락/중복/공백·예산·해시·fit 소속 위반, 실패 보존·입력/DB/운영 파일 불변성을 검사. 이는 실제 데이터의 성능 평가가 아님.

공식 Validation·운영 Booster 미사용. 모델 fit/성능 평가·자동 승격 없음. 공식 Accuracy0.9329 / Macro-F1 0.5838 변경 없음.
