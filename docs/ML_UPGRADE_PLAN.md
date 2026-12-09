# 모델·운영 고도화 계획

최초 기준일: 2026-10-07. 최근 갱신: 2026-12-09. 기존 진단·3D·정비 시스템을 유지하면서 검증 가능한 학습형 PHM 근거와 운영 신뢰성 확장. 아래 미완료 항목은 완료 약속이 아닌 후속 작업 계획. 원본 확보·입력 감사·Training 전용 전처리·분할 검사 후, 고정 예산의 별도 탐색 학습으로 진행. 공식 진단 성능 개선은 아직 미검증.

## 동일 입력·라벨 충돌 감사 (2026-12-09)

`diagnosis_collisions.py`·`audit_diagnosis_collisions.py` 추가. 저장된100/2026 분할의 fit 로봇만 full/without_usage_context 특징 감사. 모델 재학습·holdout 점수·새 마스크/seed 검색 없음. SHA256은 버킷 색인에만 쓰고 float32 특징996바이트 본문까지 확인해 같은 입력을 묶음. signed zero 정규화·반올림 없음·라벨/로봇/시각 지문 제외·대표 원본 행 번호 보존. 전체/클래스별 충돌과 E-INF-E/정상 직접 충돌을 구분.

원시 payload1,536MiB 헤더 사전 검사, 특징4,096행 배치·SQLite 캐시8MiB·주 DB2GiB×4·버킷 비교64개 제한. DB/저널/임시 파일과 전체 peak RAM 보장으로 과장하지 않음. 원시 Training 배열 전체 로딩/검사와 fit 특징만 감사하는 범위를 명시. 공식 Validation/운영 Booster·모델/메타/UI 미사용/미변경. 시간 정합성은 원시 이력까지 재검증한 것으로 기록하지 않음.

[계획·자원 예산·재현 명령](experiments/diagnosis-conflicts-20261209/README.md). 신규 합성28개·전체1,061개 통과. 강제 해시 충돌에서도 다른 내용 분리, float32 경계·교차 배치/로봇·원본/기존 결과·예산/입력 변경 보호 확인. 실제 감사는 아래 기록. 모델 성능이나 라벨 오류 원인으로 소급 해석하지 않음. 공식 Accuracy0.9329 / Macro-F1 0.5838 유지.

### 실제4개 감사 완료

각 fit618,646/628,843윈도에 full/세 열 제외 고정 감사 완료. full 입력 패턴589,324/611,072개, 서로 다른 라벨이 있는 패턴은 각각74개·해당 윈도1,301개. 제외 표현은 패턴588,786/610,732개, 라벨 충돌74개·윈도1,384개. 두 fit 집합과 표현이 겹치므로 독립/고유 관측으로 합산하지 않음. E-INF-E/정상 직접 충돌은4구성 모두0개. 이번 범위에서는 E-INF-E 낮은 F1을 이 직접 충돌로 설명할 근거를 찾지 못함. 0이 학습 가능성/일반화를 증명하지도 않음.

감사64.8926초·peak RSS약985.1MiB·DB약3.2GiB·입력/코드 전후 해시 일치. DB를 읽기 전용으로 검증하고 모든 충돌 패턴의 클래스/로봇별 대표 행149/150/149/150개를 원본 NPZ에서 재계산해 바이트/라벨/로봇/fit 소속 확인. 전체 감사 행 독립 재계산이나 원시 JSON 시간 정합성 검사는 아님. 공개 근거 검사4개·전체1,065개 통과. [상세 결과와 재검증 범위](experiments/diagnosis-conflicts-20261209/README.md).

다음은 대표 충돌의 원시 Training JSON·현재 동적 센서·선행30관측과 정답 시점 추적. 명목형 deviceType/mainState의 학습 처리도 코드 기준으로 검토한 뒤 필요시 고정 후보 비교. 라벨 수정·시간 창 변경·새 모델 성능 개선을 이번 감사 결과로 주장하지 않음. 운영 모델/메타/UI·공식 Accuracy0.9329 / Macro-F1 0.5838 유지.

## 사용 맥락 특징 제외 실험 (2026-12-08)

`diagnosis_features.py`로 기존249-feature 순서 명명·메타 순서 검사·비파괴 상수 마스크·로봇별 맥락 감사 추가. `batteryUse`·`batteryCycleCount`·`distance`는 정답 시점의 `deviceData.totalOperationData`에서 읽는 맥락으로 인덱스243~245. 단위/누적 규칙은 코드만으로 확인 불가. 온라인 `pdm_runtime`·일반 학습 gate 변경 없음. `benchmark_diagnosis` 기본 full 동작·기존12조합은 유지하고, 명시적 paired full-feature control이 있을 때만 같은 가중치에서 특징 비교 허용. 통계/라벨 fitting 없이 같은3열0 마스크를 양쪽에 적용.

`ablate_diagnosis.py`는 전날 stress 보고서의 같은 NPZ/메타·완료된100/2026 로봇 분할을 확인하고 계획을 선저장. 정상 전체·제곱근 가중치·seed42·80회 고정으로 full/without_usage_context 각각 학습. 총4회, 대조군 재학습은 같은 환경의 쌍 비교 목적이며 새 독립 평가로 세지 않음. 공식 Validation/운영 Booster 미사용·자동 선택/승격 없음.

[사전 계획·특징 계약·실제 맥락 감사](experiments/diagnosis-ablation-20261208/README.md). E-INF-E의 로봇별 맥락 중앙값과 mainState 분포 차이 확인.100 분할의 학습 E-INF-E는330개·2로봇으로 batteryUse가 각각138/65에 고정되지만, holdout 값이 전체 fit 범위 밖인 경우는0개. 전역 범위 안이어도 클래스 조건부 분포가 같다는 뜻은 아님. 지름길 학습/인과 원인으로 확정하지 않음. 정책은 이 감사를 보기 전에 고정.

신규 합성28개·전체1,029개 통과: 실제2분할×2정책 학습 연결, 동일 행/가중치·3열만 변경·원본 보존·249순서·fit-only 범위·holdout 변경에도 fit 기준 불변·빈 클래스 null·잘못된 정책/메타/참조/실패/입력 변경 검사. 실제 학습 결과는 아래 기록. 마스크 모델은 동일 정책을 추론에도 적용해야 하며 차원 일치만으로 운영 호환이 아님. 공식 Accuracy0.9329 / Macro-F1 0.5838 유지.

### 실제 비교 완료: 일괄 제외안 채택하지 않음

실제4개 모델 각각80회 학습·평가 완료. 분할별 학습/평가216.4554초·276.2254초, 입력/코드 전후·모델4개 해시 일치. 두 full 대조군은 전날 같은 조건의 전체 메트릭을 재현. 세 열 제외 후 Macro-F1은100 분할0.639874→0.587831,2026 분할0.661094→0.543580으로 모두 하락. E-INF-E F1도0.0637→0.0419 /0.1133→0.0586으로 악화.100 분할에서 정상 미탐 감소가 다른 고장으로의 오분류 증가를 동반했고,2026 분할은 Accuracy가 높아져도 고장→정상 미탐률 악화. 개선안 채택·자동 운영 승격 없음.

[전체 결과와 실패 해석](experiments/diagnosis-ablation-20261208/README.md). 이 결과로 인과적 필수성이나 지름길 부재까지 증명하지 않음. 추가4개 공개 근거 검사로 해시·마스크/동일 파라미터·클래스별 수치·로봇 합계·전날 full 결과 재현·로그 순서를 확인, 관련57개·전체1,033개 통과. 다음은 fit 내부의 E-INF-E/정상 구별 가능성·동일 특징/다른 라벨 충돌·시계열 정답 정합성 검토. errorData를 특징으로 넣거나 holdout 최고값을 찾는 방식으로 우회하지 않음. 공식 Accuracy0.9329 / Macro-F1 0.5838 및 운영 모델/메타/UI 변경 없음.

## 로봇 분할 민감도 검증 (2026-12-07)

`stress_diagnosis.py` 추가. 12-06의 최고 점수만으로 일반화를 주장하지 않고, 사전 고정 시작 seed100·2026에서 정상 전체/최대3배 × 무가중/제곱근 가중치4조건 비교. 학습·샘플링 난수는42 고정, 분할 난수와 분리. 모델별80회, eval_set/early stopping 없음. 전체 계획을 첫 fit 전에 저장하며 전날/이번 요청과 분할이 같으면 건너뛰고 유리한 대체 seed를 찾지 않음.

같은 Training NPZ/메타와 전날 보고서의 해시·로봇 분할 대응 검사. 분할별 표본 부족과 holdout 사이 로봇 중복·E-INF-E 미탐 집중도 기록. 겹치는 holdout의 혼동행렬을 독립 pooled 성능으로 합치거나 최고 분할을 선정하지 않음. 공식 Validation/운영 Booster 미사용·일반 후보 gate 및 운영 모델/메타/UI 유지.

[사전 계획과 재현 명령](experiments/diagnosis-stress-20261207/README.md). 실제 계획은 새 분할2개·8회 학습이며 holdout에 청소로봇03이 겹침.2026 분할은 E-INF-A가 fit1 / holdout3,147윈도라 대표성 부족을 명시. 결과를 보고 분할을 변경하지 않음. 코드 검증: 신규 합성30개·전체997개 통과. 고정 학습 난수·분할 변경·중복/구성 불가 건너뛰기·점수 기반 대체 탐색 금지·계획 선저장·실패/입력 변경 보존·로봇별 행렬 합계/0분모 검사 포함. 실제 실행 결과는 아래 기록. 공식 Accuracy0.9329 / Macro-F1 0.5838은 변경 없음.

### 실제 스트레스 실험 완료

두 분할·8개 모델 각각80회 학습 완료. 입력/코드 전후 해시·저장 모델8개 해시 일치. 분할별 학습/평가330.0244초·392.3159초. 정상 전체/무가중→제곱근 가중치의 Macro-F1은100 분할0.521604→0.639874,2026 분할0.560998→0.661094. 최대3배/제곱근 방식은0.635019/0.660154로 전날 관측 최고0.687039의 분할 민감성 확인. 별도 분할에서 새로 학습한 방식 비교이며 같은 운영 모델의 성능 하락이나 독립 최종 평가가 아님.

주요 한계: 두 새 분할에서도 Macro-F1 상승 약0.1183/0.1001 중 E-RBT-N4~5윈도의 F1 0→1 기여가 각각0.1111.100 분할 E-INF-E 정상 미탐은13,645→10,540개로 줄었지만 다른 고장으로의 오분류는292→2,941개로 늘고 recall은3.3%에 그침.2026 분할 E-INF-E F1은0.2083→0.1133으로 악화. Accuracy97.3%인 무가중 모델도 E-INF-A3,147개를 해당 고장으로 하나도 맞히지 못함. 클래스/로봇 대표성과 고장 유형별 진단을 함께 봐야 하며, 과거 공식 Macro-F1 원인으로 소급 확정하지 않음.

[전체8조합·실행 로그·클래스/로봇별 근거](experiments/diagnosis-stress-20261207/README.md) 공개. 합성/코드 테스트와 별도로 실제 근거 정합성 검사4개 추가, 관련54개·전체1,001개 통과. 다음은 E-INF-E 입력의 로봇별 분포 검토·fit-only 특징 ablation이며 동일 seed 실험을 반복하지 않음. 추가 독립 E-INF-A 고장 자산 필요. 공식 평가·자동 승격·운영 모델/UI 변경 없음.

## 고정 예산 진단용 학습 (2026-12-06)

20윈도·2로봇은 공학적 표본 검사 기준이며 모든 탐색 학습을 금지하는 조건은 아님. 12-06 사용자 요청에 따라 표본 부족을 숨기지 않는 **진단용 benchmark**를 일반 후보 선정 경로와 분리. `train_diagnosis.py`의 표본 gate·후보 선정·공식 비교·승격 조건은 변경하지 않음. 이전 시간 분할 질문에 대한 답변을 기다리느라 전체 개발을 중단하지 않으며, 시간 분할의 미승인 예시 날짜를 자동 채택하지도 않음.

`src/benchmark_diagnosis.py`:

- Training NPZ만 읽고 고정 seed42의 기존 로봇 holdout 재사용. 모든 클래스가 양쪽에 있어야 함. 공식 Validation과 기존 운영 Booster는 읽거나 평가하지 않음.
- 정상 전체/최대2·3·5배 × 무가중/제곱근 역빈도/역빈도 가중치의 12조합. 가중치는 기존 `class_weights`의 10 상한 적용 후 평균1 재정규화 방식 재사용.
- 조합별 같은 고정 회수 학습. `fit`에 `eval_set`·early stopping을 전달하지 않고 holdout으로 반복 회수를 정하지 않음. seed·공백 조건 재검색이나 자동 최적 후보 결정 없음.
- 클래스별 precision/recall/F1/support·건수형 혼동행렬·로봇별 오류·정상 오탐·고장→정상 미탐 저장. 최소20윈도/2로봇 검사 결과와 부족 사유도 그대로 보존.
- 실험별 모델·JSON·JSONL 실행 기록, 입력/코드/모델 SHA256·분할 인덱스 해시·환경·설정 보존. 새 경로만 허용하고 입력/코드 해시는 실행 전후 비교. 운영 파일명·메타를 생성하지 않으며 모든 경우 승격 불가.

```bash
python src/benchmark_diagnosis.py \
  --data-dir data/datasets/robot-training-only-20261206-history-60s \
  --output data/experiments/diagnosis-benchmark-20261206-fixed80 \
  --rounds 80 --seed 42 --data-kind aihub_recorded
```

60초는 성능을 보기 전에 고정한 탐색용 인접 관측 공백 상한이며 최적 연속성 정책이 아님. `--include-unassigned-history`·동결 인코딩·엄격 파싱으로 실제 Training 전용807,665윈도 생성. 미지정 기록은 센서 이력에만 사용하고 정답/맥락으로 사용하지 않음. ZIP 통째 해제·원본 수정·공식 Validation 접근 없음.

구현 검증: 합성20개·전체963개 통과. 실제 LightGBM 12조합 호출, 동일 분할/샘플링·가중치, early stopping 미사용, support 미달 기록, 기존 일반 후보 gate 유지, 운영/입력 보호·해시 변경 중단 확인. 이 테스트 수는 실제 모델 성능이 아님.

### 실제12조합 학습 완료

fit18로봇638,220윈도 / holdout5로봇169,445윈도.12개 모델 각각80회 학습·저장, 학습/평가 루프884.2982초, 입력/코드 해시 전후 일치. 기존 운영 Booster·공식 Validation은 평가하지 않음. 새로 학습한 동일 조건의 무가중 reference를 비교 기준으로 사용.

| 조건 | 내부 Accuracy | 내부 Macro-F1 | 정상 오탐률 | 고장→정상 미탐률 |
|---|---:|---:|---:|---:|
| 정상 전체·무가중 reference | 0.924630 | 0.543131 | 0.028255 | 0.273600 |
| 정상 전체·제곱근 가중치 | 0.926401 | 0.673767 | 0.039673 | 0.216044 |
| 최대3배·제곱근 가중치(관측 최고 F1) | 0.925852 | 0.687039 | 0.042451 | 0.207034 |

**공식 Accuracy0.9329 / Macro-F1 0.5838과는 다른 데이터·분할의 내부 탐색 점수이며 직접 성능 개선으로 비교하지 않음.** 최고 관측값도 E-INF-A1윈도·E-RBT-N6윈도·E-RBT-S9윈도라는 희소 보류 표본 한계를 가짐. E-INF-A·E-RBT-S F1은0. 정상 전체 조건의 가중치 비교에서 Macro-F1 상승 약0.1306 중 약0.1111은 E-RBT-N6윈도의 F1이0→1로 바뀐 영향. E-INF-E 미탐8,324→6,507개 감소도 확인했지만 정상 오탐이 증가. 최고값만 제시하거나 불균형을 유일한 원인으로 확정하지 않음. 12조합 중 역빈도 가중치4개는 정상 오탐5% 초과. 자동 선택/운영 승격 없음.

[실험 상세·12조합 표·클래스별 결과·재현 명령](experiments/diagnosis-benchmark-20261206/README.md). 해당 폴더에 실제 JSON 보고서·실행 로그·전처리 메타/검사 결과 공개. 모델/원본/NPZ는 로컬 실험 경로에만 보존. 공개 수치와 건수형 혼동행렬·로봇별 합계·분할 지원·실행 로그·해시 연결의 정합성 검사4개 추가, 전체967개 통과. 실행 이후 분할 메타에 클래스 포함 조건의 최대64회 시도와 모델 점수 미사용을 명시했으며 학습 계산은 변경하지 않음. 실행 코드 버전과 당시 해시를 상세 문서에 보존.

후속 우선순위는 E-INF-E의 로봇별 오류 집중도·특징 분포 점검과 사전 고정한 독립 로봇 보류 계획의 반복 평가. 같은 holdout의 최고값만 높이거나 새 Validation 결과 없이 기존 공식 수치를 교체하지 않음.

## 시간 분할 제안의 실행 전 점검 (2026-11-25)

`audit_diagnosis_temporal.py` 추가. Training 전용 NPZ의 `y`·`groups`·`target_times`만 로딩해 지정한 날짜의 분할 계획과 양쪽 클래스별 윈도/로봇 수를 기록. X/S는 NPY 헤더만 확인하고 본문·249-feature 행렬·Booster는 로딩하지 않음. ID/시각/라벨의 헤더 크기·형식·정합성과 합계128MiB payload 예산을 먼저 검사. 예산은 peak RAM 보장이 아님. 입력/메타 SHA256은 읽기 전후 비교.

```bash
python src/audit_diagnosis_temporal.py \
  --data-dir data/datasets/robot-training-only-20261124-history-10s \
  --cutoff 2024-11-01T00:00:00Z --min-selection-rows 20 --min-selection-assets 2 \
  --data-kind aihub_recorded --report data/experiments/temporal-preparation-001.json
```

이 명령의 날짜는 **예시로 사전 명시한 하나의 경계**이며 최적/승인된 정책이 아님. 라벨별 부족이 확인되어도 날짜를 재검색하지 않음. 보고서 `protocol_status=proposal_not_approved_or_selected`, `authorized_for_training=false`, `requires_user_scope_approval=true` 고정. 종료0은 제안의 표본/경계 검사 통과일 뿐 승인·학습 준비·성능 통과가 아니며, 미달 시 보고서를 저장하고 종료2. 원본 재처리·모델 fit·공식 평가 없음.

### 실제 후보 점검 결과

11-24 생성한 412,125윈도 후보를 예시 UTC 경계로 **실행 전 점검**. 300초 이력 상한에 따라 로봇별 경계 중첩을 검사하고 아래처럼 분류. 데이터/메타 해시는 전날 CRC/수치 검증 산출물과 일치.

| 분류 | 윈도 수 |
|---|---:|
| 학습 후보(경계 이전) | 87,786 |
| 검증 후보(경계 이후·학습에 존재한 로봇) | 169,748 |
| 경계 중첩으로 제외 | 0 |
| 학습에 등장하지 않은 미래 로봇으로 제외 | 154,591 |
| 합계 | 412,125 |

이 날짜에서는 학습 후보에 정상87,049개·E-RBT-B737개만 존재하고 **나머지7개 클래스는0개**. 검증 후보에도 E-RBT-N은0개라 양쪽 표본 검사 미달, 종료2로 보고서 저장. 시간 분할을 추가한다고 자동으로 9상태 재학습 근거가 생기지 않음을 보여주는 제안 점검 결과이며, 원래 Macro-F1의 원인 확정이나 새 모델 성능이 아님. 날짜를 바꿔 재시도하거나 이 조건으로 학습을 실행하지 않음.

검증 후보169,748개의 **선언된 이력 시간 하한**이 해당 로봇의 마지막 학습 정답보다 뒤임을 확인. 실제 X/S 본문·전체 NPZ CRC·개별 원시 이력 시각은 이번 도구에서 다시 검증하지 않았으므로 누출 부재의 무조건적 증명으로 해석하지 않음. 겹치는 검증 윈도도 독립 고장 사건이 아님.

로컬 근거: `data/experiments/temporal-preparation-20261125/report.json`·`run.log`. descriptor payload64,291,500바이트, 실행12.334초·peak RSS311,771,136바이트. 코드/입력/참조 메타 해시·원래 행 수·제외 사유·클래스별 표본·메타 계약·미승인 상태 포함. 디스크 여유 약12GiB에서 새 NPZ·특징/모델 없이 수행.

검증: 신규 합성15개·전체943개 통과. descriptor만 로딩, 센서 본문/특징/fit/운영 Booster/Validation 미사용, 라벨을 바꿔도 분할 계획 동일, 고정 경계·미달 클래스 보존·payload 예산·잘못된 계약/시각/라벨·입력 변경·보고서 보호 확인. 사용자 답변 전 시간 분할 학습 합의나 모델 평가로 기록하지 않음. 기존 로봇 독립 gate·원본·운영 모델/메타·사용자 UI와 Accuracy0.9329 / Macro-F10.5838 유지.

다음 실제 학습의 일반화 범위/평가 프로토콜은 사용자 답변과 부족 클래스의 대표성 검토가 필요. 동일한 예시 날짜 점검이나 준비 기능을 매번 반복해 성과로 기록하지 않음.

## 시간 분할의 누출 차단 코드 준비 (2026-11-25)

`diagnosis_temporal.py` 추가. 11-24 제안한 시간 분할 탐색의 평가 범위 동의는 아직 확인되지 않아, **모델 학습/평가 없이 프로토콜·경계 검사만 구현**. 기존 `asset_holdout`·선택 gate·학습 실행 경로와 분리.

- `history_span_bound`: 기존 30선행관측·정답시점맥락, 시각 정렬/중복 거부, 명시적 인접 공백 제한 계약이 있을 때만 이력 시간 길이 상한 계산. 30관측과 정답까지의 30개 간격 × 10초 = 최대300초. 실제 개별 이력 시작 시각을 독립적으로 다시 읽어 검증한 값은 아니며 메타데이터 계약 기반의 보수적 상한.
- `purged_temporal_holdout`: 하나의 명시적 UTC 전역 경계 이전은 학습 후보, 이후는 검증 후보. 같은 로봇의 마지막 학습 정답 시각보다 검증 이력 하한이 **엄격하게 뒤**인 윈도만 유지. 경계 시각이 같아도 폐구간 중첩으로 제외. 로봇별 다른 날짜를 임의로 골라 전역 시간 순서를 뒤집지 않음.
- 학습에 등장하지 않은 미래 로봇은 별도 집계 후 제외. 범위는 기존 로봇의 미래 시점 제안이며 신규 로봇 일반화나 공식 Validation 평가가 아님.
- 라벨을 입력받지 않아 분할 날짜·제외 여부에 라벨을 사용하지 않음. 클래스 포함 여부를 보고 날짜를 다시 찾는 검색 없음. 원래 행 인덱스를 반환하고 시각/ID 배열은 수정하지 않음.
- 전역 비교를 위해 timezone-aware ISO8601만 허용. UTC 정규화 후 같은 로봇/정답 시각 중복·누락/비정상 ID·배열 불일치·나노초 overflow/underflow 및 불명확한 이력 계약을 거부.
- 학습/검증이 비어 있으면 `both_sides_nonempty=false`, 실제 검증 행이 없으면 `declared_interval_bounds_disjoint=null`·검사 행0으로 표시. 중첩 제거 성공과 클래스별 표본 충분성·모델 성능·학습 준비 완료를 구분.

신규 합성 테스트36개·전체928개 통과. [GitHub CI](https://github.com/JuHyeon-Nam/ServiceRobot_AI/actions/runs/45566051041)에서도 Python3.11 928개·Docker 검사 통과. 임계값 동일/1ns 차이·다른 UTC offset·로봇별 시각·행 순서 무관성·전역 순서·반복/중복 시각·빈 양쪽·메타/기간 오류·입력 불변성 확인. 실제 원본 재처리·특징 행렬·모델 fit·시간 분할 성능 평가·공식 Validation 접근 없음. 원본·기존 후보·운영 모델/메타·사용자 UI와 Accuracy0.9329 / Macro-F1 0.5838 유지.

다음은 실제 준비된 Training 후보의 ID/정답 시각/라벨만 읽는 **실행 전 점검**. 날짜 조건은 사전에 하나로 명시하고, 품질/표본 부족을 이유로 유리한 날짜를 검색하지 않음. 답변 전에는 시간 분할 학습 합의나 모델 실험 성과로 기록하지 않음.

## 미지정 센서 이력의 실제 전처리 후보 (2026-11-24)

`build_enhanced_dataset.py --include-unassigned-history` 추가. 기존 기본 동작은 그대로 유지하고 **명시적 Training 전용 실험**에서만 미지정 센서를 이력에 포함. `--training-only`·`--encoding-meta`·`--max-gap-seconds`·`--reject-malformed-records`가 모두 필요하며, 보호 옵션이 없으면 원본 읽기 전에 거부. 공식 Training/Validation 전체 빌드에는 적용하지 않음.

```bash
python src/build_enhanced_dataset.py --base-dir /path/to/AIHub \
  --out-dir /path/to/new-history-experiment --encoding-meta data/processed/enhanced_meta.json \
  --training-only --include-unassigned-history --max-gap-seconds 10 --reject-malformed-records
```

- 모든 이력 기록의 원시 동적 센서 7개가 존재하고 유한·float32 표현 가능해야 함. 0 기본값으로 채우지 않고 부적합 기록에서 중단.
- 정답이 있는 기록은 숫자 맥락·crowd·고정 범주도 검사. 미지정 기록의 맥락은 미등록 값이 있어도 **인코딩하거나 출력 S에 넣지 않음**. 센서만 사용. 정답 시점의 deviceType/mainState·맥락 사용, 미지정 정답 및 정상 라벨 대입 없음.
- 기존과 같은 30개 선행 관측 X·정답 시점의 S/y 유지. 로봇별 정렬·중복/혼합 시간대 거부·대상 시점까지의 공백 검사·groups/target_times 보존.
- 출력 디렉터리 비덮어쓰기, 메타 마지막 게시, 새 모드의 Training ZIP 읽기 전후 SHA256 비교·코드 해시·`history_policy` 기록. 공식 Validation/관제 재생 파일·모델 생성 없음.

### 실제 생성·검증

`data/datasets/robot-training-only-20261124-history-10s`에 412,125윈도·23대 생성. NPZ 11,482,199바이트. 이전 10초 후보 409,639윈도 대비 2,486개 증가했고, 실제 미지정 이력을 포함하는 출력도 2,486윈도. 10초는 전날과 같은 탐색 조건이며 최적 정책이나 운영 채택을 의미하지 않음.

| 주요 클래스 | 기존 10초 후보 | 새 10초 이력 후보 | 새 후보 로봇 수 |
|---|---:|---:|---:|
| E-INF-A | 2,440 | 2,440 | 2 |
| E-RBT-N | 2 | 2 | 2 |
| E-RBT-S | 40 | 41 | 8 |
| 정상 | 344,810 | 346,677 | 23 |

모든 클래스의 실제 건수/로봇 수가 전날 시각 기반 가정의 10초 결과와 일치. 전체 후보 938,454 = 미지정 정답 제외 28,318 + 정답 공백 제외 498,011 + 출력 412,125. 정답 후보 910,136개만 공백 검사 대상으로 집계. NPZ 전체 CRC·센서/맥락 float32 유한성·로봇별 정답 시각 정렬/유일성 확인. 기존 두 후보의 NPZ/메타 해시도 유지. 249-feature 계약은 합성 연결 검사에서 확인했고 실제 대형 특징 행렬은 생성하지 않음.

실제 선택 표본 검사(seed42·최소20윈도/2로봇)는 종료2로 미달 보고서 저장. selection의 E-INF-A1윈도/1대·E-INF-E2,922윈도/1대·E-RBT-N1윈도/1대·E-RBT-S14윈도/3대가 미달. 필요조건에서도 E-INF-A·E-RBT-N의 로봇 부족은 해소되지 않음. 전처리 완료와 학습 준비 완료는 별개이며, 최소 기준 완화·새 모델 fit·공식 평가·자동 승격 없음. Accuracy 0.9329 / Macro-F1 0.5838 유지.

로컬 근거 `data/experiments/history-build-20261124/`: `build.log`, 재현 검사 `verify.py`·`verification.json`·`verification.log`, `support.json`·`support.log`. NPZ SHA256 `8cd6c5cd56ba8ca572b489f941a8720ebb1a3a1fb1f76bda953d6c1ce506a165`, 메타 SHA256 `c5d67e90a2d9a29d4b9196253ea6ea5cebd3d3e6e2c323fe2423a0ce5700c6b9`. 원본·운영 모델/메타·사용자 UI 유지.

검증: 신규 합성18개·관련77개·전체892개 통과. 실제 X/S/y·시각/로봇 정합성, 미지정 맥락 미사용(미등록 범주·NaN 맥락 포함), 기존 기본 경로 회귀·품질 미달 중단·CLI 보호 조건·원본 변경 중단 확인. 독립 로봇 자료 추가 또는 별도 평가 범위 합의가 다음 학습 단계의 제약. ‘기존 로봇의 미래 시점’ 시간 분할 탐색 실험을 병행할지는 사용자에게 질문했으며, 답변 전에는 합의 완료나 해당 실험 실행으로 기록하지 않음.

## 미지정 이력의 원시 입력 품질 (2026-11-24)

`diagnosis_record_quality.py`·`audit_diagnosis_quality.py` 추가. Training ZIP을 풀지 않고 원시 필드를 검사하여 정답 있음/미지정/라벨 누락을 분리 집계. 이력용 동적 센서 7개와 정답 시점의 숫자·범주 맥락을 별도로 검사. 누락·null·변환 실패(기존 파서에서 0 기본값 적용)와 실제 값 0을 구분하고, 비유한 수·float32 범위 초과도 기록. 숫자 문자열·bool은 기존 float 파서와 호환. 물리적 센서 정확도·보정 상태·단위/현장 허용 범위까지 보장하는 검사가 아님.

```bash
python src/audit_diagnosis_quality.py --base-dir /path/to/AIHub \
  --encoding-meta data/processed/enhanced_meta.json \
  --report data/experiments/input-quality-001.json
```

| Training 기록 종류 | 기록 수 | 동적 센서 필드 통과 | 정답 시점 맥락 필드 통과 |
|---|---:|---:|---:|
| 정답 있음 | 910,709 | 910,709 | 910,709 |
| NOT_ASSIGNED | 28,435 | 28,435 | 28,433 |
| 라벨 누락 | 0 | 0 | 0 |

미지정 2개 기록의 `mainState`는 동결 인코딩에 등록되지 않은 값. 해당 맥락을 정답 입력으로 쓰면 안 되지만, 별도 실험에서 동적 센서 이력만 사용하는 것과는 구분. 미지정을 정상 정답으로 대체하지 않음. 알려지지 않은 정답 라벨은 별도 건수로 기록하며 센서/맥락 필드 통과와 혼동하지 않음.

Training JSON 939,144개·50 ZIP에서 파싱 오류·미등록 정답 라벨·잘못된 로봇 ID/시각·중복 시각·혼합 시간대는 발견되지 않음. ZIP/동결 메타 해시는 전날 시각 감사와 일치. 공식 Validation 미읽기, 원본/운영 모델/메타/사용자 UI 유지. 감사는 품질 이슈가 있어도 보고서를 남기며 학습 준비 또는 모델 성능 판정을 하지 않음.

로컬 근거: `data/experiments/input-quality-20261124/report.json`·`run.log`. 실제 실행 46.621초·peak RSS 319,258,624바이트. 시각 키를 메모리에 유지하므로 고정 메모리 보장은 아님. 디스크 여유 약 18GiB에서 원본 압축 해제·대형 특징 행렬 생성 없이 실행.

검증: 신규 합성 22개·전체 874개 통과. [GitHub CI](https://github.com/JuHyeon-Nam/ServiceRobot_AI/actions/runs/45345713554)에서도 Python3.11 874개·Docker 검사 통과. 0/누락/null/변환 실패/비유한·초과 값, 이력/맥락 분리·원본 보존·잘못된 시각/ID·JSON/ZIP 실패·보고서 보호·소스 해시 변경 검출 확인. 실제 학습·성능 향상 없음. Accuracy 0.9329 / Macro-F1 0.5838 유지. 다음은 미지정 센서만 이력에 포함하는 명시적 Training 전용 전처리 후보 구현.

## 로봇 holdout의 클래스별 필요조건 (2026-11-23 오후)

`diagnosis_evaluation.class_holdout_bounds` 추가, Training 전용 `audit_diagnosis_holdout.py`의 단일/반복 보고서에 `class_holdout_bounds` 포함. 명시한 검증 최소 조건과 별도로 학습에는 클래스당 최소 1윈도·1로봇을 남기는 조건을 사용. 클래스별 총 윈도/로봇 수 부족과, 반대편에 필요한 로봇 수·윈도 수를 남긴 뒤 가능한 윈도 수의 **상한**을 계산. 실제 로봇별 건수·부족량·사유 기록.

최소 로봇 수가 학습 1 + 검증 2이면 같은 클래스에 총 3대가 필요. 윈도 복제·언더/오버샘플링·seed 검색으로 이 수를 늘릴 수 없음. 윈도 수 상한은 반대편에 배정해야 하는 로봇들의 최소 관측 수와 최소 윈도 수를 차감해 계산. 상한을 충족하지 못하면 불가능하지만, 충족해도 개별 로봇을 쪼갤 수 없는 제약과 클래스 간 공유 로봇 때문에 실제 분할이 없을 수 있음.

따라서 `necessary_conditions_passed`는 **필요조건 검사**일 뿐 분할 가능/학습 준비 판정이 아님. `joint_split_feasible=null`, `split_search_performed=false`, `policy_changed=false` 명시. 기존 20% 로봇 holdout·64회 클래스 포함 검색·선택 표본 gate·학습 코드·운영 모델은 바꾸지 않음. 전체 보고서 종료 코드는 기존 선택 표본 gate 판정 유지. 클래스별 최소 20윈도·2로봇은 개발용 공학 조건이며 통계적 신뢰성의 보장이 아님.

### 실제 Training 점검

| 입력 / 클래스 | 전체 윈도 | 해당 로봇별 윈도 | 필요한 전체 로봇 | 확인된 부족 |
|---|---:|---|---:|---|
| 미적용 / E-INF-A | 3,148 | 배송로봇02 3,147 / 배송로봇03 1 | 3대 | 실제 2대, 1대 부족 |
| 10초 / E-INF-A | 2,440 | 배송로봇02 2,439 / 배송로봇03 1 | 3대 | 실제 2대, 1대 부족 |
| 10초 / E-RBT-N | 2 | 안내로봇05 1 / 안내로봇07 1 | 3대 | 1대·19윈도 부족(학습1+검증20 대비) |

두 입력 모두 필요조건 미충족. 이미 저장된 seed42 선택 분할·클래스별 support·입력/메타 해시는 이전 반복 감사와 일치하고, 기존 gate 미달인 종료 2로 보고서 보존. 공식 Validation 미읽기, 특징 계산·모델 학습·성능 평가 없음. 위 결과는 현재 데이터·명시한 정책의 제약이지 과거 Macro-F1 하락 원인 확정 자료가 아님. Accuracy 0.9329 / Macro-F1 0.5838 유지.

로컬 근거: `data/experiments/holdout-bounds-20261123/{unfiltered,gap-10s}.json` 및 `.log`. 신규 합성 테스트 19개·관련 93개·전체 852개 통과. 작은 예제의 모든 로봇 배정을 열거해 실제 가능한 분할을 잘못 거부하지 않는지 확인하고, 필요조건을 통과해도 분할 불가능한 반례를 함께 검증. 기존 단일/반복 CLI·입력 보존·정책/범주 검사를 유지.

다음은 미지정 이력의 실제 센서 값·스키마 품질을 Training에서 점검하고, 별도 전처리 후보의 타당성 검토. 클래스별 독립 로봇 부족은 센서 이력 복원만으로 해결되지 않으므로 추가 독립 자료 확보 또는 일반화 범위를 달리 명시한 평가 프로토콜의 별도 합의가 필요. 유리한 seed 선택·임의 로봇 ID 생성·최소 조건 완화로 통과시키지 않음.

## 미지정 라벨의 센서 이력 제외 영향 (2026-11-23 오후)

`audit_diagnosis_history.py` 추가. Training ZIP을 읽고 기존 `parse_record`·시각 정렬·동결 인코딩을 재사용하여 같은 정답 시점의 두 이력 정책을 비교. 현재 정책은 `NOT_ASSIGNED` 기록 전체 제외, 가정 정책은 미지정 기록을 **이력에만** 포함하고 정답에서는 계속 제외. 정상 라벨 대입·누락 라벨 포함·빌더/학습 계약 변경 없음.

```bash
python src/audit_diagnosis_history.py --base-dir /path/to/AIHub \
  --encoding-meta data/processed/enhanced_meta.json --gap-seconds 5 10 60 \
  --report data/experiments/history-audit-001.json
```

원시 Training 939,144기록 중 정답 있음 910,709·미지정 28,435·라벨 누락 0. 공백 필터 전 후보는 현재 910,019 / 가정 910,136윈도. 보고서 `history_only_candidate_windows`는 미지정 기록을 이력에만 포함하는 **가정 정책의 전체 후보 수**이며 두 정책 간 차집합이 아님. 공백별 `history_only_retained`는 반대로 가정 정책에서만 유지된 정답 시점의 차집합. 비교 분모는 짧은 이력도 포함한 전체 정답 기록, 네 분류(둘 다/현재만/가정만/둘 다 제외)의 합이 해당 클래스의 정답 기록 수와 일치.

| 인접 공백 상한 | 현재 유지 | 가정 유지 | E-RBT-N 현재 → 가정 | E-RBT-S 현재 → 가정 |
|---|---:|---:|---:|---:|
| 5초 | 745 | 746 | 0 → 0 | 0 → 0 |
| 10초 | 409,639 | 412,125 | 2 → 2 | 40 → 41 |
| 60초 | 708,928 | 807,665 | 19 → 24 | 88 → 132 |

모든 클래스의 현재 유지 윈도·로봇 수가 앞선 시간 공백 감사와 일치하고 Training ZIP/동결 메타 해시도 일치. 가정에서 추가된 시점은 센서 수치나 맥락 품질을 검증한 학습 표본이 아님. 실제 NPZ·특징 행렬 생성, 모델 fit·공식 Validation 읽기·성능 평가·최종 정책 선택 없음. 60초에서 E-RBT-S는 늘어나지만 E-RBT-N 부족은 지속되어, 미지정 이력 복구만으로 불균형이나 독립 로봇 부족이 해결된다고 주장하지 않음.

로컬 근거: `data/experiments/history-audit-20261123/report.json`·`run.log`. 실제 감사 36.656초·peak RSS 474,660,864바이트. 전체 compact 시각 기록은 메모리에 보관하며 무한 스트리밍/고정 메모리 보장은 아님. 원본·운영 모델/메타·사용자 UI 유지. Accuracy 0.9329 / Macro-F1 0.5838 유지.

검증: 합성 회귀 테스트 17개·전체 833개 통과. [GitHub CI](https://github.com/JuHyeon-Nam/ServiceRobot_AI/actions/runs/45128773931)에서도 Python 3.11 테스트 833개·Docker 검사 통과. 단순 이력 루프 및 기존 감사와 일치, 대상 시점 공백·정답 미생성·잘못된 미지정 시각·범주/ID·손상 JSON·Validation 미읽기·입력 보존·해시 변경 및 보고서 덮어쓰기 거부 확인. 후속은 로봇 독립 holdout에 필요한 클래스별 총 표본/로봇 수의 필요조건 점검.

## holdout CLI Python 3.11 호환 수정 (2026-11-23)

커밋 `c217e1f`의 [GitHub CI 실행](https://github.com/JuHyeon-Nam/ServiceRobot_AI/actions/runs/45087785673)에서 Docker 검사는 통과했으나 Python 3.11 테스트는 806개 통과·1개 실패. `--seed 42 --seeds 43 44`를 동시에 지정했을 때 상호 배타 옵션 오류가 발생하지 않은 사례. 로컬 Python 3.13의 전체 807개 통과만으로는 CI 호환성을 확인하지 못했음.

Python 3.11 `argparse`는 입력 값과 기본값이 같은 객체이면 상호 배타 충돌 검사에서 제외함. 근거: [CPython 3.11.18 argparse](https://github.com/python/cpython/blob/v3.11.18/Lib/argparse.py). 파서의 `--seed` 기본값을 `None`으로 두고 검사 완료 후 미지정인 경우에만 42를 적용하도록 수정. 명시한 seed 0·42·1000은 그대로 보존하며 기존 단일/반복 검사 정책·표본 계산은 변경하지 않음.

회귀 검사는 두 옵션의 입력 순서와 seed 값 조합 6개, 기본값/명시값 전달 4개로 보강. 잘못된 조합은 입력 감사·보고서 생성 전에 거부. 로컬 Python 3.13에서 관련 74개·전체 816개 통과. 기존 GitHub Python 3.11·Docker 검사는 유지. Python 3.11·3.13 matrix 확장은 현재 push 인증의 `workflow` 권한 부재로 원격에서 거부되어 적용 보류하고, 워크플로 변경을 제외한 버그 수정만 배포. 인증 권한을 자동 변경하지 않음. GitHub 재검증은 수정 커밋의 별도 실행 결과로 확인하며, 기존 실패 실행이 통과한 것으로 바꾸어 기록하지 않음.

운영 모델·메타·원본 데이터·사용자 UI 유지. 이번 수정은 CLI 호환성과 검증 범위 보강이며 실제 모델 학습·성능 향상은 없음. Accuracy 0.9329 / Macro-F1 0.5838 유지.

## 반복 로봇 holdout 표본 점검 (2026-11-23)

`audit_diagnosis_holdout.py --seeds` 추가. Training NPZ를 한 번만 로딩·검증하고 선언한 시작 seed별로 기존 `asset_holdout`을 호출하여 **선택 표본의 수·로봇 수·최소 조건·분할 중복**을 모두 기록. 단일 `--seed`와 기존 보고서·기준은 유지. 새 반복 보고서는 `holdout_support_repeats.v1`로 구분.

```bash
python src/audit_diagnosis_holdout.py \
  --data-dir data/datasets/robot-training-only-20261123-gap-10s \
  --seeds 42 43 44 45 46 --min-selection-rows 20 --min-selection-assets 2 \
  --data-kind aihub_recorded --report data/experiments/holdout-repeats-001.json
```

- 시작 seed는 고유 정수 1~64개, 범위는 `0..2**32-64`. 기존 함수가 클래스 포함 조건을 만족하는 분할을 최대 64회 검색하기 때문에 시작 seed와 최종 로봇 조합은 일대일 대응이 아님. 가까운 시작 seed들은 같은 조합에 도달할 수 있음.
- 모든 요청과 실패를 보존. 미달 support를 이유로 다른 seed를 추가 탐색하거나 최선 seed를 선택하지 않음. `best_seed_selected=false` 기록. 원래 클래스 포함 검색 알고리즘·공식 분할 거부·모델 학습 동작은 변경하지 않음.
- `requested_seed_count`, `generated_holdout_count`, `unavailable_holdout_count`, `passing_request_count` 및 `distinct_selection_asset_sets`를 구분. 로봇 조합별 요청 seed도 저장하므로 반복 요청을 독립 검증 수로 과장하지 않음.
- 클래스별 윈도/로봇 수 min·max는 **분할이 실제 생성된 요청만** 대상으로 하며 해당 분모를 명시. 전부 분할 불가이면 범위는 `null`, 생성 건수 0으로 표시. 실패 요청을 누락하거나 가상의 0개 표본·완벽한 통과로 대체하지 않음.
- 전체 요청이 최소 조건을 통과하면 종료 0, 한 요청이라도 미달/불가이면 보고서를 저장하고 종료 2. `--seed`와 `--seeds` 동시 지정·중복 seed·잘못된 정책·기존 보고서 덮어쓰기는 거부.

**반복 모델 평가나 K-fold 교차검증이 아님.** 클래스 포함 검색을 거치는 repeated group holdout의 입력 표본 점검이며, 모델·특징 행렬·확률·F1·신뢰구간을 만들지 않음. support 범위도 신뢰구간이 아니고 같은 로봇 조합·중첩 윈도는 독립 관측이 아님. 공식 Validation 원본 미읽기, 동결 계약 메타의 과거 Validation 유래 가능성은 유지.

### 실제 실행 결과

시작 seed `42,43,44,45,46`과 최소 20윈도·2로봇을 사전에 명시하여 두 Training 산출물을 검사. 두 실행 모두 완료 후 최소 조건 미달 상태인 종료 코드 2, 보고서 보존.

| 입력 | 전체 윈도 | 요청 / 생성 / 분할 불가 | 서로 다른 선택 로봇 조합 | 전체 조건 통과 요청 |
|---|---:|---:|---:|---:|
| 공백 필터 미적용 | 910,019 | 5 / 5 / 0 | 2 | 0 |
| 공백 10초 후보 | 409,639 | 5 / 5 / 0 | 1 | 0 |

미적용 데이터의 `E-INF-A` 선택 표본은 1~3,147윈도로 크게 달라지지만 언제나 1로봇뿐. `E-RBT-N`은 15윈도, `E-RBT-S`는 7~10윈도로 모든 요청에서 윈도 수 미달. 10초 후보에서는 다섯 요청이 같은 선택 로봇 조합을 사용했고, `E-INF-A`·`E-RBT-N`은 각각 1윈도·1로봇, `E-INF-E`는 2,840윈도지만 1로봇, `E-RBT-S`는 14윈도·3로봇으로 부족이 지속됨.

큰 윈도 건수가 독립 로봇 부족을 해결하지 않으며, 낮은 분할 편차가 관측되어도 같은 조합 반복 때문일 수 있음. 이번 결과로 특정 seed나 10초 정책을 최종 채택하지 않음. 실제 모델 학습·공식 평가·성능 향상은 없고 Accuracy 0.9329 / Macro-F1 0.5838 유지.

로컬 근거: `data/experiments/holdout-repeats-20261123/unfiltered.json`, `gap-10s.json` 및 각각의 `.log`. 입력/메타/코드 해시, 요청별 support/실패·로봇 조합·범위 분모 포함. 기존 데이터·운영 모델/메타·사용자 UI 변경 없음.

검증: 신규 합성 테스트 18개, 공통 표본 검사와 합계 65개·전체 807개 통과. 단일 검사와 판정/건수 일치, Training 단일 로드·원본/모델 미변경, 중복 조합, 일부/전체 분할 불가, null 범위, 잘못된 seed, CLI 통과/미달 및 보고서 보호 확인. 후속은 `NOT_ASSIGNED` 제외가 센서 이력·희소 고장 표본에 미치는 영향과 평가 가능한 범위 검토. 시간 공백/표본 기준을 완화해 유리한 점수를 만드는 방식으로 처리하지 않음.

## Training 시간 공백 영향 분석 (2026-11-23)

`audit_diagnosis_continuity.py` 추가. 기존 라벨 필터·시각 정렬·동결 인코딩 계약으로 Training만 읽고, 30개 이력 관측과 대상 관측까지 **30개 인접 시간 간격의 최댓값**으로 공백 제한별 윈도 제외 영향을 계산. NumPy sliding window view를 사용하며 센서 윈도/특징 배열·모델은 생성하지 않음. 로봇별 관측 간격 분위수와 클래스별 유지/제외 윈도·유지 로봇 수 저장.

```bash
python src/audit_diagnosis_continuity.py --base-dir /path/to/AIHub \
  --encoding-meta data/processed/enhanced_meta.json --gap-seconds 5 10 60 \
  --report data/experiments/continuity-001.json
```

경계값은 포함하며 나노초 정수로 비교. 임계값은 양수·표현 가능한 기간·서로 다른 값이어야 함. 단일 로봇의 시각 중복/혼합 시간대·미등록 범주를 거부. Training ZIP SHA256을 읽기 전후 비교하고 새 보고서만 배타적으로 저장. 공식 Validation 원본 접근·최종 정책 자동 선택·모델 성능 평가 없음. 필터에서 제외된 `NOT_ASSIGNED` 기록은 이 분석에서도 이력으로 사용하지 않아 기존 빌더와 같은 정의를 유지.

### 실제 결과

기준은 Training의 필터 통과 910,709기록·23대에서 생성 가능한 910,019윈도. 5·10·60초는 성능 점수로 선택한 값이 아닌 명시적 탐색 조건이며, 어느 하나를 최적 정책으로 확정하지 않음.

| 인접 관측 공백 상한 | 유지 윈도 | 제외 윈도 | E-RBT-N 유지 | E-RBT-S 유지 |
|---|---:|---:|---:|---:|
| 미적용 기준 | 910,019 | 0 | 72 | 147 |
| 5초 | 745 | 909,274 | 0 | 0 |
| 10초 | 409,639 | 500,380 | 2 | 40 |
| 60초 | 708,928 | 201,091 | 19 | 88 |

필터 통과 Training 관측의 인접 간격은 nearest 분위수 기준 p50 3.154초·p95 9.377초·p99 40.734초. 간격 한 개가 제한을 넘으면 그 간격을 포함한 여러 중첩 윈도가 함께 제외됨. 그러므로 관측 간격의 분위수와 윈도 유지율은 다른 값이며, 윈도 건수를 독립 고장 사건 수로 해석하지 않음. 특히 희소 클래스가 연속성 제약 후 더 줄어드는 것이 확인됐으나, 과거 Macro-F1의 하락 원인 확정이나 새 성능 수치의 근거는 아님.

10초 조건을 실제 생성 경로에서도 확인하기 위해 새 `data/datasets/robot-training-only-20261123-gap-10s`에 기존 빌더의 `--training-only --max-gap-seconds 10 --encoding-meta ... --reject-malformed-records` 실행. **409,639윈도**, 21,585개 공백 경계, 제외 500,380윈도 확인. 모든 클래스의 실제 윈도/로봇 수가 탐색 보고서와 일치. NPZ 전체 CRC·센서 유한성/float32 범위 확인, 원본 Validation·운영 모델/메타·UI는 유지. `E-RBT-N`은 2윈도·2대뿐이므로 이 파일을 학습 준비 완료로 취급하지 않음.

로컬 근거 `data/experiments/continuity-20261123/`: `report.json`·`run.log`, `build-10s.log`, `verification-10s.json`. 감사 36.759초·peak RSS 1,186,594,816바이트, 실제 빌드 40.970초·peak RSS 1,637,646,336바이트. 감사도 전체 파싱 기록을 메모리에 보관하며, 무메모리 처리나 학습 RAM 상한을 보장하지 않음. 원본 출처 진위·원자적 스냅샷·라벨 품질·최종 연속성 정책의 타당성은 별도 검토 대상.

검증: 신규 합성 테스트 21개·전체 789개 통과. 임계값/대상 경계·나노초 정밀도·짧은 이력·입력 보존·손상 Validation 미읽기·실제 빌더의 클래스별 출력과 동등성·소스 변경/보고서 덮어쓰기 거부 확인. 실제 LightGBM 학습·공식 평가·성능 향상 없음. Accuracy 0.9329 / Macro-F1 0.5838 유지. 다음은 고정된 여러 시작 seed의 로봇 분할에서 support 부족·반복 분할 중복을 함께 기록하는 작업.

## 선택 평가 표본 최소 조건 검사 (2026-11-21 추가)

`class_support_audit`·`audit_diagnosis_holdout.py`와 학습 중단 옵션 추가. 기존 검사는 모든 클래스가 한 건 이상 포함된 로봇 분할을 찾지만, 한 클래스의 선택 표본이 1건이어도 통과할 수 있었음. 새 검사는 **고정된 내부 선택 분할**의 클래스별 실제 윈도·로봇 수를 명시한 최소 조건과 비교. 미달 시 더 유리한 seed를 찾아 재분할하지 않음.

```bash
# Training 전용 사전 점검. 모델 학습이나 공식 Validation 원본 읽기 없음.
python src/audit_diagnosis_holdout.py \
  --data-dir data/datasets/robot-training-only-20261121-gap-unfiltered \
  --min-selection-rows 20 --min-selection-assets 2 --data-kind aihub_recorded \
  --report data/experiments/holdout-support-001.json

# 준비된 다른 데이터로 학습할 때도 같은 최소 조건을 명시할 수 있음.
python src/train_diagnosis.py --data-dir /path/to/prepared-data \
  --output /path/to/new-experiment --selection-only \
  --min-selection-rows 20 --min-selection-assets 2
```

| 구분 | 동작 |
|---|---|
| 공통 검사 | 각 클래스의 `rows`와 고유 `assets`를 별도로 비교. 경계값은 포함하며 부족한 클래스·종류·실제값·최소값 기록 |
| 사전 점검 CLI | Training NPZ·데이터 메타·운영 계약 JSON만 읽음. 원시 센서 배열 검증은 수행하지만 249-feature 행렬·Booster 로딩·학습·공식 Validation 접근은 없음 |
| 점검 기본값 | 클래스당 20윈도·2로봇. **개발용 공학 기준**이며 검정력·신뢰구간·성능 신뢰성을 보장하는 통계 기준이 아님 |
| 학습 기본값 | 호환성을 위해 1윈도·1로봇 유지. 더 엄격한 조건은 `--min-selection-rows`·`--min-selection-assets`로 명시해야 적용됨 |
| 학습 중단 위치 | `train_candidates`의 기존 데이터/특징 로딩 및 분할 뒤, 모델 fit·실험 디렉터리 생성 전. 비용이 있는 특징 계산보다 먼저 확인하려면 별도 점검 CLI 사용 |
| 기존 전체 사전 점검 | `--preflight-only`에도 같은 조건 전달. 전체 사전 점검은 기존처럼 공식 Validation/비교 파일을 요구하며, Training 전용 점검과 구분 |
| 기록 | 학습 보고서·시작 JSONL에 실제 선택 support와 기준, 후보 모델 JSON에 기준 저장. 운영 모델 자동 교체 없음 |
| 보고서 보호 | 새 `--report`만 허용, 기존 파일·디렉터리·링크 거부 및 배타적 저장. 부족한 support/분할 불가 보고서는 종료 코드 2로 보존, 통과는 0. 입력 오류로 실행 자체가 실패하면 완성 보고서는 생성하지 않음 |

윈도 중복으로 로봇 수를 부풀리지 않으며 잘못된 클래스/ID/정책 값은 거부. 최소 조건 통과도 시간 연속성·독립 고장 사건·현장 일반화·모델 성능의 증명은 아님. 동결 메타의 과거 Validation 정보 가능성, 입력 해시의 원자적 스냅샷 미보장 등 기존 한계 유지.

### 실제 데이터 적용

11-21 생성한 필터 미적용 Training 910,019윈도에 `seed=42`, 최소 20윈도·2로봇 적용. 기존 fit 714,801 / selection 195,218윈도 및 로봇 중복 0대 분할을 그대로 사용. 아래 4개 클래스에서 총 5개 미달 사유 확인:

| 선택 데이터 클래스 | 윈도 | 로봇 | 미달 조건 |
|---|---:|---:|---|
| E-INF-A | 1 | 1 | 윈도·로봇 |
| E-RBT-B | 53 | 1 | 로봇 |
| E-RBT-N | 15 | 5 | 윈도 |
| E-RBT-S | 10 | 3 | 윈도 |

사전 점검은 `support_gate_passed=false`, 종료 코드 2로 보고서 저장. 실제 `train_diagnosis.py --selection-only --min-selection-rows 20 --min-selection-assets 2 --rounds 1 --normal-ratios 0 --weight-modes unweighted`도 같은 입력으로 실행하여 `insufficient selection support` 오류·종료 코드 2 확인. **이 실행에서는 기존 특징 계산 경로까지 수행됐지만 모델 fit은 하지 않았고 후보 출력 디렉터리도 생성되지 않음.** 기준을 낮추거나 seed를 바꾸어 우회하지 않음.

근거: `data/experiments/holdout-support-20261121/report.json`, `run.log`, `training-gate.log`. 보고서에 NPZ·메타·참조 계약 JSON·코드 SHA256, 실제 클래스별 support, 미달 사유 기록. NPZ·데이터 메타 해시는 앞선 생성 점검값과 일치. 원본/운영 모델/메타/사용자 UI 유지. 이는 실제 데이터 **학습 전 검사 결과**이며, 새 모델 성능이나 과거 Macro-F1 저하 원인 확정 자료가 아님. Accuracy 0.9329 / Macro-F1 0.5838 유지.

검증: 신규 합성 테스트 47개·관련 91개·전체 768개 통과. 임계값 경계, 빈/누락 클래스, 한 로봇의 다수 윈도, 잘못된 ID·라벨·정책, Training 전용 미읽기 보호, 전체 사전 점검과의 동일 판정, 양 학습 모드의 fit 전 거부, 명시적 CLI 기준 전달·저장, 기본 학습 동작 및 보고서 보호 확인. 합성 LightGBM 연결 검사는 절차 검증일 뿐 실데이터 학습 성과가 아님.

다음은 Training 시간 연속성 정책 적용 후 같은 최소 조건을 다시 점검하는 작업. 클래스별 고장 표본이 로봇에 편중된 문제는 최소 조건 검사로 해결되지 않으므로 반복 로봇 분할의 편차와 추가 자료 필요성도 계속 기록.

## Training 전용 전처리와 실제 윈도 생성 (2026-11-21)

`build_enhanced_dataset.py --training-only` 추가. 공식 Validation을 사용하지 않는 내부 후보 선택용 입력을 준비하는 별도 모드. **기존 전체 빌드의 공식 로봇 중복 검사·기본 인코딩·30시점/249-feature 계약은 유지.**

```bash
python src/build_enhanced_dataset.py --base-dir /path/to/AIHub \
  --out-dir data/datasets/robot-training-only-001 --training-only \
  --encoding-meta data/processed/enhanced_meta.json --reject-malformed-records
```

| 항목 | Training 전용 모드 |
|---|---|
| 입력 | `Training/02.라벨링데이터` ZIP만 읽음. `--encoding-meta` 필수, 누락 시 ZIP 읽기 전 거부 |
| 공식 Validation | 원본 폴더 읽기·로봇 중복 검사·Validation 윈도·재생 파일 생성 모두 미수행. 원래 분할을 재작성하거나 로봇 ID를 바꾸지 않음 |
| 출력 | 새 출력 디렉터리의 `enhanced_train.npz`와 `enhanced_meta.json`만 생성. NPZ의 `X/S/y/groups/target_times` 정렬 유지 |
| 메타 | `build_scope.mode=training_only`, 공식 입력 읽기/중복 검사/윈도 생성/성능 평가 `false`. `asset_audit.validation`·`overlap`은 **`null`**이며, 미검사를 중복 0건으로 표현하지 않음 |
| 공통 보호 | 미등록 범주·잘못된 시각/중복·선택형 공백 제외·엄격 파싱·출력 비덮어쓰기·메타 마지막 저장 유지 |
| 후속 사용 | 기존 `train_diagnosis.py --selection-only`에 연결 가능. 공식 비교 모드는 Validation NPZ 부재로 중단하며 자동 운영 승격 없음 |

동결 메타는 기존 모델과의 코드 호환을 위한 것으로, 메타 자체가 과거 Validation에서 유래한 정보를 포함할 수 있음. **공식 원본을 새로 열지 않는 것과 전체 과정의 완전한 블라인드·누출 부재는 다름.** 기본 전체 빌드의 범주 합집합 모드는 변경하지 않음.

### 실제 실행 결과

새 경로 `data/datasets/robot-training-only-20261121-gap-unfiltered`에 실제 입력 실행. 이번 산출물은 기존 방식과의 호환성 확인을 위한 **시간 공백 필터 미적용 기준 데이터**. `max_gap_seconds=null`이며 연속성 정책 확정·학습 준비 완료·운영 적용의 증거가 아님.

| 항목 | 실제 확인값 |
|---|---:|
| Training 입력 ZIP / JSON | 50 / 939,144 |
| `NOT_ASSIGNED` 제외 / 채택 기록 | 28,435 / 910,709 |
| 생성 윈도 / 로봇 | 910,019 / 23 |
| X / S | `(910019, 30, 7)` / `(910019, 9)` |
| NPZ 압축 파일 바이트 | 20,619,323 (약 20.62MB) |
| NPZ 멤버 비압축 바이트 합계 | 939,140,248 |
| 249-feature float32 행렬 원소 저장량 추정 | 906,378,924바이트 (실제 특징 생성 미수행) |
| 빌드 실행 / 해당 프로세스 peak RSS | 41.007초 / 2,226,110,464바이트 (약 2.07GiB) |

파일이 작아도 메모리 사용량이 20MB인 것은 아님. 특징 행렬 추정은 한 행렬의 원소 바이트일 뿐, LightGBM·DataFrame·중간 배열을 포함한 학습 peak RAM이 아님. 빌더는 Training 파싱 기록과 전체 윈도 배열을 메모리에 보관하므로 스트리밍 학습 기능으로 설명하지 않음.

NPZ 전체 CRC·센서 유한성/float32 범위·라벨 9개 포함·로봇 ID·대상 시각 배열 길이·운영 인코딩 계약 확인. 생성 후 Training ZIP 50개의 SHA256이 11-20 감사값과 모두 일치. 이는 빌드 입력의 원자적 스냅샷 증명은 아님. 원본 Validation 파일은 열지 않았으며 기존 운영 모델·메타·UI 변경도 유지.

| 클래스 | 생성 윈도 | 포함 로봇 |
|---|---:|---:|
| 정상 | 755,210 | 23 |
| E-ENV-C | 40,898 | 16 |
| E-ENV-O | 60,865 | 17 |
| E-INF-A | 3,148 | 2 |
| E-INF-E | 16,935 | 4 |
| E-RBT-B | 14,201 | 13 |
| E-RBT-E | 18,543 | 14 |
| E-RBT-N | 72 | 22 |
| E-RBT-S | 147 | 11 |

기존 `asset_holdout(seed=42, require_all_classes=True)`의 **학습 전 분할 가능성 점검만** 수행. fit 18대·714,801윈도 / selection 5대·195,218윈도, 로봇 중복 0대, 양쪽 모두 9개 클래스 포함. 그러나 selection의 `E-INF-A`는 **1윈도·1대**뿐이고 fit에는 3,147윈도·1대가 몰림. `E-RBT-N`·`E-RBT-S`의 selection도 각각 15·10윈도. 클래스 포함 여부를 통과했다고 Macro-F1이 안정적이거나 독립 고장 사건이 충분하다는 뜻은 아님. 유리한 seed를 골라 점수를 올리는 방식으로 처리하지 않을 것.

공백 필터 미설정 상태에서 `sequence_audit.gaps=0`은 **실제 공백 0개가 아니라 필터 비활성 집계**. 11-20 감사에서 확인한 긴 관측 공백은 여전히 존재. 클래스별 윈도 수는 연속성 정책 적용 후 바뀔 수 있으며, 새 기준의 support를 다시 확인해야 함.

로컬 근거: `data/experiments/training-build-20261121/`의 `build.log`, `resources.json`, `preparation.json`, `source-fingerprints.json`. 헤더 검사 `resources.json`만으로는 CRC/센서 값 검증을 했다고 할 수 없으며, 별도 `preparation.json`에 전체 CRC·값·분할 점검과 코드/NPZ/메타 SHA256 기록. 대용량 입력·개별 로봇 식별 보고서는 Git에 추가하지 않음.

### 이어서 할 작업

1. **11/22 목표:** Training만으로 시간 연속성 정책과 공백 제외 영향을 검토하고 별도 산출물 생성. 희소 클래스별 윈도·독립 로봇 수와 최소 평가 표본 기준을 점검. 공식 Validation으로 정책을 튜닝하지 않음.
2. **11/23 이후 목표:** 준비 조건을 충족하면 같은 내부 로봇 분할에서 새 기준 모델을 fit 데이터로 학습하고 후보 비교. 기존 운영 모델이 이 holdout을 과거 학습에서 보았을 수 있으므로, 운영 모델의 내부 점수를 공정한 미관측 기준으로 간주하지 않음.
3. 평가 표본이 부족하면 수치를 억지로 개선하지 않고 반복 로봇 분할의 편차·범위·추가 자료 필요성을 기록. 내부 점수를 과거 공식 Accuracy 0.9329 / Macro-F1 0.5838의 갱신값으로 쓰지 않음.

2026-11-21 검증: 신규 합성 테스트 19개, 관련 전처리 155개·`pytest -q tests` 전체 721개 통과. Validation 부재/손상/같은 로봇에서도 원본 미읽기, 기본 전체 빌드의 중복 거부, 두 모드의 Training 배열·감사 동등성, 경계 시각/공백/정렬·코드·출력 보호 확인. 합성 LightGBM 선택 전용 연결 검사도 수행했으나 **실데이터 LightGBM 재학습·공식 평가·성능 향상은 없음.**

## 실제 원본 감사 및 생성 차단 확인 (2026-11-20)

`audit_diagnosis_source.py` 추가. 센서 이력·윈도 배열을 쌓는 대신 ZIP JSON을 한 건씩 읽고, 로봇·시각·라벨만 임시 SQLite에 기록해 분할 중복과 시각 중복을 집계. 기존 `parse_record`·라벨 제외 정책·동결 인코딩 메타 검사를 재사용하며 운영 모델·빌더의 분할 거부 정책은 변경하지 않음.

```bash
python src/audit_diagnosis_source.py --base-dir /path/to/AIHub \
  --encoding-meta data/processed/enhanced_meta.json \
  --report data/experiments/source-audit-001.json
```

보고서는 새 파일에만 저장. 종료 코드 0은 감사 완료·검출된 빌드 차단 사유 없음, 2는 차단 사유 검출 또는 실행 실패. **감사 완료 후 차단 사유가 있으면 JSON은 보존**하며, ZIP/CRC·입력 변경·용량 상한 오류 등 실행 실패에는 완성 보고서를 생성하지 않음. 어느 경우에도 학습 준비 완료나 성능 향상을 뜻하지 않음. 소스·모델·기존 보고서 덮어쓰기 없음.

### 실제 실행 근거

11-19 개발 작업 이후 다운로드된 AI-Hub 라벨 ZIP 100개를 11-20 검사. 아래는 **30시점 윈도 생성 전 원시 JSON 기록 수**이며, 과거 Accuracy 0.9329 / Macro-F1 0.5838을 산출한 평가 support나 혼동행렬이 아님.

| 항목 | Training | 공식 Validation |
|---|---:|---:|
| 라벨 ZIP | 50 | 50 |
| 읽기·CRC 확인 JSON | 939,144 | 117,393 |
| `NOT_ASSIGNED` 제외 | 28,435 | 3,551 |
| 기존 라벨 필터 통과 | 910,709 | 113,842 |
| 로봇 ID 수 | 23 | 23 |
| 잘못된 UTF-8/JSON·기존 파서 오류 | 0 | 0 |
| 필터 통과 관측의 잘못된 ID/시각 | 0 | 0 |
| split 내부 같은 로봇·같은 시각 중복 | 0 | 0 |

| 클래스 | Training 기록 | Training 로봇 | Validation 기록 | Validation 로봇 |
|---|---:|---:|---:|---:|
| 정상 | 755,845 | 23 | 94,484 | 23 |
| E-ENV-C | 40,898 | 16 | 5,092 | 16 |
| E-ENV-O | 60,894 | 17 | 7,724 | 16 |
| E-INF-A | 3,148 | 2 | 360 | 1 |
| E-INF-E | 16,935 | 4 | 2,098 | 4 |
| E-RBT-B | 14,201 | 13 | 1,736 | 12 |
| E-RBT-E | 18,543 | 14 | 2,325 | 10 |
| E-RBT-N | 98 | 22 | 9 | 7 |
| E-RBT-S | 147 | 11 | 14 | 5 |

- 양 split의 **로봇 ID 23개가 모두 겹침**. 필터 통과 관측에서 양쪽에 공유된 `(deviceId, 정규화된 시각)` 그룹은 0개. 로봇 중복을 동일 관측 중복으로 해석하면 안 되며, 관측 중복 0건도 독립 윈도·현장 일반화·과거 누출 부재의 증명은 아님.
- 현재 확보한 필터 통과 기록의 분할 비율은 약 **88.89:11.11**. 과거 저장 모델의 학습 내부 **88:12 분할**과 다른 값. 재학습·윈도 생성 이후의 표본 비율로 대입하지 않음.
- Training 정상 비중 약 83.00%, `E-RBT-N`·`E-RBT-S` 기록이 매우 적음. **불균형은 실제 확인**했지만, 이 원시 기록 수만으로 과거 클래스별 F1이나 Macro-F1 하락의 정확한 원인을 확정하지 않음. 희소 상태가 다수 로봇에 분산되어 있어도 기록이 독립 고장 사건 수와 같은 것은 아님.
- 필터 통과 관측의 숫자 필드에서 현재 검사 범위의 누락/변환 실패·비유한/float32 범위 초과 및 crowd 기본값 대체는 0건, 기존 동결 범주 맵의 미등록 값은 0건. 전체 센서 스키마·실측 정확도·라벨 품질 보장은 아님.
- ZIP 정렬·멤버 순서 기준 시각 역행은 Training 437,236회, Validation 56,157회. 실제 시계 이상이 아닌 **읽기 순서 통계**이며 빌더는 관측 시각으로 재정렬. 정렬 후 60초 초과 간격은 각각 7,167개·22,103개, 최대 간격은 4,753,670.778초·4,753,724.012초. `NOT_ASSIGNED` 제외 후의 간격이고, 결측 센서 건수로 해석하지 않음. 향후 윈도 연속성 기준은 Training에서만 결정할 것.
- 감사 실행 55.030초, 해당 프로세스 peak RSS 190.375MiB. 16GiB Mac에서 측정. SQLite 임시 디스크·ZIP 디렉터리·단일 JSON은 사용하므로 무메모리 처리가 아니며, 빌더·LightGBM의 peak RAM 수치도 아님. JSON 단일 멤버 8MiB 상한. 비JSON 멤버도 스트리밍 CRC 검사하나 의미 검증은 하지 않음.

로컬 상세 보고서 `data/experiments/source-audit-20261120/report.json`, 실행 기록 `run.log`에 ZIP별 SHA256·건수·로봇·시각·센서 품질 집계 저장. 이 경로의 원본 식별 정보는 Git에 추가하지 않음.

같은 실제 입력에 `build_enhanced_dataset.py --encoding-meta ... --reject-malformed-records` 실행. 양 split 추출 후 기존 `official asset overlap` 검사에서 종료 코드 1로 중단. `data/datasets/robot-frozen-20261120` 미생성 확인. `build-attempt.log` 보존. **실제 데이터셋 생성 시도는 했으나 NPZ 생성·LightGBM 재학습·공식 평가·성능 향상은 없음.** `/usr/bin/time -l`의 추가 시스템 통계는 샌드박스 권한 오류가 있어 빌더 RSS로 인용하지 않음.

### 다음 작업

1. **미구현**: 공식 Validation을 읽지 않는 Training 전용 윈도 생성 경로 마련. 원본의 공식 분할을 바꾸거나 로봇 ID를 임의 생성하지 않고, 별도 실험 폴더에 실제 ID·대상 시각 보존.
2. Training만으로 시간 간격 정책·클래스별 윈도 support·독립 로봇 수·내부 holdout 가능성 확인. 희소 클래스가 연속성 필터로 사라지면 그 사실을 기록하고 9-class 평가로 위장하지 않음.
3. 준비된 Training 내부 로봇 holdout에서만 후보 비교. 그 점수는 공식 Validation 점수가 아님. 현재 원본의 로봇 중복을 이유 없이 무시해 기존 공식 비교 경로를 실행하거나 자동 운영 승격하지 않음.
4. 로봇 독립 공식 비교의 조건을 충족할 추가 자료 또는 별도로 명세·합의된 평가 프로토콜이 필요. 과거 기준 점수와 새 프로토콜의 점수를 같은 조건의 성능 향상으로 표현하지 않음.

2026-11-20 검증: 신규 합성 테스트 19개·`pytest -q tests` 전체 702개 통과. 원본 보존·멤버별 CRC·동일 이름 엔트리·UTC 정규화·건수형 중복·오류/기본값/미등록 범주·보고서 비덮어쓰기 확인. 루트의 무제한 `pytest -q`는 과거 아카이브 `src/archive/ensemble_test.py`가 선택 의존성 `torch`를 요구해 수집 실패; CI와 같은 `tests` 범위는 통과. 운영 모델·메타·사용자 UI 변경은 유지.

## 고정 인코딩으로 데이터셋 재생성 (2026-11-19)

`build_enhanced_dataset.py --encoding-meta` 추가. 기존 전처리는 현재 받은 Training·Validation의 범주 합집합을 정렬해 코드를 새로 부여하므로, 일부 데이터만 다시 준비하면 기존 모델과 코드가 달라질 수 있음. 새 옵션은 지정한 메타의 범주 코드 전체를 그대로 사용하고 미등록 값을 거부. 기본 합집합 방식과 운영 모델은 변경하지 않음.

AI-Hub 원본을 확보한 환경에서 새 출력 경로로 실행:

```bash
python src/build_enhanced_dataset.py --base-dir /path/to/AIHub \
  --out-dir data/datasets/robot-frozen-001 --encoding-meta data/processed/enhanced_meta.json \
  --reject-malformed-records
```

| 항목 | 고정 인코딩 모드 |
|---|---|
| 참조 입력 | `enhanced_meta.json`의 `err_map`·`devtype_map`·`mainstate_map` 재사용. 관측되지 않은 범주도 제거하거나 번호를 다시 매기지 않음 |
| 사전 계약 검사 | 동적 7개·맥락 9개 필드 순서와 고정 crowd 매핑 확인. 범주 키는 공백 없는 비어 있지 않은 문자열, 인덱스는 불리언이 아닌 연속된 0 기반 정수 요구. 오류 맵에 정상 포함 필요 |
| 미등록 범주 | 채택된 모든 관측의 `deviceType`·`mainState`·`errorCode` 검사. Training/Validation 어디든 미등록 값이 있으면 split·로봇·필드·값을 알리고 결과 생성 전 중단. 짧아 윈도를 만들지 못하는 이력도 검사 |
| Validation 처리 | Validation의 범주를 보고 맵을 확장하거나 새 코드를 부여하지 않음. 사전에 고정된 맵의 범주라면 현재 Training에 없더라도 동일 코드 사용 |
| 기록 | `encoding_audit`: `frozen_metadata` 모드, 참조 경로, 실제 파싱에 사용한 바이트의 SHA256, 미등록 3개 필드 거부 정책 저장. 참조 메타는 한 번 읽어 파싱·해시에 같은 바이트 사용 |
| 기본 모드 | 옵션 생략 시 기존 합집합 인코딩 유지. `fit_on_official_split_union`과 기존 기본값 정책을 기록해 고정 방식과 구분 |
| 보존 | 원본 ZIP·참조 메타 읽기 전용. 기존 새 출력 경로/배타적 생성 보호·공식 로봇 분할·30시점/249-feature·재생 행 정렬 계약 유지 |

**인코딩 호환성은 데이터 완전성이나 성능 향상과 다름.** 맵에 9개 상태가 있어도 실제 학습 표본·독립 로봇이 부족하면 기존 사전 점검/학습 검사는 계속 거부. 부분 Validation으로 측정한 점수를 이전 전체 공식 Validation 점수와 같은 조건으로 해석하면 안 됨. 이 옵션이 원본 다운로드·디스크 용량을 줄이거나 Training/Validation 중 하나만으로 전처리하게 만드는 것은 아님. 원본 없이 재학습할 수 있는 기능도 아님.

미등록 거부는 위 3개 필드에 한정. 센서 숫자 기본값 대체·알 수 없는 원시 crowd의 기존 `MIDDLE` 대체는 유지하며, 전체 스키마·센서 품질을 보장하지 않음. 기존 메타가 과거 Validation을 사용해 만들어졌을 수 있으므로 메타 고정이 과거 누출을 없애거나 Training 전용으로 인코딩을 학습했다는 증명은 아님. SHA256도 참조 바이트 식별이며 출처 진위·파일의 이후 불변성·모델 학습 이력의 증명은 아님. 자동 운영 모델 교체 없음.

2026-11-19 검증: 합성 ZIP·메타 테스트 23개 추가, 관련 164개·전체 683개 통과. 실제 저장 모델의 인코딩 계약을 참조해 관측되지 않은 범주 보존·Validation에만 등장한 기존 범주 코드 유지·맥락/라벨 번호·249-feature 로더·재생 정렬 확인. 3개 필드×양 split 및 짧은 이력의 미등록 값 거부, 잘못된 메타의 ZIP 읽기 전 거부, 참조 단일 읽기·해시·입력 바이트 보존 검사. 고정 맵만으로 클래스가 부족한 합성 자료가 학습 준비 완료로 바뀌지 않음도 확인. 현재 AI-Hub ZIP/NPZ 부재로 실제 재전처리·재학습·성능 재평가 미수행. Accuracy 0.9329 / Macro-F1 0.5838 및 운영 모델·UI 유지.

## 공식 평가와 분리한 후보 선택 (2026-11-18)

`train_diagnosis.py --selection-only` 추가. 내부 로봇 holdout에서 반복 기준·가중치·정상 표본 비율을 비교할 때 공식 Validation 결과를 열어보지 않도록 실행 경로 분리. **실제 모델 학습을 수행하는 모드**이며 학습하지 않는 `--preflight-only`와 다름. 기본 전체 비교 실행은 유지.

AI-Hub 출처와 학습 입력 준비를 확인한 뒤 사용. 아래 두 명령은 서로 다른 실험 디렉터리 사용:

```bash
# 내부 비교. 다른 회차 기준도 공식 Validation을 보지 않고 별도 경로에서 실행.
python src/train_diagnosis.py --data-dir data/datasets/robot-v4 \
  --output data/experiments/selection-constrained-001 --selection-only \
  --iteration-metric constrained_macro_f1 --data-kind aihub_recorded

# 기준·상한·seed·검색 범위를 먼저 확정한 뒤 공식 비교. 선택 전용 모델을 자동 승격하지 않음.
python src/train_diagnosis.py --data-dir data/datasets/robot-v4 \
  --output data/experiments/final-constrained-001 \
  --iteration-metric constrained_macro_f1 --data-kind aihub_recorded
```

| 항목 | 선택 전용 실행 |
|---|---|
| 학습·선택 | 기존 로봇 holdout·12개 후보·정확한 건수 기반 순위·선두 모델 보관 정책 유지. `macro_f1`·`multi_logloss`·`constrained_macro_f1` 모두 지원 |
| 읽지 않는 입력 | `enhanced_val.npz` 로딩·특징 생성·해시 계산 생략. 비교할 기존 Booster `.txt`도 로딩·해시 계산하지 않음. 두 파일이 없어도 내부 선택 실행 가능 |
| 계속 읽는 입력 | Training NPZ, 공유 `enhanced_meta.json`, 기존 모델의 인코딩·클래스/특징 명세 JSON. 기존 모델 명세와의 호환성 검사는 유지 |
| 평가 범위 | 선택 전용 보고서 스키마 `servicerobot.diagnosis.selection.v1`. `selection_only=true`, `evaluation_scope=training_robot_holdout_only`, `official_validation_evaluated=false` 기록. CLI에서도 내부 점수를 `selection`으로 표시. 기본 공식 비교 스키마 `experiment.v2` 유지 |
| 점수 구분 | `selected_holdout_metrics`에 선택 후보의 내부 점수 저장. 공식 비교용 `candidate`·`champion`은 `null`. 내부 Macro-F1을 공식 평가값으로 대입하지 않음 |
| 미검사 항목 | 공식 Validation의 로봇 목록·표본 수와 `asset_overlap`은 `null`, `official_asset_overlap_checked=false`. 중복 미검사를 중복 0건으로 표시하지 않음 |
| 저장 모델 | 기존 파일명으로 선택된 실험 모델·명세 저장. 모델 메타에 평가 범위를 표시하며 `val_acc`·`val_macro_f1`은 생략. 아직 공식 평가되지 않은 후보임을 구분 |
| 승격 | 비교 지표와 `promotion_gate`를 호출하지 않음. `official_validation_not_evaluated` 사유로 검토 불가·자동 승격 비활성. 호출자의 `aihub_recorded` 선언만으로도 우회 불가 |
| 기록·안전 | 시작 JSONL은 공식 평가 예정 여부, 완료 JSONL은 실제 평가 여부 기록. 기존 운영 경로 보호·입력 불변·결과 비덮어쓰기 정책 유지. `--preflight-only`와 동시 사용은 입력 접근 전 거부 |

후속 전체 실행은 동일한 확정 설정으로 후보를 **다시 학습·선택한 뒤** 기존처럼 공식 분할 로봇 중복·클래스 완전성 검사를 통과한 입력에서 선택 후보와 기존 모델을 평가. 선택 전용 파일을 자동으로 공식 평가 결과로 바꾸거나 운영 경로에 복사하지 않음. 저장 후보는 별도 `evaluate_enhanced.py`로도 읽을 수 있지만, 단독 평가의 학습/Validation 로봇 중복 미검사 등 기존 한계는 유지. 별도 평가를 수행해도 원래 선택 전용 실험 기록과 모델 명세를 자동 수정하지 않음.

**완전한 데이터 블라인드·누출 방지의 증명은 아님.** 공유 메타에 Validation에서 유래한 인코딩·집계 정보가 포함될 수 있고 Training NPZ가 올바르게 만들어졌는지도 이 모드만으로 보장하지 못함. 기존 모델 명세 JSON에 과거 Validation 점수가 담겨 있을 수도 있으나 실행에서는 클래스/특징 계약 검사에만 사용. 전처리·인코딩 확정 과정도 별도로 관리해야 함. 단일 내부 holdout에 대한 반복 튜닝의 과적합, 사용자에 의한 여러 공식 실행 후 최고값 선택, 원본 출처 진위도 자동 방지하지 않음. 학습 내부 CV 기반 회차 기준 자동 비교·확정 설정 잠금은 미구현. Validation 파일이 없다고 실제 재학습에 Training 데이터까지 불필요한 것은 아님.

2026-11-18 검증: 합성/통합 테스트 12개 추가, 관련 74개·전체 660개 통과. 세 회차 기준의 실제 LightGBM 12개 후보 검색에서 Training만 로딩·선택 holdout만 예측하고 공식 입력 해시·Booster 비교·로봇별 Validation 분석·승격 검토를 호출하지 않는지 검사. Validation/비교 모델의 부재·잘못된 파일에서도 선택 완료, `null`/평가 범위/누락 메타 점수/출력 기록 정합성 확인. 동일 합성 환경의 후속 전체 실행에서 선택 후보·내부 점수·모델 바이트 일치 및 별도 저장 모델 평가 호환·입력/기록 불변성 검증. 이 합성 데이터는 일반화 성능의 평가 근거가 아님. 현재 AI-Hub ZIP/NPZ 부재로 실제 재학습·성능 재평가 미수행. Accuracy 0.9329 / Macro-F1 0.5838 및 운영 모델·UI 유지.

## 오탐 제약을 고려한 회차 선택 (2026-11-17)

`--iteration-metric constrained_macro_f1` 선택 옵션 추가. 기본 방식은 각 후보의 Macro-F1 최고 회차를 고른 후 후보 간 정상 오탐 제한을 적용하므로, 같은 후보의 더 이른 회차가 제한을 만족했어도 최종 후보 검토에서 제외될 수 있었음. 새 옵션은 학습 내부 로봇 holdout의 회차 선택 단계부터 제한 만족 여부를 우선 고려. **기본값 `macro_f1` 및 운영 모델은 변경하지 않음.**

AI-Hub 출처와 학습 입력 준비를 확인한 뒤 새 실험 경로에서 실행:

```bash
python src/train_diagnosis.py --data-dir data/datasets/robot-v4 \
  --output data/experiments/diagnosis-constrained-001 --iteration-metric constrained_macro_f1 \
  --max-false-alarm 0.05 --data-kind aihub_recorded
```

| 항목 | 정의·범위 |
|---|---|
| 평가 데이터 | 기존 학습 내부 로봇 holdout만 사용. 공식 Validation은 후보 선택 후 기존 모델과 비교하는 단계에서만 추론 |
| 우선순위 | 정상 오탐 제한을 만족하는 회차 우선, 그 안에서 무가중 고정 클래스 Macro-F1 최대. 오탐 제한 미충족 회차보다 만족 회차를 우선하는 순위 |
| 제약 판정 | 실제 정상 표본 수·정상→고장 예측 건수로 분수 비교. 표시/저장용 반올림 오탐률로 통과 여부를 결정하지 않음. 정상 표본이 없거나 정상 클래스 인덱스가 맞지 않으면 중단 |
| 순위 점수 | 제한 만족 시 `Macro-F1`, 미충족 시 `Macro-F1 - 2`. 각각 `[0,1]`, `[-2,-1]` 범위. **새로운 F1 정의나 확률이 아닌 순위 인코딩** |
| LightGBM 설정 | 첫 지표인 순위 점수로 early stopping, patience 40 유지. 순수 Macro-F1·정상 오탐률은 보조 곡선으로 기록하며 중단 기준에는 사용하지 않음 |
| 기록 | `iteration_selection`에 정상 인덱스·상한·점수 인코딩·제약 판정 기준 저장. 각 후보 `iteration_history.auxiliary_values`에 순수 Macro-F1·정상 오탐률 저장. JSON 보고서·시작/완료 후보 JSONL 및 CSV의 기준명으로 구분 |
| 모두 미충족 | 미충족 점수 내 분석용 최선 회차를 남기되, 기존 후보 간 오탐 제한·미충족 fallback의 승격 검토 제외 유지. 자동 승격 비활성 유지 |
| 변경하지 않은 항목 | 트리 학습 목적함수 `multiclass`, 정상 표본 비율·가중치 12개 조합, 후보 간 건수 기반 순위, 공식 Validation 분리, 저장 모델 선택 일치 |

공식 평가의 `macro_f1`·후보 모델 메타의 `val_macro_f1`에는 기존 순수 Macro-F1만 저장하며 위 음수 순위 점수를 넣지 않음. LightGBM 회차 지표는 부동소수점으로 비교하고 정확히 같은 점수에서는 먼저 나온 회차를 유지. 후보 간 최종 순위는 기존 정수 혼동행렬·분수 비교를 그대로 사용.

**성능 향상이 검증된 기본 전략이 아닌 비교 실험 옵션.** 정상 오탐을 줄이는 대신 고장 미탐이나 순수 Macro-F1이 악화될 수 있고, patience 이후 탐색하지 않은 회차의 최적성을 보장하지 않음. 단일 내부 holdout의 과적합·가중 모델 확률 보정 문제도 해결하지 않음. 회차 기준·오탐 상한은 공식 Validation을 보기 전에 정해야 하며, 공식 결과를 보고 옵션을 바꿔 최고값을 고르면 안 됨. 여러 회차 기준을 학습 내부 CV로 자동 비교하는 절차는 미구현. 보조 곡선의 연산·저장 비용과 실제 대용량 자원 사용도 미측정.

2026-11-17 검증: 합성 예측·기존 통합 검사를 확장해 25개 테스트 추가, 관련 100개·전체 648개 통과. 높은 Macro-F1의 오탐 제한 미충족 회차보다 제한 만족 회차를 우선하는지, 분수 경계·정상 클래스 위치·정상 표본 부재를 검사. 고정 합성 예측 이력을 주입한 실제 LightGBM callback 시험은 선택 절차 검증이며 모델 성능 개선 증거가 아님. 별도로 실제 LightGBM 합성 학습·기본/새 옵션의 12개 후보 검색에서 곡선·순수 지표 일치·내부 holdout 전용 회차 평가·CLI 전달·선택/저장 모델 동일성 확인. 현재 AI-Hub ZIP/NPZ 부재로 실제 재학습·성능 재평가 미수행. Accuracy 0.9329 / Macro-F1 0.5838 및 운영 모델·UI 유지.

## 원본 파싱 실패 중단 옵션 (2026-11-16)

`build_enhanced_dataset.py --reject-malformed-records` 추가. 파싱 실패를 집계 후 제외하는 기존 경로 외에, 잘못된 기록을 발견하면 데이터셋 생성을 중단하는 선택지 제공. 불완전한 원본을 처리 중이라는 사실을 놓치지 않기 위한 준비 단계 보호이며, 모델 성능 개선이나 원본 품질의 증명은 아님.

```bash
python src/build_enhanced_dataset.py --base-dir /path/to/AIHub --out-dir data/datasets/robot-v4 --reject-malformed-records
```

| 항목 | 적용 |
|---|---|
| 기본 동작 | 옵션 생략 시 기존 `count_and_skip`. 잘못된 UTF-8·JSON·알려진 레코드 파싱 오류는 이유별 집계 후 제외 |
| 거부 모드 | `reject`. `invalid_utf8`, `invalid_json`, `record_parse_error`의 첫 오류에서 `ValueError` 발생. 이후 멤버를 읽지 않고 중단 |
| 오류 근거 | 오류 사유·ZIP 경로·멤버 이름을 메시지에 포함하고 원래 예외를 원인으로 유지. 잘못된 멤버 위치 확인 가능 |
| 적용 split | Training·Validation 양쪽 동일 적용. 읽기 단계의 실패이므로 윈도 생성·결과 디렉터리/NPZ/Parquet/메타 생성 전 중단 |
| 의도적 제외 | 파싱에 성공한 `errorCode=None`·`NOT_ASSIGNED`의 기존 제외 정책 유지. 비JSON 멤버 제외도 유지 |
| 정책 기록 | 성공한 빌드의 `ingestion_audit.splits.{train,validation}.malformed_record_policy`에 모드 저장. 기존 사유별 집계와 3개 반환값 유지 |

**전체 스키마·센서 품질 검증 옵션은 아님.** 중단 대상은 기존 파서의 UTF-8/JSON 오류와 `AttributeError`·`TypeError` 처리 경로. 누락·잘못된 숫자의 기존 기본값 대체, NaN/무한대, 로봇 ID·관측 시각·클래스 완전성·분할 중복 등은 이 옵션 자체의 검사 대상이 아님. 기존 후속 시퀀스 검사·NPZ 사전 점검이 별도로 필요. ZIP 열기·읽기·CRC 및 예상 밖 오류는 모드와 무관하게 기존대로 중단하며, 오류 기록의 자동 수정·재수집·원본 삭제는 하지 않음. 중단된 split의 완성된 감사 결과나 실패 전용 JSON도 저장하지 않음.

2026-11-16 검증: 합성 ZIP 테스트 11개 추가, 관련 141개·전체 623개 통과. 오류 3종의 첫 멤버 중단·정확한 원본 위치·예외 원인·후속 멤버 미읽기·미완료 감사 결과 미반환 확인. 양쪽 split에서 결과 파일 생성 전 중단 및 원본 바이트 보존 검사. 오류 없는 입력에서는 두 모드의 센서/맥락/라벨/로봇/대상 시각 배열·249-feature 로더·재생 결과와 정책 필드 외 메타가 동일함을 확인. 의도적 라벨 제외·숫자 기본값 대체 유지 검증. 현재 AI-Hub ZIP/NPZ 부재로 실제 원본 처리·재학습·성능 재평가 미수행. Accuracy 0.9329 / Macro-F1 0.5838 및 운영 모델·UI 유지.

## NPZ 용량 사전 확인 (2026-11-15)

`inspect_diagnosis_dataset.py` 추가. 데이터 용량 부담을 판단할 때 사용할 읽기 전용 도구. 기존 `--preflight-only`가 원시 센서 배열을 메모리에 읽어 검사하는 것과 달리, 이 도구는 ZIP 디렉터리와 필요한 NPY 헤더만 논리적으로 읽고 배열 본문을 NumPy 배열로 로딩하지 않음. 학습·추론·전처리·원본 다운로드는 실행하지 않으며 기존 경로에 자동 적용하지 않음.

```bash
python src/inspect_diagnosis_dataset.py data/datasets/robot-v3/enhanced_train.npz --report data/experiments/resources-train-001.json
python src/inspect_diagnosis_dataset.py data/datasets/robot-v3/enhanced_val.npz --report data/experiments/resources-val-001.json
```

| 항목 | 정의·범위 |
|---|---|
| 입력 | NPZ 한 개. `X/S/y/groups`에 해당하는 정확한 이름의 멤버를 각각 하나씩 요구. 누락·같은 이름의 중복은 거부 |
| 헤더 파싱 | NumPy 공개 NPY 1.0·2.0 파서 사용. C/F 순서 모두 지원. 다른 버전은 전체 로딩으로 대체하지 않고 미지원으로 중단하며 데이터 자체가 잘못됐다고 단정하지 않음 |
| 읽기 제한 | 헤더 길이 선언에 따른 큰 읽기 요청을 전달하기 전에 제한. 파서 헤더 상한 10,000바이트, magic·길이 필드 포함 논리 읽기 예산 10,012바이트/필수 배열 |
| 레이아웃 검사 | `X=(N,30,7)`, `S=(N,9)`, `y/groups=(N,)`, `N>0`. 숫자 센서·정수 라벨·문자열 로봇 ID dtype 요구. object/pickle 거부. 헤더·dtype로 계산한 본문 크기와 ZIP 디렉터리의 멤버 크기 대조 |
| 파일 크기 | `npz_file_bytes`는 압축 파일의 논리적 바이트 수. ZIP 멤버 압축/비압축 크기는 전체 멤버 기준이며 NPY 헤더·선택 배열·기타 멤버도 포함 |
| 필수 배열 크기 | `array_payload_bytes` 및 합계는 필수 4개 배열의 선언된 shape×dtype.itemsize. NPY 헤더·`target_times` 등 추가 멤버와 구분 |
| 특징 행렬 추정 | 해당 split의 `N×249×4`바이트, float32 행렬 한 개의 원소 저장량. 현재 런타임의 실제 특징 행렬 크기와 테스트로 대조 |
| 결과·보호 | `servicerobot.diagnosis.resources.v1` JSON. 표준 출력 또는 새 `--report` 파일에만 저장. 기존 파일/디렉터리/심볼릭 링크 및 검사 중 생긴 파일은 덮어쓰지 않음. 검사 실패 시 종료 코드 2 |

**학습 준비 판정이 아님.** `header_contract_compatible=true`여도 NaN·잘못된 라벨·빈 로봇 ID나 본문 CRC 오류가 존재할 수 있음. `training_readiness=not_evaluated`, `array_payloads_loaded=false`, `full_zip_crc_checked=false` 명시. 클래스별 표본 수·로봇 중복·원본 출처·학습/운영 인코딩 일치 여부는 확인하지 않으며, 이후 기존 사전 점검·실제 평가를 별도로 수행해야 함.

**Peak RAM·실제 디스크 할당량·실행 시간의 추정 또는 실측이 아님.** 두 split의 특징 행렬, FFT/통계 중간 배열, Python/NumPy·LightGBM·DataFrame·모델·그룹 집계 등 추가 메모리와 다른 파일은 특징 행렬 수치에 포함되지 않음. ZIP 디렉터리 메모리는 멤버 수에 비례하고, ZIP 라이브러리 내부 버퍼링·압축 해제는 논리 헤더 읽기보다 더 많은 바이트를 처리할 수 있어 도구 전체 RAM 상한도 보장하지 않음. 전체 CRC·입력 불변 스냅샷·악성 압축 파일 안전성은 검증 범위 밖. 이 기능이 데이터 다운로드나 저장 용량 자체를 줄이지는 않음.

2026-11-15 검증: 합성 NPZ 테스트 36개 추가, 사전 점검 관련 74개·전체 612개 통과. NPY 1.0/2.0×압축/비압축×C/F 배열에서 실제 배열 바이트 수와 대조. 배열 로딩·할당 함수를 금지한 상태에서 검사 완료, 큰 헤더·거대 shape·object dtype·잘못된 정렬·중복/누락 멤버 거부 확인. 헤더가 맞는 잘못된 값 및 실제 본문 CRC 훼손 사례로 검사 한계 확인. 입력 바이트 보존·보고서 덮어쓰기/경쟁 쓰기 차단 검증. 현재 AI-Hub ZIP/NPZ 부재로 실제 데이터 용량·대용량 자원 사용·재학습·성능 재평가 미측정. Accuracy 0.9329 / Macro-F1 0.5838 및 운영 모델·UI 유지.

## 로봇별 진단 오류 분석 (2026-11-14)

`asset_error_analysis` 추가. 같은 전체 점수·혼동행렬이라도 고장 미탐이 한 로봇에 집중되는 경우와 여러 로봇에 퍼지는 경우를 구분하기 위한 기술 통계. 저장 모델 단독 평가 결과와, 후보 선택이 끝난 뒤의 공식 Validation 비교 결과에 `asset_error_analysis` 저장. 운영 API·UI·모델·추론 수식은 변경하지 않음.

| 항목 | 정의·적용 |
|---|---|
| 입력 | 평가에 사용한 동일한 정답·argmax 예측·NPZ `groups` 로봇 ID. 추가 추론·센서 생성 없음 |
| 출력 | `servicerobot.diagnosis.asset_errors.v1`. 클래스 순서, 전체/로봇별 표본 수·정분류 수·Accuracy·건수형 혼동행렬·클래스별 실제 표본 수 |
| 정상 오탐 | 실제 정상인데 고장으로 예측한 윈도 수 / 실제 정상 윈도 수. 로봇별 건수·비율 및 오탐이 있는 로봇 수 기록 |
| 고장 미탐 | 실제 고장인데 정상으로 예측한 윈도 수 / 실제 고장 윈도 수. 고장끼리의 오분류와 구분하며 로봇별 건수·비율 및 미탐이 있는 로봇 수 기록 |
| 클래스별 미탐 | `fault_misses_by_class`: 각 실제 고장 클래스의 표본 수·정상으로 놓친 수·해당 클래스 내 미탐률. 전체 고장 표본 수가 아닌 해당 클래스의 실제 표본 수를 분모로 사용 |
| 표본 없음 | 실제 정상/고장/해당 고장 클래스가 없으면 관련 비율은 `null`. 오류 건수 0을 오탐·미탐률 0의 근거로 해석하지 않음 |
| 정합성 | 로봇별 혼동행렬과 건수를 더하면 전체 결과 복원. 전체 비율은 로봇별 비율의 단순 평균이 아닌 전체 건수로 계산 |
| 선택과 분리 | 12개 후보의 내부 holdout 순위에는 미사용. `candidate_selected` 기록 뒤 선택 후보·기존 모델에만 각각 적용. 기존 정확한 Macro-F1·오탐 제한·승격 검토 정책 및 자동 승격 금지 유지 |
| 저장 위치 | 단독 평가 JSON의 `asset_error_analysis`, 실험 JSON의 `candidate.asset_error_analysis` 및 `champion.asset_error_analysis` |

**표본 단위는 센서 윈도이며 독립 고장 사건 수·고장 지속시간이 아님.** 겹치는 윈도와 로봇별 관측량의 영향을 받으므로 로봇별 Accuracy를 일반화 성능이나 별도 Macro-F1로 해석하지 않음. 분포 이동·특정 로봇 편중·클래스 불균형을 조사하는 근거지만 원인의 확정, 통계적 유의성·신뢰구간·현장 성능의 증명은 아님. 로봇 ID의 물리적 진위도 별도로 확인해야 함. 로봇 수에 비례하는 집계 배열·JSON 용량이 추가되며 대용량 실행 시간·RAM은 미측정.

2026-11-14 검증: 합성 라벨 테스트 31개 추가, 관련 67개·전체 576개 통과. 정상 클래스 인덱스 변경·표본 부재·고장 간 혼동·입력 불변성·집계 복원·같은 전체 오류의 서로 다른 로봇 집중도 확인. 임시 LightGBM 단독 평가 및 12개 후보 검색의 통합 검사를 확장해 공식 선택 이후에만 분석하는지, 원래 지표와 집계가 일치하는지 확인. 선택 모델·저장 모델 동일성 및 운영 파일 보존 검사 유지. 현재 AI-Hub ZIP/NPZ 부재로 실제 로봇의 미탐 분포 분석·재학습·성능 재평가 미수행. Accuracy 0.9329 / Macro-F1 0.5838 및 운영 모델·UI 유지.

## 원본 수집 감사 기록 (2026-11-13)

`read_split`의 무기록 `except Exception: continue` 제거. 정상적으로 읽은 JSON 중 제외된 기록의 건수·이유를 집계하고, ZIP 읽기 실패를 단순 파싱 실패로 숨기지 않도록 변경. 성공한 빌드의 `enhanced_meta.json`에 `ingestion_audit` 추가. 클래스별 원시 기록 분포와 이후 생성 윈도 수를 함께 확인할 수 있는 수집 근거이며 모델 성능 평가가 아님.

| 항목 | 적용 |
|---|---|
| 집계 범위 | 기존 탐색 범위인 각 split 라벨 폴더 바로 아래 `*.zip`. ZIP별·split 전체의 멤버/JSON/비JSON/채택 건수 기록 |
| JSON 선택 | 기존과 같이 대소문자를 구분하는 `.json` 접미사 사용. 비JSON은 별도 건수로 집계하며 파싱하지 않음 |
| 제외 사유 | `invalid_utf8`, `invalid_json`, `record_parse_error`, `missing_error_code`, `not_assigned_error_code` 구분 |
| 레코드 파싱 | 기존 `parse_record`의 `AttributeError`·`TypeError`는 `record_parse_error`로 집계. 전체 필드의 스키마·품질 검증이라는 의미는 아님 |
| 라벨 정책 | `errorCode=None`과 `NOT_ASSIGNED` 제외 정책 유지. 채택된 클래스별 원시 기록 수를 `accepted_by_class`에 기록 |
| 오류 전파 | ZIP 열기·읽기·CRC 오류와 위 처리 범위 밖 예외는 중단. 불완전한 split을 완료된 감사 결과로 반환하지 않음 |
| 중복 멤버 이름 | `ZipInfo`별로 읽도록 변경. 같은 이름이 여러 번 들어간 ZIP에서 마지막 멤버를 반복해서 읽던 문제 수정. 기록을 임의로 중복 제거하지 않으며 관측 시각 중복 검사는 후속 단계에서 유지 |
| 기록 방식 | ZIP별 진행 로그와 split별 제외 사유 출력. 메타의 `servicerobot.dataset.ingestion.v1`에 두 공식 split 집계 저장. `read_split`의 기존 3개 반환값 유지, 선택적 `audit` 인자로 집계 전달 |

집계 관계는 `members = json_members + non_json_members`, `json_members = accepted_records + 제외 사유별 건수 합`, `accepted_records = accepted_by_class 합`. 성공한 빌드에서는 `accepted_records`가 `sequence_audit`의 입력 기록 수와 일치. **원시 기록 수와 학습 윈도 수는 다름.** 합성 통합 검사에서는 split마다 JSON 40개 중 5개 제외 → 원시 기록 35개 채택 → 30시점 이력 계약으로 윈도 5개 생성 확인. 실제 데이터 비율이 아님.

UTF-8·JSON·알려진 레코드 파싱 실패는 집계 후 계속 처리하므로 누락률 제한을 강제하는 기능은 아님. 누락 센서의 기존 숫자 기본값 대체도 유지하며, 채택은 모든 필드가 유효하거나 실제 고장이 정확히 라벨링됐다는 뜻이 아님. 제외된 기록의 고장 클래스나 제외가 Macro-F1에 미친 영향은 이 집계만으로 판단할 수 없음. 원본 전체의 확보 여부·출처 진위·파일 해시·실행 중 입력 불변성을 증명하지 않으며, 실패 시 독립 감사 JSON을 별도 저장하지 않음. 성공 빌드의 메타 저장 전 중단되면 메모리 집계와 이미 출력된 진행 로그만 존재.

2026-11-13 검증: 합성 ZIP·예외 주입 테스트 29개 추가, 관련 130개·전체 545개 통과. 다중 ZIP의 클래스별·사유별 집계 등식, 대소문자 접미사, 같은 이름의 실제 엔트리 구분 확인. 원본 ZIP 불변성·기존 숫자 기본값/반환 계약·NPZ 로더와 재생 정렬 호환 검사. 실제 CRC 훼손 ZIP 및 읽기/예상 밖 파서 오류 중단, 완료되지 않은 감사 결과 미반환 확인. 현재 AI-Hub ZIP/NPZ 부재로 원본 재생성·재학습·성능 재평가 미수행. Accuracy 0.9329 / Macro-F1 0.5838 및 운영 모델·UI 유지.

## 데이터셋 생성 경로 보호 (2026-11-12)

`build_enhanced_dataset.py`가 기존 출력 경로에 NPZ·메타·재생 파일을 덮어쓰던 동작 제거. 잘못된 `--out-dir`로 이전 검증 데이터나 운영 인코딩 메타가 바뀌는 상황을 방지. 센서값·윈도 생성·클래스 매핑·공식 분할 정책은 변경하지 않음.

| 항목 | 적용 |
|---|---|
| 시작 전 검사 | 이미 존재하는 파일·폴더·심볼릭 링크는 ZIP 읽기 전 거부. 빈 폴더·끊어진 링크도 거부하며 새 경로만 허용 |
| 저장 경로 확보 | 데이터 검사를 통과한 뒤 `mkdir(exist_ok=False)` 실행. 파싱 도중 다른 실행이 같은 경로를 생성했으면 파일을 추가하지 않고 중단 |
| 개별 파일 | NPZ 2개·재생 Parquet은 `xb`, 메타 JSON은 `x` 모드로 생성. 경로 확보 후 생긴 동일 이름 파일·링크도 덮어쓰지 않음 |
| 저장 순서 | Training NPZ → Validation NPZ → 재생 Parquet → 메타 JSON. 앞선 파일 저장이 실패하면 이 실행의 메타를 생성하거나 완료 문구를 출력하지 않음 |
| 실패·재실행 | 생성 도중 실패한 파일은 자동 삭제하지 않음. 부분 산출물과 충돌 파일 보존. 같은 경로 재실행은 거부하며 새 경로 지정 필요 |

```bash
python src/build_enhanced_dataset.py --base-dir /path/to/AIHub --out-dir data/datasets/robot-v3
```

`--out-dir`는 명령 실행 전에 만들지 않으며, 기본 `data/datasets/robot-v2`가 이미 있으면 다른 새 경로 사용. 출력 파일명과 `X/S/y/groups/target_times` 계약, 재생 행 정렬은 유지. 기존 데이터·운영 모델은 읽기 전용으로 보존.

**전체 데이터셋의 원자적 저장·자동 복구 기능은 아님.** 디스크 부족·프로세스 중단 등으로 부분 NPZ/Parquet이 남을 수 있고 메타 기록 자체가 실패하면 빈/부분 JSON도 남을 수 있음. 완료 여부·파일 내용·실패 원인을 확인하고 새 경로에서 재실행. 쓰기 중 악의적인 디렉터리 교체나 전원 장애에 대한 내구성 보장은 범위 밖. 임시 데이터 사본을 추가 생성하지 않지만 기존 폴더를 자동 정리하지도 않으며, 디스크 용량·RAM 절감이나 모델 품질 향상을 의미하지 않음.

2026-11-12 검증: 합성 ZIP·파일 충돌·쓰기 실패 테스트 25개 추가, 관련 101개·전체 516개 통과. 기존/빈 폴더·파일·심볼릭 링크 거부, 운영 디렉터리 바이트 보존, 파싱 도중 경로 생성 및 파일별 생성 충돌 시 기존 내용 보존 확인. NPZ·Parquet·메타 실패 후 미완료 상태 보존·완료 문구 미출력·재실행 거부, 정상 생성 시 원본 ZIP 불변성과 메타 마지막 저장·로더/재생 정렬 호환 확인. AI-Hub ZIP/NPZ 부재로 실제 데이터 재생성·재학습·성능 재평가 미수행. Accuracy 0.9329 / Macro-F1 0.5838 및 운영 모델·UI 유지.

## 후보 모델 보관 최적화 (2026-11-11)

`train_candidates`가 실험 목록에 후보 모델 12개를 모두 보관하던 구조 변경. 모든 후보를 기존대로 학습·평가하고, 각 단계의 현재 선택 선두 모델만 보관. 과거 후보의 지표·반복 이력은 모두 유지하며 모델 객체 참조만 정리.

| 항목 | 적용 |
|---|---|
| 선택 기준 | 기존 `select_candidate` 재사용. 정상 오탐 제한을 만족하는 후보 중 정확한 Macro-F1 최대, 정확한 동점은 먼저 등장한 후보 유지 |
| 단계별 보관 | 새 후보를 평가할 때 누적 지표에서 선두 확인. 선두가 바뀌면 모델 참조 교체, 다음 후보 생성 전 완료된 선두 모델 하나만 명시적으로 보관 |
| 제한 미충족 | 제한을 만족하는 후보가 없으면 기존 분석용 fallback 유지. 첫 제한 통과 후보가 나오면 해당 풀로 전환 |
| 정책 방어 | 향후 순위 정책이 바뀌어 이미 보관 대상에서 제외한 후보를 다시 고르면 `selection_failed` 기록 후 중단. 다른 모델을 대신 저장하지 않음 |
| 기록·저장 | 모든 후보의 JSON·CSV·JSONL 지표 보존. 최종 선두만 기존 출력 모델로 저장하며 탈락 모델 파일을 추가 생성하거나 최종 후보를 재학습하지 않음 |
| 실행 설정 | `candidate_model_retention`에 전략·후보 사이 완료 모델 보관 상한·전체 지표 보존 여부 기록. 실험 JSON·시작 JSONL에 포함 |

고정된 현재 순위에서 이전 단계의 탈락 후보는 이후 새 후보 추가만으로 선두가 될 수 없다는 성질을 사용. 검사 대상은 학습 내부 로봇 holdout이며 공식 Validation은 모든 후보 학습 종료 후 선택된 모델과 기존 모델의 비교에만 사용. 자동 운영 모델 승격 금지 유지.

**전체 RAM 상한이나 모델 하나만으로 학습한다는 의미는 아님.** 새 후보를 처리하는 동안 기존 선두와 현재 후보가 함께 존재하고, 최종 비교에는 기존 운영 Booster도 추가 로딩. 특징 행렬·LightGBM 내부 버퍼·회수 대기 객체 등의 메모리가 필요. 원시 NPZ 로딩·디스크 용량·외부 메모리 학습 문제는 해결하지 않으며, 실제 대용량 peak RSS·절감률·소요 시간은 미측정.

2026-11-11 검증: 합성 테스트 7개 추가, 관련 184개·전체 491개 통과. 불균형 합성 데이터의 실제 LightGBM 12개 후보에서 약한 참조·GC로 다음 후보 생성 시 이전 완료 모델 한 개만 남는지 검사. 전체 지표를 한 번에 비교한 선택 결과와 일치하고, 저장 파일이 선택 후보의 모델 문자열과 정확히 같은지 확인. 서로 다른 후보 모델이 생성됐는지도 검사. 동점·fallback·첫 제한 통과에 따른 선두 교체 및 정책 불변성 위반 시 공식 평가/모델 저장 전 중단 확인. 실제 AI-Hub ZIP/NPZ가 없어 원본 재학습·성능 재측정 미수행. Accuracy 0.9329 / Macro-F1 0.5838 및 운영 모델·UI 유지.

## 원시 배열 보관 범위 축소 (2026-11-10)

학습·사전 점검·단독 평가에서 사용이 끝난 원시 센서 `X`와 맥락 `S`의 참조를 제거하도록 변경. 이전에는 특징 계산 뒤에도 원시 배열과 최종 특징 행렬을 함께 보관. 이번 변경은 메모리 객체의 수명 관리이며 원본 파일 삭제·표본 축소·디스크 저장 형식 변경이 아님.

| 경로 | 동작 |
|---|---|
| 공통 로더 | `load_dataset(..., keep_raw=False)` 추가. 센서·라벨 dtype·로봇 ID 등의 기존 검사를 통과한 뒤 반환 딕셔너리에서 `X/S` 제외 |
| 기존 호출 호환 | `keep_raw=True`가 기본값. 원시 배열을 사용하는 기존 호출은 `X/S`를 그대로 받음 |
| 후보 학습 | 각 split의 배치 특징 계산 후 `X/S`를 보관하지 않음. 학습 원시 배열을 보관한 채 Validation을 로딩하는 구조 제거 |
| 사전 점검 | 각 split의 원시 배열 검사 후 `y/groups`만 유지. 특징 생성·학습·추론 미호출 유지 |
| 단독 평가 | 메타·클래스 검사와 특징 계산 후, Booster 로딩·추론 전에 `X/S` 참조 제거 |
| 기록 | 사전 점검 보고서와 실험/평가의 `feature_construction`에 `raw_sensor_arrays_retained=false` 명시 |

라벨·로봇 ID·특징 행렬은 보존하며 공식 분할 중복 검사·클래스별 표본 집계·후보 선택·평가 기준은 동일. 마지막 검사 배치의 NaN·무한대와 잘못된 ID·라벨은 메모리 보관 옵션과 무관하게 거부. 입력 NPZ를 쓰거나 덮어쓰지 않음.

**전체 NPZ를 읽지 않는 기능은 아님.** 각 split의 원시 배열은 검사·특징 계산 중에 RAM에 필요하며 전체 특징 행렬·LightGBM·DataFrame 등도 메모리를 사용. 파이썬 참조 제거가 운영체제 RSS의 즉시 감소를 보장하지 않음. 실제 대용량 peak RSS·절감 비율·실행 시간과 디스크 용량 감소는 검증하지 않았고, ZIP 원시 기록 누적·샤드 처리·외부 메모리 학습은 후속 범위.

2026-11-10 검증: 합성 테스트 14개 추가 및 기존 12개 후보·사전 점검 통합 검사 확장. 관련 141개·전체 484개 통과. 원시 배열 보관 유무에 따른 반환 특징·라벨·로봇 ID의 동일성, 입력 파일 불변성, 검사 생략 방지 확인. 약한 참조·GC 검사로 비보관 모드의 원시 배열이 회수 가능한지 확인하고 단독 평가의 Booster 로딩 이전 참조 해제를 검사. 실제 AI-Hub ZIP/NPZ 부재로 원본 재학습·성능 재측정 미수행. Accuracy 0.9329 / Macro-F1 0.5838 및 운영 모델·UI 유지.

## 오프라인 특징 계산 배치화 (2026-11-09)

데이터 용량 부담을 줄이는 작업의 첫 단계로 학습·단독 평가의 249-feature 중간 계산 범위 제한. 기존 경로는 전체 윈도에 대한 float32 변환·센서 선택·통계·FFT 중간 배열을 한꺼번에 생성. 새 `make_feature_matrix_batched`는 결과 행렬을 한 번 할당하고 기본 4,096개 윈도씩 기존 `make_feature_matrix`에 전달.

| 항목 | 적용 |
|---|---|
| 특징 계약 | 기존 30×7 센서·9개 맥락에서 249개 float32 특징 생성. 원래 특징 수식과 온라인 추론 경로는 변경하지 않음 |
| 적용 경로 | `load_dataset`의 학습/Validation 특징 생성, `evaluate_saved_model`의 단독 평가 |
| 중간 계산 | 입력 배열 슬라이스를 전달하고 형 변환·FFT·통계 계산은 각 배치 안에서 수행. 마지막 짧은 배치도 원래 행 순서로 저장 |
| 오류 처리 | 잘못된 배치 크기·입력 shape 거부. 마지막 배치의 NaN·무한대도 기존 특징 함수에서 거부하며 부분 결과를 반환하지 않음 |
| 실행 기록 | 후보 실험 JSON·`run_started` JSONL과 단독 평가의 `evaluation`에 `feature_construction` 기록. 모드·최대 배치 행 수·출력 dtype·특징 수 포함 |
| 기존 자산 | 운영 모델 파일·센서/라벨/로봇 ID·NPZ 저장 형식·UI 변경 없음 |

**완전한 스트리밍 학습이나 디스크 용량 축소는 아님.** 압축 NPZ에서 원시 배열을 여전히 메모리에 읽으며 `N×249` 최종 특징 행렬도 RAM에 유지. LightGBM·DataFrame·예측 배열 등 추가 메모리가 필요하므로 전체 RAM 상한을 보장하지 않음. ZIP 전처리의 원시 기록 누적, 디스크 기반 배열·샤드 처리·외부 메모리 학습은 별도 후속 작업. 작은 데이터에서까지 메모리나 실행 시간이 줄어든다고 보장하지 않음.

2026-11-09 검증: 합성 테스트 35개 추가, 관련 127개·전체 470개 통과. float32/float64·단일 행 배치·경계/마지막 배치·빈 입력·비연속 뷰에서 기존 계산과 원소 단위 동일성 확인. 8,193개 합성 윈도는 `4096+4096+1`로 계산하며 변환 전 입력 슬라이스가 원본 메모리를 공유하는지 검사. NPZ 로더와 4,320개 윈도의 단독 평가도 배치 경로 사용 확인. **실제 대용량 데이터의 peak RSS·소요 시간·절감 비율은 측정하지 않았음.** AI-Hub ZIP/NPZ 부재로 실제 재학습·성능 재측정 미수행. Accuracy 0.9329 / Macro-F1 0.5838 및 운영 모델·UI 유지.

## 원본 시퀀스 시간 계약 (2026-11-08)

`build_enhanced_dataset.py`가 관측 시각 문자열 대신 파싱한 실제 시각으로 로봇별 기록을 정렬하도록 변경. 기존 문자열 정렬은 서로 다른 UTC offset이 섞이면 관측 순서를 바꿀 수 있었음. 공백 필터 옵션과 생성 윈도 감사 기록 추가. 저장된 운영 모델과 기존 데이터 파일은 변경하지 않음.

| 항목 | 적용 |
|---|---|
| 자산 ID | 숫자·결측·빈 문자열·앞뒤 공백 ID 거부. 문자열로 강제 변환하지 않음 |
| 시각 검사 | 해석된 `createdAt`의 ISO8601 유효성 확인. 기존 `lastUpdateTime` 대체 경로 유지. 누락·유효하지 않은 시각·같은 로봇의 중복 시각은 중단 |
| 시간대 | offset이 있으면 UTC로 정렬·비교. offset이 없으면 로봇 내부 공통 시계로만 취급. 같은 로봇에서 두 방식이 섞이면 중단 |
| 공백 기준 | 선택 옵션 `--max-gap-seconds`. 유한한 양수이며 나노초 단위로 표현 가능한 기준만 허용. 설정값보다 큰 인접 관측 간격을 세션 경계로 처리 |
| 윈도 연속성 | 30개 이력뿐 아니라 다음 진단 대상 관측까지 총 31개가 같은 세션인 경우만 생성. 보간·재표본화·센서값 생성 없음 |
| 정렬 유지 | 원본 대상 시각 표기는 `target_times`에 보존. 생성된 Validation 윈도와 `replay_display.parquet`의 `validx`·위치 1:1 정렬 유지 |
| 감사 정보 | 메타의 `sequence_audit`: 기준값·시각 정책, split별 입력 기록/로봇 수·기준 초과 공백 수·후보/제외/생성 윈도 수·시계 방식별 로봇 수 |

**공백 기준의 기본값은 미지정.** 관측 주기를 확인하지 않고 임의 기준을 넣지 않으므로, 옵션을 생략하면 공백 필터는 꺼져 있으며 `gaps=0`은 공백 없음의 증거가 아님. 실제 장치의 수집 주기와 허용 지연에 맞춰 `--max-gap-seconds`를 지정해야 함. 결측·중복 시각 검사는 옵션 유무와 무관하게 적용. 모든 세션이 너무 짧아 윈도가 없으면 NPZ 생성 전 중단.

감사 기록의 입력 건수는 기존 JSON 파싱·라벨 필터를 통과한 기록 기준. 원본 전체의 누락률·건너뛴 JSON 수를 증명하지 않음. 센서 누락값 대체 등 기존 `parse_record` 동작과 학습 인코딩 정책은 변경하지 않았으며, 시간 검사가 전체 데이터 품질을 보장하지는 않음. 대용량 원본의 실행 시간·메모리와 실제 성능 영향은 미검증.

2026-11-08 검증: 합성 레코드·ZIP 기반 테스트 48개 추가, 관련 76개·전체 435개 통과. UTC/KST 혼합 표기의 실제 시간순 정렬, 시간대 미지정 처리, 중복 시각·잘못된 ID 거부, 나노초 공백 경계, 기본 필터 비활성, 공백을 넘는 대상 관측 제외와 재생 정보 정렬 확인. 합성 62개 기록 사례의 후보 32개 중 공백을 넘는 30개를 제외하고 유효 윈도 2개 생성. 실제 AI-Hub ZIP/NPZ는 현재 프로젝트에 없어 원본 재생성·재학습·성능 재측정 미수행. Accuracy 0.9329 / Macro-F1 0.5838 및 운영 모델·UI 유지.

## 저장 모델 평가 명령 보호 (2026-11-07)

`evaluate_enhanced.py --report`의 무조건 덮어쓰기 제거. 기존 코드에서는 보고서 경로를 잘못 지정하면 이전 결과뿐 아니라 저장 모델·입력 데이터도 덮어쓸 수 있었음. 기존 파일·디렉터리·심볼릭 링크는 추론 전에 거부. 평가 도중 같은 경로에 파일이 생겨도 배타적 생성 모드 `open("x")`로 기존 내용 보존. 오류 시 종료 코드 2 반환.

| 항목 | 적용 |
|---|---|
| 읽기 전용 평가 | `evaluate_saved_model`로 평가와 CLI 저장 분리. 학습·후보 선택·모델 파일 수정 없음 |
| 공통 입력 검사 | 학습과 같은 인코딩·클래스 순서·249-feature 메타 계약 확인. 센서 배열·문자열 로봇 ID·정수 라벨 검증 공유 |
| 클래스 완전성 | 모든 선언 클래스의 Validation 표본 요구. 일부 클래스만 있는 집합은 이 명령에서 평가하지 않음 |
| 저장 Booster | 실제 모델의 특징 수와 반복당 클래스 모델 수를 메타와 대조한 뒤 추론 |
| 결과 유지 | 기존 Accuracy·Macro-F1·클래스별 precision/recall/F1/support·건수형 혼동행렬·오탐·미탐·보정 지표 유지 |
| 평가 근거 | `evaluation` 블록에 UTC 평가 시각, 입력 5개·관련 코드 4개의 SHA256, 전체 로봇 수·클래스별 윈도/독립 로봇 수 추가 |
| 출처 표시 | `--data-kind` 추가. 기본 `unspecified`, 합성 검사는 `synthetic_fixture`. 호출자 선언이며 출처 진위 검증은 아님 |

```bash
python src/evaluate_enhanced.py --data-dir data/datasets/robot-v2 --model-dir data/experiments/diagnosis-run-001 --report data/experiments/diagnosis-run-001/evaluation-run-001.json --data-kind aihub_recorded
```

AI-Hub 원본임을 확인한 평가 입력에만 `aihub_recorded` 사용. 이 값은 평가 데이터의 출처 주석이며 저장 모델의 학습 이력을 증명하지 않음. 재실행 시 새 보고서 경로 지정. `--report`를 생략하면 JSON을 표준 출력에만 출력.

단독 평가는 `enhanced_val.npz`만 읽으므로 Training과의 로봇 중복·학습 누출을 검사하지 않음. 해당 검사는 사전 점검·후보 학습 경로의 별도 책임이며 보고서 `limitations`에도 명시. 파일명만으로 공식 Validation임을 보장하지 않고, 파일 해시도 출처 진위나 실행 중 불변 스냅샷을 증명하지 않음. 자동 운영 모델 승격은 비활성.

2026-11-07 검증: 임시 LightGBM 모델과 합성 센서 윈도 기반 테스트 27개 추가. 관련 55개·전체 387개 통과. 정상 평가·표준 출력/파일 일치·입력 해시·클래스별 로봇 수·입력 파일 바이트 불변성, 모델/데이터 경로 오지정·심볼릭 링크·평가 중 파일 생성 시 보존 확인. 메타 계약·클래스 누락·비정상 센서·저장 Booster 불일치 차단 검사. 현재 프로젝트에 AI-Hub ZIP/NPZ가 없어 실제 원본 재학습·성능 재측정 미수행. 운영 모델·UI 및 Accuracy 0.9329 / Macro-F1 0.5838 유지.

## 학습 내부 후보 선택 정합화 (2026-11-06)

최종 후보 검토에 적용한 건수 검증을 학습 내부 후보 선택에도 적용. 기존 선택 코드는 소수점 6자리 점수로 정상 오탐 제한과 Macro-F1 순위를 계산. 합성 건수 사례에서 오탐률 `0.0500004`가 `0.050000`으로 반올림되어 제한을 넘는 후보가 선택되는 문제 재현 후 수정.

| 항목 | 적용 |
|---|---|
| 선택 함수 | `select_candidate`, 학습 내부 로봇 holdout의 후보별 평가 보고서 사용 |
| 입력 검사 | 최종 검토와 같은 점수·혼동행렬 검사 공유. 모든 후보의 클래스 순서·행 수·클래스별 실제 표본 수 일치 확인 |
| 순위 계산 | 건수에서 계산한 정확한 정상 오탐률로 후보 필터, 정확한 Macro-F1 내림차순 선택. 반올림 점수는 표시용으로 유지 |
| 동점 처리 | 정확한 Macro-F1이 같을 때에만 기존 검색 순서의 첫 후보 유지. 새로운 미탐·로그손실 동점 정책은 추가하지 않음 |
| 제한 미충족 | 모든 후보가 오탐 제한을 넘으면 분석용 최고 Macro-F1 후보를 남기되 `unconstrained_fallback`, `constraint_met=false` 기록. 승격 검토 제외 유지 |
| 선택 기록 | `experiment_report.json`의 `selection_decision`에 검색 순서·제한 통과 후보·선택 풀의 순위·선택 ID·비교 기준 저장. JSONL에도 `candidate_selected` 기록 |
| 실패 처리 | 점수 근거 또는 평가 분포 불일치 시 `selection_failed` 사유 기록 후 중단. 공식 Validation 추론과 후보 모델 저장 전 실행 |

`run_started`에도 설정한 오탐 상한 기록. 후보 선택 완료 후에만 선택 후보와 기존 모델을 같은 공식 Validation에서 비교. 공식 Validation의 점수로 후보 순위나 임계값을 변경하지 않음. 정상 위주 분류기의 Accuracy가 더 높아도, 오탐 제한 내 희소 고장 분류기의 Macro-F1이 높으면 후자를 선택하는 기존 목적 유지.

단일 학습 내부 로봇 holdout 기반의 선택 절차이며 다중 분할·seed 안정성 또는 통계적 유의성 검증은 아님. 클래스별 표본 수 일치가 원본 표본의 동일성을 증명하지는 않으며, 실제 경로의 공통 배열·분할 정보·입력 파일 해시를 함께 확인해야 함. 회차별 오탐 제약 고려는 이후 `constrained_macro_f1` 선택 옵션으로 추가(2026-11-17). 기본 `macro_f1`에는 미적용. 자동 운영 모델 승격 비활성 유지.

2026-11-06 검증: 합성 회귀 테스트 29개 추가 및 기존 LightGBM 통합 테스트 확장. 관련 202개·전체 360개 통과. 반올림 오탐 제한·Macro-F1 순위·정확한 동점·희소 고장 선택·제한 미충족 기록 확인. 통합 검사에서 12개 후보의 선택 시점에 공식 Validation 평가가 아직 없음을 확인하고, 잘못된 선택 근거가 있으면 평가·모델 저장 전 중단되는지 검사. 실제 AI-Hub ZIP/NPZ가 없어 원본 재학습·성능 재측정 미수행. 운영 모델·UI 및 Accuracy 0.9329 / Macro-F1 0.5838 유지.

## 후보 비교 근거 검증 (2026-11-05)

`promotion_gate`가 비정상 평가값을 검토 가능으로 판정하는 문제 수정. 기존 숫자 비교에서는 `NaN`이 개선 부족·성능 악화 조건에 걸리지 않아 `eligible=true`가 될 수 있었음. **자동 운영 모델 승격은 기존에도 비활성이며 이번에도 유지.** 이번 변경은 오프라인 후보 검토 자격 판정 보강.

| 검사 | 적용 |
|---|---|
| 점수 유효성 | 기존 모델·후보 양쪽의 Accuracy·Macro-F1·정상 오탐률·고장 미탐률은 유한한 0~1 숫자만 허용. 누락·문자열·불리언·NaN·무한대 거부 |
| 평가 근거 | 양의 정수 행 수, 중복 없는 클래스 순서, 정상 클래스, 모든 클래스의 실제 표본, 비음수 정수 건수형 혼동행렬 확인 |
| 점수 일관성 | 혼동행렬에서 네 점수를 재계산하여 저장 점수와 대조. 기존 보고서의 소수점 6자리 반올림 오차만 허용 |
| 비교 가능성 | 두 보고서의 클래스 순서·총 행 수·클래스별 실제 표본 수 일치 확인 |
| 경계값 | 반올림된 점수가 아닌 혼동행렬 정수 건수의 분수 연산으로 Macro-F1 개선폭·Accuracy 하락폭·오탐 상한·미탐 악화 비교 |
| 결과 기록 | 입력 문제는 `validation_errors`에 기존 모델·후보별로 기록. `reasons`, `eligible`, `automatic_promotion=false` 유지. 잘못된 임계값 설정은 예외로 중단 |

기존 정책인 Macro-F1 최소 0.01 개선, Accuracy 하락 최대 0.005, 정상 오탐률 최대 5%, 고장 미탐률 악화 없음은 변경하지 않음. 경계와 정확히 같은 값은 허용하되, 반올림으로만 경계를 충족하는 결과는 제외. 합성 회귀 사례로 Macro-F1 0.9000000 → 0.9099996이 6자리 표시상 0.900000 → 0.910000으로 보이더라도 최소 개선폭을 충족하지 못함을 검사.

클래스별 표본 수 일치만으로 동일한 원본 표본임을 증명하지는 않음. 실제 학습 경로는 기존 모델과 선택 후보에 동일한 공식 Validation 배열을 전달하며, 입력 파일 SHA256·분할 정보는 별도 실행 보고서에 보존. 이번 검사는 데이터 출처 진위, 통계적 유의성 또는 현장 안전성을 보장하지 않음. 합성 데이터 승격 제외와 수동 전환 원칙 유지.

2026-11-05 검증: 합성 건수 fixture 기반 테스트 120개 추가, 관련 148개·전체 331개 통과. NaN 통과 문제, 점수와 혼동행렬 불일치, 서로 다른 검증 분포, 반올림 경계, 정상 클래스가 마지막인 9개 클래스, 큰 정수 건수 합산 확인. 원본 ZIP/NPZ는 여전히 없어 실제 AI-Hub 재학습·성능 재측정 미수행. 운영 모델·UI 및 Accuracy 0.9329 / Macro-F1 0.5838 유지.

## Macro-F1 기준 반복 선택 (2026-11-04)

기존 후보 학습은 반복 횟수 선택에 기본 로그손실, 후보 간 최종 선택에 Macro-F1을 사용하는 구조. 새 후보 절차는 학습 내부 로봇 holdout의 무가중 Macro-F1을 기본 early stopping 지표로 사용. 트리의 학습 목적함수는 기존 `multiclass` 유지. **Macro-F1을 직접 미분해 학습하는 구현이 아니라, 생성된 반복 중 사용할 모델을 선택하는 기준 변경.**

| 항목 | 적용 |
|---|---|
| 평가 함수 | `macro_f1_eval`, 클래스 수를 고정한 Macro-F1, 표본 가중치 미사용 |
| 반복 선택 | Macro-F1 최대화, 개선 없는 40회 후 중단, 동일 최고 점수는 먼저 도달한 반복 유지 |
| 기본 지표 간섭 방지 | `metric="None"`으로 자동 기본 지표 제외, `first_metric_only=True` |
| 비교 옵션 | `--iteration-metric multi_logloss`로 로그손실 최소화 기준 실행 가능 |
| 저장 | 후보별 `iteration_history`, 실행 설정 `iteration_selection`, CSV의 `iteration_metric`, 후보 메타의 기준 지표 |
| 공식 Validation | 반복 횟수·후보 선택에 미사용. 선택된 후보의 최종 비교에만 사용 |

점수 이력은 첫 번째 값이 1회차이며 중단까지의 검증 점수 보존. `best_iteration`은 1부터 시작. 두 반복 선택 방식을 비교해 사용할 방법을 정할 때에도 학습 내부 holdout 정보만 사용하며, 공식 Validation 결과를 보고 기준을 고르지 않음. 정상 오탐 제한에 따른 후보 필터와 자동 운영 모델 승격 금지는 유지. 오탐 제한은 후보의 선택 반복에 적용하며 회차별 제약 최적화는 아님.

LightGBM 4.6.0의 [기본 지표 제외 설정](https://lightgbm.readthedocs.io/en/v4.6.0/Parameters.html#metric-parameters)과 [early stopping 동작](https://lightgbm.readthedocs.io/en/v4.6.0/pythonapi/lightgbm.early_stopping.html)을 확인하고 실제 라이브러리로 합성 테스트. 완전히 맞히는 점수가 유지될 때 첫 최고 반복으로 선택되는지, 로그손실 옵션은 최소값 반복을 선택하는지, 12개 조합의 회차 이력과 선택 결과가 일치하는지 검사.

2026-11-04 검증: 테스트 16개 추가 및 기존 통합 검사 확장, 전체 211개 통과. 합성 데이터의 콜백·학습 선택 절차 검증이며 실제 AI-Hub 재학습이나 성능 향상 검증이 아님. 기존 운영 모델·UI와 Accuracy 0.9329 / Macro-F1 0.5838 유지. 실제 점수 개선 여부는 원본 확보 후 평가 필요.

## 학습 전 사전 점검 (2026-11-03)

`train_diagnosis.py --preflight-only` 추가. 모델 학습·추론 및 전체 249-feature 행렬 생성 없이 입력 파일과 로봇 분할 가능성 점검. 원본 NPZ 배열은 메모리에 로딩하며 센서 유효성 검사는 4,096개 행씩 수행. 로봇 ID 문자열 검증·메타데이터 계약·클래스 범위/완전성 검사는 실제 학습 경로에서도 같은 함수를 사용.

| 검사 | 중단 조건 |
|---|---|
| 필수 파일 | 학습·검증 NPZ, 인코딩 메타, 기존 모델·메타 중 누락 |
| 센서 배열 | `X=(n,30,7)`, `S=(n,9)` 불일치, 비숫자·NaN·무한대·float32 변환 오버플로 |
| 라벨 | 정수형 1차원 배열이 아님, 행 수 불일치, 미등록 클래스 또는 선언된 클래스 누락 |
| 로봇 ID | 숫자형/결측 배열, 빈 문자열, 앞뒤 공백, `None`·`null`·`NaN`·`NaT` 문자열 |
| 모델 계약 | 인코딩·클래스 순서·249-feature 메타 계약 불일치 |
| 분할 | 공식 split의 로봇 중복 또는 모든 클래스를 포함하는 독립 로봇 holdout 구성 불가 |

보고서에 파일별 존재 여부, 클래스별 윈도 표본 수와 독립 로봇 수, 로봇 중복 수, 사용 가능한 fit/selection 계획, 문제 목록과 UTC 점검 시각 기록. `ready_for_candidate_comparison=true`는 입력·분할 사전조건 충족만 의미. 데이터 출처 진위, 저장 Booster 내용, 공학 특징의 계산 결과, 현장 성능은 검증하지 않음. `model_performance_evaluated=false`로 구분.

```bash
python src/train_diagnosis.py --data-dir data/datasets/robot-v2 --preflight-only --preflight-report data/experiments/diagnosis-readiness-run-001.json
```

종료 코드 0은 사전조건 충족, 2는 준비 미완료 또는 보고서 저장 오류. 준비 미완료 시에도 JSON 보고서는 저장. 기존 파일에는 덮어쓰지 않으므로 매번 새 보고서 경로 사용. `--preflight-report`는 `--preflight-only`와 함께 사용. 원본이 없는 현재 `data/processed`를 점검하면 `enhanced_train.npz`·`enhanced_val.npz` 누락 2건과 준비 불가 상태를 반환.

2026-11-03 검증: 합성 배열 기반 사전 점검 테스트 37개 추가, 전체 195개 테스트 통과. 모델 학습·추론·전체 특징 생성 미호출, 숫자/결측 로봇 ID 차단, 마지막 검사 배치의 비정상 센서값, 클래스 누락 시 학습 전 중단, 준비 미완료 보고서 보존 및 파일 덮어쓰기 거부 확인. 기존 운영 모델·UI 변경 없음. 실제 AI-Hub 재학습은 미수행이며 Accuracy 0.9329 / Macro-F1 0.5838 유지.

## 진단 검색 개선 (2026-11-02)

정상 언더샘플링과 클래스 가중치의 효과를 분리하기 위한 비교 절차 구현. 이전 코드는 무가중치 후보만 정상 최대 3배로 줄이고 가중치 후보는 전체 학습 표본을 사용해 두 조건의 효과가 함께 바뀌는 구조. 현재는 다음 두 축을 같은 로봇 holdout에서 조합해 총 12개 후보 비교.

| 비교 축 | 조건 |
|---|---|
| 정상 표본 | 전체 유지, 고장 표본 총합의 최대 2배·3배·5배 |
| 가중치 | `unweighted`, `sqrt_balanced`, `balanced` |
| 공통 조건 | 동일 fit/selection 로봇, seed, 249개 특징, LightGBM 설정 |
| 후보 선택 | 정상 오탐률 제한을 만족하는 후보 중 선택 Macro-F1 최대 |
| 공식 Validation | 후보 선택 후 선택된 후보와 기존 모델의 최종 비교에만 사용 |

샘플링은 fit 부분의 정상 표본에만 적용. 모든 고장 표본 유지, 선택·공식 검증 데이터는 원래 분포 유지. 비율은 상한이므로 정상 표본이 이미 적으면 추가 생성하지 않음. 기본 seed는 42이며, seed를 고정한다고 다른 데이터나 환경에서 동일 성능을 보장하는 것은 아님.

학습과 선택 양쪽에 모든 클래스가 존재하도록 로봇 단위 분할 검사 강화. 한 클래스가 로봇 한 대에만 있으면 중단. 각 클래스가 두 대 이상에 있더라도 64회 분할 시도에서 완전한 클래스 구성을 찾지 못하면 중단하므로 자산 분포 검토 필요. 같은 로봇의 윈도를 양쪽에 나누어 우회하지 않음.

| 산출물 | 기록 내용 |
|---|---|
| `experiment_report.json` | 12개 후보의 클래스별 precision/recall/F1/support·혼동행렬·오탐·미탐, 선택 후보와 기존 모델의 공식 평가, 분할별 클래스 표본 수·독립 로봇 수 |
| `training_events.jsonl` | 실행 시작, 후보 시작·완료·실패, 전체 완료. 완료된 후보 결과는 후속 실패 시에도 보존 |
| `selection_results.csv` | 후보별 샘플링·가중치·학습 표본 수·Accuracy·Macro-F1·오탐·미탐 비교표 |
| 모델·메타데이터 | 선택된 후보만 별도 출력. 운영 모델 변경 없음 |

보고서에 입력 NPZ·인코딩 메타·기존 모델·학습 코드의 SHA256 및 Python/NumPy/pandas/LightGBM/scikit-learn 버전 기록. 출력 폴더가 비어 있지 않으면 중단하여 이전 결과 보존. `data_kind`는 호출자가 선언한 출처이며 독립적인 진위 검증이 아님. `synthetic_fixture`·`unspecified` 실행은 승격 검토 대상에서 제외. 선택 오탐 제한을 만족하는 후보가 없어도 검토 대상에서 제외하며 자동 승격은 모든 경우 비활성.

**실행 검증 범위:** 불균형 합성 fixture에서 12개 조합 학습·저장, 실제 샘플링 표본 수, 검증 호출 순서, 실패 기록 보존, 재실행 덮어쓰기 차단, 운영 모델 바이트 불변성 테스트. 실제 AI-Hub ZIP/NPZ는 현재 환경에 없어 원본 재학습 미수행. **공식 Accuracy 0.9329 / Macro-F1 0.5838은 변경 없음.** 이번 절차 구현을 과거 SMOTE 또는 2·3·5배 실험의 실행 증거로 소급하지 않음.

2026-11-02 검증: `python -m pytest -q tests/test_diagnosis_search.py tests/test_ml_upgrade.py` 52개 통과, `python -m pytest -q tests` 전체 158개 통과. 테스트 통과 수는 파이프라인 검증 결과이며 모델 성능 지표가 아님.

후속 우선순위:

1. AI-Hub 원본 복원, 장치 ID·인코딩 호환성과 클래스별 독립 로봇 수 확인.
2. 원본으로 동일 조건 검색 실행. 부족한 고장 자산은 별도 수집하거나 평가 한계로 기록.
3. 학습 데이터 내 여러 로봇 분할·seed로 선택 안정성 확인. 공식 Validation에 맞춘 반복 튜닝 금지.
4. 독립 보정 데이터의 확률 보정, 클래스별 미탐 분석과 최종 공식 평가. Macro-F1뿐 아니라 오탐·미탐·희소 클래스 성능 동시 확인.

## 이번 작업 완료

| 구분 | 변경 | 확인 결과 |
|---|---|---|
| 공개 PHM 데이터 | NASA 공식 FD001 다운로드·체크섬·출처 기록 | 100대 학습 / 100대 테스트 확보 |
| RUL 학습 | 엔진 분리, 인과적 특징, 후보 4개, 기준선 비교 | MAE 39.08 → 14.38 cycle, RMSE 18.73 cycle |
| 불확실성 | 독립 엔진 보정·split-conformal 구간 | 목표 90%, 테스트 포함률 94%, 평균 폭 65.97 cycle |
| 결과 화면 | 엔진 100대 선택, 예측·정답·구간 그래프, API | AGV 실시간 PHM과 분리 |
| 로봇 데이터 | 장치 ID·목표 시각 보존, 공식 split 자산 중복 차단 | 작은 ZIP fixture로 생성·분리 검증 |
| 진단 학습 | 로봇 holdout 선택, 샘플링 4종 × 가중치 3종, 공통 249-feature | 합성 fixture로 12개 조합 실행 검증; 원본 데이터 재학습 미수행 |
| 진단 평가 | 클래스별 recall/F1·오탐·미탐·ECE·승격 조건 | Macro-F1 단독 또는 Accuracy 단독 승격 방지 |
| 운영 모델 보호 | 실험 경로 분리, 인코딩 계약 확인, 자동 승격 금지 | 기존 모델 유지 |

원본 AI-Hub ZIP/NPZ는 현재 작업 환경에서 확보하지 못한 상태. 기존 로봇 진단 Accuracy 93.29%, Macro-F1 0.5838은 **변경 전 저장 지표**. 새로 측정한 NASA 수치와 혼합하지 않음.

## 후속 단계

| 단계 | 목표 | 구현·실험 | 완료 기준 | 의존 조건 |
|---|---|---|---|---|
| 1 | 재현 가능한 PHM 기준 | FD001·holdout·기준선·구간·UI | 보고서·테스트·재현 명령 공개 | **이번 작업 완료** |
| 2 | 일반화 확인 | 학습 엔진 group CV, FD002~FD004 조건 정규화, 비대칭 고장 지연 비용, 엔진 bootstrap 오차 구간 | fold별 성능·조건별 실패 사례·기준선 비교 | 공개 데이터 추가 확보 |
| 3 | 희소 고장 진단 개선 | AI-Hub 데이터 복원, 고정 인코딩, 로봇 holdout, 가중치 비교, 독립 확률 보정 | 기존 모델과 동일 검증셋의 Macro-F1·오탐·미탐·ECE 비교 | **AI-Hub 원본 필수** |
| 4 | 데이터 수집 신뢰성 | 정상 포함 전체 관측 저장, 센서 관측/수신 시각 분리, 중복·역순·지연 처리, 고장/정비 episode | 누락·재연결·지연 fixture에서 라벨 계약 검증 | 실제 센서 없으면 공개 데이터 리플레이 사용 |
| 5 | 예측·정비 연결 | 데이터 기반 열화 리플레이, 모델 버전/출처 표시, 경고 임계값 hysteresis, 불확실 시 점검 우선 | 정상→열화→고장→정비 전 흐름을 원시 관측과 대조 | 엔진 데모를 AGV 고장 모델로 표현하지 않기 |
| 6 | 실행 환경 검증 | Docker clean build, MQTT 왕복·TTL·오프라인, 연속 실행 지연/메모리 | 환경별 결과·지연 p50/p95·복구 로그 | Docker daemon·MQTT broker 필요 |
| 7 | 시연 마감 | 최신 화면·정량 실험·데이터 한계 중심 2~3분 영상, 재현 패키지·설명 문서 | 타인이 처음부터 실행하고 결과 재현 | 촬영·문서·환경 최종 확인 |

원본 데이터 확보 전에도 2·4·5단계 진행 가능. 3단계 성능 개선은 데이터 없이 숫자를 만들지 않으며, 데이터 확보 후 다시 추정. 실제 제조 설비 적용에는 장비 연결·현장 고장 라벨·안전 검증을 별도 기간으로 편성.

## 로봇 재학습 명령

```bash
python src/build_enhanced_dataset.py --base-dir /path/to/AI-Hub --out-dir data/datasets/robot-v2
python src/train_diagnosis.py --data-dir data/datasets/robot-v2 --preflight-only --preflight-report data/experiments/diagnosis-readiness-run-001.json
python src/train_diagnosis.py --data-dir data/datasets/robot-v2 --output data/experiments/diagnosis-run-001 --data-kind aihub_recorded --normal-ratios 0 2 3 5
python src/evaluate_enhanced.py --data-dir data/datasets/robot-v2 --model-dir data/experiments/diagnosis-run-001 --report data/experiments/diagnosis-run-001/evaluation.json
```

원본 AI-Hub 데이터임을 확인한 경우에만 `--data-kind aihub_recorded` 사용. `--normal-ratios 0`은 전체 정상 유지이며, `--weight-modes unweighted`로 샘플링 효과만 비교 가능. 실행마다 새 출력 폴더 사용. 합성 테스트 결과를 실제 성능 근거로 사용하지 않음.

기존 `train_enhanced.py` 진입점은 새 파이프라인 호출. `groups` 없는 기존 NPZ는 로봇 단위 평가를 증명할 수 없어 재생성 필요. 공식 train/validation에 같은 장치가 있으면 중단하고 분할 정책을 검토. 입력 인코딩이 운영 모델과 다르면 비교 중단; 데이터셋/모델 버전별 동일 인코딩으로 재구성 필요.

후보 선택은 학습 데이터 안의 로봇 holdout에서만 수행. 공식 validation은 선택된 후보와 기존 모델의 최종 비교에 사용. 기존 인코딩 어휘와의 호환을 유지하며, 데이터 builder의 범주 어휘는 두 공식 split을 참고하는 기존 계약 유지. 향후 신규 모델 버전에서는 train-only 인코딩·미지 범주 처리를 별도로 설계.

승격 검토 조건: Macro-F1 최소 0.01 개선, Accuracy 하락 최대 0.005, 정상 오탐률 최대 5%, 고장 미탐률 악화 없음, 모든 클래스 검증 표본 존재. 조건 충족은 후보 자격일 뿐 배포 승인 아님. 가중치 모델의 확률 보정·센서 계약·현장 검증 후 수동 전환.

## 설명 가능한 현재 결과

"서비스 로봇의 고장 진단과 3D 정비 관제 흐름을 구현하고, 공개 엔진 열화 데이터로 학습형 잔여수명 평가를 추가했다. 자산별 학습·선택·보정 분리와 기준선 비교를 적용했으며, 오차뿐 아니라 예측 구간 폭·포함률도 공개했다. 엔진 실험 결과는 로봇 현장 성능과 구분한다."
