# 평가 모듈 (C2) — `src/eval.py`

모든 모델의 점수는 이 파일 하나로 계산합니다. 학습 스크립트(B1)는 예측만 저장하고, 지표 계산은 전부 여기서 합니다.

## 1. 입력

**예측 파일** (B1이 저장, 이름 예: `val_logits.csv`)

| 열 | 내용 |
|---|---|
| `patch_id` | `patches_v2.csv`의 patch_id |
| `label` | 정답 클래스 index (아래 순서) |
| `logit_0` … `logit_9` | 모델 출력 logit. 예측은 argmax로 계산 |

**patch 목록**: `patches_v2.csv` (sha256 `8cc621e7…`). `group_id, split, source, label, boxes_in_crop, pure, copy`를 씁니다.

- 예측 파일의 `label`(index)이 patch 목록의 `label`(클래스 이름)과 하나라도 다르면 **멈춥니다.** 학습 스크립트가 클래스 순서를 다르게 매긴 경우를 잡기 위해서입니다.
- 혼재 patch의 정답 후보는 `boxes_in_crop`의 클래스 id(`클래스id:x0,y0,x1,y1`을 `;`로 연결)와 patch 자신의 라벨입니다. **id 0은 Broken-rail**(제외 클래스)이라 후보에서 뺍니다. 모델 출력 0은 normal이기 때문입니다.

**클래스 순서 (locked)**: 0 normal, 1 Corrosion, 2 Cracks, 3 Flakings, 4 Joints, 5 Missing-fastener, 6 Shelling, 7 Spalling, 8 Squats, 9 Wheel-burn

## 2. 평가 대상

- **주 평가**: `pure == 1` 그리고 `copy == 0`
- **보조 평가**: `pure == 0` (혼재 patch). crop 안에 있는 클래스 중 하나를 맞히면 정답 (`mixed_patches.any_hit_accuracy`)
- 예측 파일에 지정한 split 외의 행이 있으면 멈춥니다.
- **test는 `--allow-test` 없이는 계산하지 않습니다.** C6에서 한 번만 씁니다.

## 3. 지표

| 이름 | 정의 |
|---|---|
| `binary_recall` | 결함 patch 중 결함(어느 클래스든)으로 예측한 비율. 결함을 normal로 놓치지 않은 비율 |
| `false_alarm_rate` | normal patch 중 결함으로 예측한 비율. **binary_recall과 항상 같이 보고** |
| `macro_f1_defect9` | 결함 9종의 F1 평균 (주 지표) |
| `macro_f1_defect8_no_joints` | Joints를 뺀 결함 8종 F1 평균 |
| `macro_f1_10` / `macro_f1_no_joints` | normal 포함 10종 / Joints만 뺀 9종 |
| `per_class` | 클래스별 support, recall, precision, F1, `source_flag` |
| `confusion_split` | **결함→normal**, **normal→결함**, **결함→다른 결함**, **결함→맞는 결함** 개수와 비율. normal 라벨 잡음(판정 가능한 정상 patch의 24%에 결함 흔적)이 있으니 결함↔normal과 결함↔결함 혼동을 나눠서 봅니다 |
| `defect_class_acc_given_flagged` | 결함으로 잡은 patch 중 클래스까지 맞힌 비율 |
| `confusion_matrix` | 10×10, 행 = 정답, 열 = 예측 |
| `bootstrap_ci_95` | **group_id 단위** bootstrap(기본 2,000회) 95% 구간. 주 평가 집합의 그룹은 **val 10개, test 11개**입니다(split_v2의 13·14그룹 중 순수 patch가 없는 웹 이미지 한 장짜리 그룹 제외). 아래 "빠진 클래스" 참고 |
| `source_composition`, `groups_per_class` | 클래스별 출처(video/photo) 비율과 그룹 수 |

**bootstrap에서 빠진 클래스**: 그룹이 적은 클래스는 재표집 한 회차에 아예 안 뽑힐 수 있습니다. val에서 Joints는 10그룹 중 2개에만 있어 약 10%의 회차에서 빠집니다((8/10)^10). 그런 회차도 버리지 않고, macro 평균은 남은 클래스로 계산합니다. 회차를 버리면 구간이 "그 클래스가 뽑힌 경우만"의 구간으로 바뀌기 때문입니다. 대신 얼마나 자주 빠졌는지 함께 기록합니다.

- `bootstrap_ci_95.<macro 지표>.resamples_missing_class`: 그 지표가 평균하는 클래스 중 하나라도 빠진 회차 수
- `bootstrap_ci_95._info.class_absent_resamples`: 클래스별로 빠진 회차 수 (평가 집합에 아예 없는 클래스는 세지 않음)

실제 val(2,000회, seed 0): Joints 198회, Missing-fastener 58회, Corrosion 49회, 그 외 9회 이하. `macro_f1_10`·`macro_f1_defect9`는 291회(14.6%), `macro_f1_no_joints`·`macro_f1_defect8_no_joints`도 107회(5.4%)에 빠진 클래스가 있습니다. 결과표에는 이 비율을 각주로 적습니다.

**출처 편중 표시**: Joints, Missing-fastener는 `source_flag: true`. 결과표에서 † 표시합니다 (사진 위주 클래스라 출처만으로 구분될 수 있음).

## 4. 실행

```bash
python src/eval.py --pred runs/M4/probe/10/seed0/val_logits.csv \
                   --patches /content/drive/MyDrive/railguard/patches/patches_v2.csv \
                   --out runs/M4/probe/10/seed0/val_metrics.json
```

출력 형식 (숫자는 예시):
```
val: n=… | defect recall 0.983 [0.976, 0.991] | false alarm 0.219 [0.196, 0.246] | macro-F1 defect9 0.746 [0.722, 0.770] | no Joints 0.788 [0.768, 0.806]
```

학습 중 학습률 선택에 쓸 때(B1):
```python
from eval import evaluate, select_metric
res = evaluate(pred_csv, patches_csv, split="val", n_boot=0)   # 선택 단계는 bootstrap 생략
score = select_metric(res, "macro_f1_no_joints")               # locked.search.select_by
```

seed 묶음 평균(C6 결과표): `aggregate_seeds([res_seed0, res_seed1, ...])`

## 5. 검증

`python tests/test_eval.py` 또는 `python -m pytest tests/` — patches_v2와 같은 열 형식의 합성 데이터로 완벽 예측, 혼동 분리 개수, Joints 포함/제외, 혼재 patch 채점(Broken-rail box 제외 포함), `boxes_in_crop` 파싱, 클래스 순서 불일치 거부, test 차단, 선택 지표·seed 평균을 확인합니다.

**실제 `patches_v2.csv`(sha256 `8cc621e7…8705`) 확인** — val 전체 2,061행에 가짜 예측을 넣어 실행:

| 예측 | 주 평가 (n = 1,037) | 혼재 patch (n = 1,024) |
|---|---|---|
| 정답 그대로(오라클) | 모든 지표 1.000, 구간 [1.000, 1.000] | any-hit 1.000 |
| 무작위 logit | defect recall 0.884, false alarm 0.889, macro-F1 defect9 0.093 | any-hit 0.223 |
| 클래스 1·2 바꿔 씀 | `ValueError` (234행 라벨 불일치)로 중단 | — |

클래스별 val 그룹 수는 PATCHES.md 4절과 같습니다(Joints 2, Corrosion 3, …).
