# patch 목록 (A 파트 결정 기록)

`patches_v2.csv`가 **모든 실험이 쓰는 동결된 patch 목록**입니다(split은 `split_v2.csv`). 파일은 git에 넣지 않고 Drive `railguard/patches/`에 둡니다. 아래 명령으로 언제든 같은 파일이 다시 만들어집니다.

```
python -I src/make_split.py <데이터경로> data/split_v2.csv --merge data/dup_videos.csv --min-groups 3
python -I src/patches.py <데이터경로> --split data/split_v2.csv --with-copies --out data/patches_v2.csv
```

| 파일 | 내용 | sha256 |
|---|---|---|
| `split_v2.csv` (git) | **현재 split.** 중복 영상을 합친 84그룹 (train 57 / val 13 / test 14) | `09c36e482b72530cc566c7d39b22ee78af30ee2870ca47146378458821e81d6b` |
| `patches_v2.csv` (Drive) | **동결본.** split_v2 기준, 128px, 레일 규칙(A9에서 조임), Roboflow 사본 포함 (30,760행) | `8cc621e7034706105773b58b3f429bc23cc4c267fd87bb4571b863a3400f8705` |
| `split_v1.csv`, `patches_v0*/v1*.csv` | 이전 버전. 기록용이며 실험에 쓰지 않음 | — |

동결본은 독립 검증 스크립트로 30,760행 전부를 원본 label에서 다시 계산해 확인했습니다(crop 범위, box 목록, `pure`, `occupancy`, 검은 여백, 정상 patch의 box 비겹침, split·그룹·사본 일관성).

## 1. 결정 사항과 근거

| 항목 | 결정 | 근거 |
|---|---|---|
| **split_v2** | 이름만 다른 같은 영상 12쌍(`data/dup_videos.csv`)을 한 그룹으로 합친 뒤 다시 나눔. val·test에서 각 클래스가 3개 이상 그룹에 들어가도록 유도(`--min-groups 3`) | split_v1에서 WhatsApp으로 다시 공유돼 이름이 바뀐 같은 영상(프레임 번호까지 일치)이 train과 val·test에 갈라져 있었음: WA0014(test 109장)=WA0017(train), WA0019(test 26장)=WA0016(train), WA0007(val 45장)=WA0005(train), WA0003(val 38장)≈WA0004(train). **test의 29%, val의 24%가 train에 같은 영상이 있는 이미지**. dHash 최근접 검사에서 거리 0인 val·test 이미지가 split_v1 24장 → split_v2 0장. 회전·반전에 무관한 256-bit 검사(`eda/near_dup_check.py`)는 split_v1에서 이 12쌍을 정확히 모두 찾고(양성 대조) split_v2에서는 0쌍 |
| patch 크기 | **128px** (모델 입력은 224로 리사이즈) | 112px는 순수 patch가 5~10% 많지만, 점유율 50% 이상인 비율이 Wheel-burn 82%(128px는 66%), Corrosion 63%(46%)로 늘어 큰 결함의 pointing game이 거의 불가능해짐. 160px는 혼재와 검은 여백 탈락이 늘어남 |
| 결함 patch | box마다 1개, 중심을 box 중심에서 최대 32px 무작위 이동 | 결함이 항상 가운데 오면 "가운데만 보는" 모델이 pointing game 점수를 얻음 (팀 문서 #3) |
| 정상 patch | **레일 규칙**: 결함 주변(2.5 patch 이내)의 레일면 결함 box 중심으로 레일 축을 추정하고(PCA), 결함에서 축을 따라 128~320px 떨어진 **축 위**의, 어떤 box와도 겹치지 않는 곳. 축이 불확실하면(중심들이 축 방향으로 0.5 patch 미만 퍼짐, 또는 축에서 0.4 patch 넘게 벗어난 중심이 있음 = 레일 두 개·곡선) 뽑지 않음. 주변 box로 축을 못 정하면 그 결함 box가 길쭉할 때만(장축 ≥ 단축×2, ≥64px, Cracks 제외) 그 장축을 씀. 결함 box 3개당 1개, 이미지당 최대 2개 | 무작위 규칙은 정상 patch가 자갈·침목 위주라, 모든 box를 가려도 단순 선형 모델이 결함/정상을 70.7% 구분함. 레일 규칙은 0.53~0.56(seed 4개, 우연 50%) (팀 문서 #1). 처음 규칙(이미지 전체 box로 방향 추정, 실패 시 box 장축)은 A9 육안 검수에서 60장 중 약 14장(23%)이 자갈·침목·체결구·건물 등 레일 밖이어서 조였고, 조인 뒤 같은 방식의 60장에서 자갈 5장(8%, A9 판정 기준). 대가로 정상 patch(train 순수)가 2,097 → 1,289장, 사진 출처 정상 patch가 대부분 빠짐 |
| 검은 여백 | 거의 검은 픽셀(grey < 10)이 5% 이상이면 버림 | 리사이즈 여백 띠(모든 출신)와 회전 증강 모서리(원래 train 출신)를 구분 없이 제거 (#16) |
| 잘못된 box | 한 변이 2px 미만인 box는 결함 patch를 만들지 않음(정상 patch는 계속 피함) | 배포본에 높이 0.27px·0.5px인 box가 2개 있어, 결함이 보이지 않는 patch가 결함 라벨을 달게 됨. 3px 이상은 실제 작은 균열이 연속적으로 있어 유지 |
| 단일 라벨 vs multi-label | **A안: 순수 patch(다른 클래스 box가 없는 patch)로 학습·주 평가.** 혼재 patch는 지우지 않고 보조 평가에 씀 | multi-label(B안)은 모든 파트의 지표·CLIP·few-shot 정의를 바꿔야 하고 제안서의 "9 classes + normal" 분류와 맞지 않음. 원본 기준으로 Joints(43장)를 뺀 모든 클래스가 50-shot을 채움 (#10) |
| Roboflow 사본 | 파일에는 **train에서만** 같은 원본의 나머지 사본 2장의 patch가 있음 (`copy` 1, 2). **실험에서는 쓰지 않음 (11/24 팀 결정, config PR #2 `filters.train`)** | 사본은 같은 원본을 회전·노출만 바꾼 것이라 새 정보가 적음. 모든 라벨 예산(1-shot~all)이 같은 조건(`copy == 0`)이어야 곡선 비교가 깔끔하고, probe의 "증강 없음"과도 맞음. 대가로 all 예산이 작아짐(예: Joints 54, Missing-fastener 127). val·test에는 원래 사본이 없음 |
| Joints | **유지하되 "표본 부족"으로 표시** | 순수 patch가 val 9장(그룹 2개), test 9장(그룹 3개). 신뢰구간이 매우 넓음. 증강으로는 평가 표본이 늘지 않음 |
| Broken-rail | 제외 (기존 결정) | box 46개 |

## 2. 열 정의

| 열 | 뜻 |
|---|---|
| `patch_id` | 행 번호 기반 ID |
| `image_path` | 데이터 루트 기준 이미지 경로 |
| `group_id`, `split` | split_v2의 그룹과 split (합친 그룹은 `vid:A+B` 형태) |
| `source` | video / photo / web |
| `crop_x`, `crop_y`, `crop_size` | 이미지 픽셀 기준 crop 왼쪽 위와 한 변 길이(128) |
| `label` | 클래스 이름 또는 `normal` |
| `boxes_in_crop` | crop과 겹치는 모든 box, `클래스id:x0,y0,x1,y1`(crop 좌표, crop 경계로 자름)을 `;`로 연결. 정상 patch는 빈칸. 클래스 id는 원 데이터셋 번호이고 **0은 Broken-rail**(제외 클래스)입니다. id 0 box가 든 patch는 31개이고 모두 `pure == 0`입니다. 모델 출력에서 0을 normal로 쓰면, 혼재 보조 평가에서는 id 0 box를 정답 후보에서 빼야 합니다 |
| `aug_flag` | 원래 train 폴더(Roboflow 증강본) 출신이면 1 |
| `orig_id` | 원본 이미지 이름. **같은 원본의 사본은 같은 값** |
| `copy` | 0 = split의 대표 이미지, 1·2 = 추가 사본 (train에만 있음) |
| `pure` | 1 = crop 안에 다른 클래스 box가 없음 (정상 patch는 1) |
| `occupancy` | 같은 클래스 box가 crop을 덮는 비율 = pointing game의 우연 기준선 |

## 3. 각 파트가 쓰는 방법

| 용도 | 필터 |
|---|---|
| **학습 (100%)** | `split == train and pure == 1 and copy == 0` (팀 결정: 사본 미사용) |
| **few-shot 샘플링** | **직접 뽑지 말고 `data/fewshot_v2.csv`를 씀**(아래 5절). 모든 모델이 같은 subset을 보게 하기 위함 |
| **val·test 주 평가** | `split in (val, test) and pure == 1` (val·test에는 사본이 없음) |
| **보조 평가 (혼재 장면)** | `split == test and pure == 0`. 예측이 `boxes_in_crop`에 있는 클래스(id 0 = Broken-rail 제외) 중 하나면 정답으로 채점 |
| **pointing game** | 결함 patch 중 `occupancy < 0.5`만. 제외 개수는 클래스별로 보고. 기준선은 `occupancy` |
| **bbox 가림 진단** | `boxes_in_crop`의 box를 가림. 정상 patch는 결함 patch의 box 위치를 빌려 같은 자리를 가림 |

학습 증강은 모든 모델에 같은 설정을 씁니다(B1 공통 스크립트). 반전·90° 회전·약한 밝기 변화는 사용, 임의 각도 회전(검은 모서리)·강한 color jitter·grayscale(Corrosion·Wheel-burn의 색 단서)·결함 잘라 붙이기는 사용하지 않습니다.

## 4. 개수

**순수 patch (`copy == 0`, 주 실험 단위)** 와 학습용 추가 사본 patch 수입니다. 괄호 안은 그 클래스가 들어 있는 그룹 수입니다.

| 클래스 | train | val | test | train 추가 사본 (전체) |
|---|---|---|---|---|
| Corrosion | 964 | 137 (3) | 275 (3) | 2,152 |
| Cracks | 444 | 80 (5) | 147 (3) | 1,885 |
| Flakings | 584 | 161 (4) | 174 (3) | 1,745 |
| Joints | 54 | 9 (2) | 9 (3) | 155 |
| Missing-fastener | 127 | 22 (3) | 15 (4) | 244 |
| Shelling | 894 | 127 (5) | 413 (4) | 2,162 |
| Spalling | 509 | 176 (7) | 109 (7) | 1,668 |
| Squats | 342 | 46 (4) | 53 (4) | 1,405 |
| Wheel-burn | 568 | 63 (7) | 78 (6) | 1,716 |
| normal | 1,289 | 216 (5) | 377 (8) | 1,758 |

전체 30,760행: 대표 이미지 15,870, 사본 1 7,472, 사본 2 7,418. 결함 patch의 혼재(`pure == 0`) 비율과 점유율은 PR #1 본문을 참고하세요.

**few-shot 후보 풀** (train, `pure == 1`, `copy == 0`): 원본 수 / 그룹 수

| Corrosion | Cracks | Flakings | Joints | Missing-fastener | Shelling | Spalling | Squats | Wheel-burn | normal |
|---|---|---|---|---|---|---|---|---|---|
| 455 / 9 | 263 / 15 | 302 / 15 | **43** / 8 | 95 / 22 | 439 / 18 | 327 / 23 | 277 / 23 | 435 / 19 | 1,124 / 28 |

그룹 수가 k보다 적으면 "모든 shot을 서로 다른 그룹에서"는 불가능합니다(50-shot은 모든 클래스, 10-shot도 Joints는 경계). 그래서 그룹을 돌아가며 한 장씩 뽑는 방식으로 최대한 퍼뜨립니다. **Joints 50-shot은 원본 43장 전부**를 씁니다. Corrosion은 train 그룹이 9개뿐이라 10-shot부터 같은 그룹에서 2장 이상 뽑힙니다.

## 5. few-shot 목록 (`data/fewshot_v2.csv`, A6)

`src/fewshot.py`가 만든 **고정 목록**입니다(git에 포함). 모든 파트가 이 파일로 k-shot 학습 데이터를 고릅니다.

```
python -I src/fewshot.py                      # data/patches_v2.csv -> data/fewshot_v2.csv (seed 0~9, k = 1, 5, 10, 50)
```
```python
import sys; sys.path.insert(0, 'src')
from fewshot import load_subsets
ids = load_subsets('data/fewshot_v2.csv', k=5, seed=3)          # patch_id 집합 (10개 클래스 × 5)
train = patches[patches.patch_id.isin(ids)]
```

| 규칙 | 내용 |
|---|---|
| 후보 | `split == train`, `pure == 1`, `copy == 0`. 9개 결함 클래스 + normal |
| 1 shot | 원본(`orig_id`) 1장에서 patch 1개. 같은 원본이 두 번 뽑히지 않음 |
| 그룹 분산 | 클래스마다 그룹 순서를 섞은 뒤 그룹을 돌아가며 한 원본씩 뽑음. 그룹이 소진되면 남은 그룹에서 계속 |
| 포함 관계 | 같은 seed에서 1-shot ⊂ 5-shot ⊂ 10-shot ⊂ 50-shot (곡선이 샘플 운에 덜 흔들림) |
| seed | seed마다 다른 원본이 뽑힘 (seed 0과 1의 5-shot 50개 중 겹침 1개) |
| 부족한 클래스 | Joints 50-shot = 43개(원본 전부). Corrosion은 그룹 9개라 10-shot부터 같은 그룹에서 2개씩 |

열: `seed, shots, label, patch_id, orig_id, group_id, rank` (k-shot 집합 = `rank < k`). 생성은 결정론적이며, 후보 조건·원본 중복 없음·크기·그룹 분산·포함 관계를 검사해 모두 통과했습니다.

## 6. 알려진 한계 (보고서에 그대로 쓸 것)

- **그룹이 적은 클래스:** 순수 patch 기준 Joints는 val 그룹 2개·test 그룹 3개, Corrosion은 val·test 각 3개입니다. group bootstrap 신뢰구간이 넓으므로 결과표에 표시합니다.
- **split_v2의 비율 편차:** 그룹을 합치고 그룹 수 조건을 넣은 대가로 box 비율이 split_v1보다 덜 고릅니다(예: Corrosion test 24%, Spalling val 22%).
- **선택 편향:** 순수 patch만 쓰면 결함이 빽빽한 장면이 빠집니다. 혼재 patch 보조 평가로 보완합니다.
- **정상 patch가 없는 이미지:** 3,133장 중 1,490장(48%)에서 정상 patch가 없습니다. 결함이 빽빽해 box와 겹치지 않는 레일이 없거나, 레일 축을 믿을 만하게 추정할 수 없는 경우(작은 box 하나, 체결구·이음매 사진, 레일 두 개가 가까운 장면)입니다.
- **정상 patch의 그룹 수:** 순수 정상 patch는 val 5그룹·test 8그룹에서만 나옵니다(사진 세션·웹 이미지는 대부분 빠짐). normal 클래스의 group bootstrap 구간이 넓어지고, 정상 patch는 거의 전부 영상 출처입니다.
- **노출:** 하얗게 날아간 patch가 정상 18%, Flakings 31%, Spalling 18%, Cracks 17%, Squats 17%입니다. 결함/정상을 가르는 단서는 아니지만 결함 클래스 사이의 단서가 될 수 있습니다.
- **Joints·Missing-fastener의 정상 짝:** 체결부·이음매 위치 라벨이 없어 "클립 있음 vs 없음" 같은 짝을 만들 수 없습니다. 조인 레일 규칙은 이 사진들에서 정상 patch를 거의 뽑지 않으므로, 두 클래스는 정상과 출처(사진 vs 영상)부터 다릅니다. 결과는 장면 구분일 가능성이 큽니다 (#2).
- **정상 patch 오염 (A9 육안 검수, `data/a9_normal_review.csv`):** 무작위 60장(split별 20장, 이미지당 1장)을 한 사람이 판정했습니다. 기준은 "은백색, 세로 무늬는 정상, 구불구불하거나 가로 무늬·패임·얼룩은 문제"입니다.

  | 판정 | 장수 |
  |---|---|
  | 깨끗함 | 14 |
  | 뚜렷한 결함 흔적(패임, 큰 얼룩, 검은 세로줄 등) | 10 |
  | 까만 점 몇 개 | 17 |
  | 하얗게 날아가 판정 불가 | 10 |
  | 자갈(레일 밖) | 5 |
  | 레일 측면·가로로 찍힌 레일(판정 보류) | 4 |

  판정 가능한 레일면 41장 중 **뚜렷한 결함 흔적 10장(24%, 95% CI 14~39%)**, 까만 점까지 포함하면 **27장(66%, 51~78%)**입니다. 즉 이 데이터의 `normal`은 "결함 없는 레일"이 아니라 **"라벨러가 box를 치지 않은, 결함 근처의 레일"**입니다. 까만 점 중 얼마가 실제 결함(Squats·Spalling 초기)이고 얼마가 먼지·압축 잡음인지는 이 해상도에서 구분하지 못했습니다. **오염률은 24%를 주 수치로, 66%는 상한으로만 씁니다.** 라벨러가 친 box는 128px crop 안에서 짧은 변이 8px 미만인 것이 하나도 없고(하위 5%: Cracks 11, Spalling 12, Squats 15, Shelling 18px), 까만 점은 대부분 몇 px라 이 데이터의 라벨 기준보다 작습니다. 레일 밖(자갈)은 5/60(8%, 4~18%)입니다.

  결과 해석에 미치는 영향: 결함↔normal 혼동의 일부는 모델 오류가 아니라 라벨 잡음입니다. 그래서 (1) 결함↔normal 혼동과 결함 클래스끼리의 혼동을 따로 보고하고, (2) 오분류된 normal patch 일부를 이 기준으로 다시 확인합니다. normal 정밀도·재현율은 상한이 100%보다 낮다고 보고 해석합니다.
- **잘못된 box:** 한 변 2px 미만 box 2개는 결함 patch에서 제외했습니다.
- **대표 이미지도 증강본:** 원래 train 출신 원본은 증강되지 않은 원본이 배포본에 없어, 대표 이미지(`copy == 0`)도 회전·노출 변화가 들어간 사본입니다.

## 7. A7 leakage 비교용 원래 split (`data/split_orig.csv`, `patches_orig.csv`)

배포본의 train/valid/test 폴더를 그대로 split으로 쓴 목록입니다. 만드는 법(이미지 불필요, 몇 초):

```
python -I src/orig_split.py --patches <patches_v2.csv> --out-patches patches_orig.csv
```

- `split_orig.csv`: `split_v2.csv`에서 `split`만 이미지가 배포된 폴더로 바꿈(train → train, valid → val, test → test). 그룹은 그대로.
- `patches_orig.csv`: `patches_v2.csv`의 `copy == 0` 행 15,870개에서 `split`만 같은 방식으로 바꿈. crop·라벨·`patch_id`·나머지 열은 patches_v2와 같습니다. 그래서 두 목록으로 돌린 결과 차이는 "어떤 이미지가 train/val/test에 들어갔나"에서만 나옵니다. sha256 `553ef5ec7005bba829a8e4c617d4b1bd1ad6df1a6ad2a81f583bca1021a8de5b`, 3,594,695 B. `split_orig.csv`를 넣어 `src/patches.py`로 새로 만든 목록과 crop·라벨·split이 전 행 같음을 확인했습니다.
- 사본(`copy` 1·2)은 주 실험과 같이 쓰지 않습니다.
- `src/eval.py`(C2)에 `--patches patches_orig.csv`로 그대로 들어갑니다.

| | train | val | test |
|---|---|---|---|
| 이미지 | 2,227 | 606 | 300 |
| train과 같은 그룹인 이미지 | — | 602 (영상 576 + 사진 세션 26) | 300 (영상 289 + 사진 세션 11) |
| 순수 patch | 5,790 | 1,800 | 872 |

클래스별 순수 patch (그룹 수):

| 클래스 | train | val | test |
|---|---|---|---|
| Corrosion | 923 (15) | 274 (13) | 179 (11) |
| Cracks | 433 (23) | 156 (16) | 82 (12) |
| Flakings | 637 (21) | 204 (17) | 78 (13) |
| Joints | 60 (11) | 8 (3) | 4 (2) |
| Missing-fastener | 141 (28) | 18 (6) | 5 (4) |
| Shelling | 992 (21) | 294 (20) | 148 (15) |
| Spalling | 525 (33) | 193 (26) | 76 (19) |
| Squats | 305 (30) | 96 (19) | 40 (17) |
| Wheel-burn | 493 (31) | 135 (22) | 81 (19) |
| normal | 1,281 (40) | 422 (30) | 179 (20) |

**해석할 때 주의:** 원래 split에서는 train 이미지가 전부 Roboflow 증강본이고 val·test는 증강 안 된 원본입니다. split_v2에서는 val·test에 원래 train 출신(증강본)과 원래 valid·test 출신(원본)이 섞여 있습니다. 그래서 원래 split과 split_v2의 점수 차이에는 leakage 말고 "학습·평가 이미지의 증강 여부 차이"도 들어갑니다. 보고서에서는 이 둘을 구분하지 못한다고 적습니다.
