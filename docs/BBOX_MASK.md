# bbox 가림 진단 (D5)

**질문:** 주석자가 친 box를 지워도 결함과 정상을 구분할 수 있는가? 구분된다면 box 밖(배경, 출처, 촬영 구도)에 라벨 단서가 남아 있다는 뜻이고, 모델이 그 지름길을 쓸 수 있습니다. 코드는 `src/bbox_mask.py`, 확인은 `python tests/test_bbox_mask.py`입니다.

## 1. 방법

| 항목 | 결정 | 근거 |
|---|---|---|
| 데이터 | `patches_v2.csv`의 `pure == 1`, `copy == 0`. train으로 학습, val로 평가. test는 쓰지 않음 | config `locked.filters`와 같은 조건. test는 C6에서 한 번만 |
| 결함 patch 가림 | `boxes_in_crop`의 box 전부를 ImageNet 평균색 `(124, 116, 104)`으로 채움(128px crop에서, 224 리사이즈 전) | 정규화 후 0 = occlusion(`src/xai.py`)과 같은 가림 값. 검은색은 검은 여백 단서와 섞임 |
| 정상 patch 가림 | 같은 split의 결함 patch 하나를 무작위로 골라 **그 box 배치를 그대로 빌려** 같은 크기·위치를 채움 | 회색 칸의 위치·크기만으로는 결함/정상을 알 수 없게 함 (역할 분담 D5, PATCHES.md 3절) |
| 분류기 | ImageNet ResNet-50(`IMAGENET1K_V1`, M2 가중치) 고정 특징 2048차원 → 표준화 → 로지스틱 회귀(`class_weight='balanced'`) | 실제 실험의 M2 probe와 같은 특징이라 "M2가 쓸 수 있는 단서"를 잼. 하이퍼파라미터 탐색 없음 |
| 지표 | val **balanced accuracy** = (결함 recall + 정상 recall) / 2. **우연 = 0.5** (클래스 수 불균형과 무관). 95% CI는 group_id 단위 bootstrap 2,000회 | val 그룹이 10개라 그룹 하나가 점수를 크게 좌우함(C2와 같은 단위) |
| 클래스별 | 분류기는 하나(전체 결함 vs 정상). 클래스 k 점수 = val의 k 결함 patch vs **k의 box 배치를 빌려 가린** val 정상 patch 전부 | 클래스마다 box 크기·위치가 달라서(예: Wheel-burn은 큼) 정상도 같은 클래스 배치로 가려야 비교가 공정 |
| 비교 기준 | 같은 절차를 **가리지 않고** 한 번 더 돌림 | 가렸을 때 0.5가 "분류기가 약해서"가 아님을 보여 줌 (가리지 않으면 높아야 함) |

**판정:** 가린 balanced accuracy의 CI가 0.5를 포함하면 통과(box 밖에 단서 없음). 0.5보다 확실히 높으면 그 클래스는 box 밖 단서가 있다는 뜻이라 D6 XAI 결과와 C7 출처 편중 분석에서 함께 봅니다.

## 2. 실행

```
python src/bbox_mask.py <데이터경로> <patches_v2.csv> --out d5_bbox_mask.json
```

forward 약 15,600회(train 11,550 + val 4,018). Colab T4에서 몇 분, CPU 8스레드에서 약 25분. 결과 JSON은 Drive `railguard/results/xai/`에 둡니다.

## 3. 결과

(실행 후 채움)

## 4. 한계

- 특징은 ImageNet ResNet-50 하나입니다. 다른 모델(DINO, CLIP)이 다른 단서를 쓸 수 있지만, D5는 데이터에 남은 단서를 보는 진단이라 한 모델로 충분하다고 봤습니다. 필요하면 D6에서 모델별로 같은 가림 입력을 넣어 확인합니다.
- box는 주석자 기준입니다. box 밖에 실제 결함이 있으면(정상 patch 오염 24%, PATCHES.md 6절) 그것도 "box 밖 단서"로 잡힙니다.
- 리사이즈는 bilinear입니다. B1 전처리 함수가 나오면 그것으로 바꿉니다.
