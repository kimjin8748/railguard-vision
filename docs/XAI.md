# XAI (D 파트 결정 기록)

모든 모델의 근거를 **같은 방법·같은 설정**으로 잽니다. 공통 코드는 `src/xai.py`, 동작 확인은 `python tests/test_xai.py`입니다. patch 형식은 A의 `data/PATCHES.md`를 따릅니다(128px crop을 모델 입력 224로 리사이즈).

## 1. 결정 사항과 근거

| 항목 | 결정 | 근거 |
|---|---|---|
| **설명 대상 (D1)** | **정답 클래스**를 설명합니다. 예측이 틀린 patch도 정답 클래스의 지도를 잽니다 | 우리 질문은 "모델이 주석자가 결함으로 표시한 영역을 근거로 판단하는가"입니다. 예측 클래스를 설명하면 정확도가 낮은 모델(M1 등)에서 다른 클래스의 지도를 정답 박스와 비교하게 되어 모델 간 비교가 깨집니다 |
| 정량 지도 | **occlusion**을 모든 모델에 씁니다 | Grad-CAM은 CNN 전용이고, attention map은 클래스와 무관하며 linear probe 헤드를 반영하지 않습니다. 둘은 그림 자료로만 씁니다 (팀 문서 #5) |
| 점수 | 정답 클래스의 **softmax 확률**이 가렸을 때 얼마나 떨어지는가 | logit은 모델마다 크기가 달라 비교하기 어렵습니다. 패치 라벨은 단일 라벨(A안)이라 softmax가 맞습니다 |
| 창·간격 | 32px 창, 8px 간격 (224 입력에서 25×25 = 625 위치) | 표면결함 box(한 변 30~50px, 224 기준 약 50~90px)를 창 1~3개가 덮는 크기입니다. 패치당 forward 626번 |
| 가림 값 | 정규화된 입력에서 **0** (= 각 모델 정규화 기준의 평균색) | 검은색(0 픽셀)으로 가리면 검은 여백·그림자와 비슷한 인공 단서가 생깁니다 |
| pointing game | `occupancy < 0.5`인 **결함** patch만. 지도 최댓값이 같은 클래스 box 중 하나라도 안에 있으면 hit. 클래스별 hit율 옆에 **우연 기준선(occupancy 평균)**과 **제외 개수**를 함께 보고 | `data/PATCHES.md` 3절과 팀 문서 #3. box가 patch를 많이 덮으면 아무 데나 찍어도 hit라 정량 평가에서 뺍니다. 정상 patch는 box가 없어 제외합니다 |

## 2. 사용법

각 파트는 **입력(정규화된 224 이미지) → logit**을 내는 모델을 넘기면 됩니다. linear probe라면 backbone과 head를 묶은 모델입니다.

클래스 번호는 `configs/_base.yaml`의 `locked.classes` 순서(0 normal, 1 Corrosion … 9 Wheel-burn)를 씁니다. 결함 1~9는 `boxes_in_crop`의 원 데이터셋 id와 같아서 변환이 필요 없습니다. `boxes_in_crop`의 id 0은 Broken-rail(제외 클래스)이지만, pointing game은 결함 patch의 클래스(1~9)와 같은 id의 box만 보므로 id 0 box는 결과에 영향이 없습니다.

```python
import sys, yaml; sys.path.insert(0, 'src')
from xai import parse_boxes, scale_boxes, class_prob, occlusion_map, pointing_hit, pointing_game
CLASSES = yaml.safe_load(open('configs/_base.yaml', encoding='utf-8'))['locked']['classes']

results = []
for row, x in patches_and_inputs:                 # row: patches_v2.csv 한 행, x: (3, 224, 224) 정규화된 입력
    if row.label == 'normal' or float(row.occupancy) >= 0.5:
        results.append((row.label, float(row.occupancy), None)); continue   # 제외 개수만 셈
    cls = CLASSES.index(row.label)                # 모델 출력 index = boxes_in_crop의 클래스 id
    heat = occlusion_map(class_prob(model, cls), x)                        # (224, 224)
    boxes = scale_boxes(parse_boxes(row.boxes_in_crop), int(row.crop_size), 224)
    results.append((row.label, float(row.occupancy), pointing_hit(heat, boxes, cls)))
print(pointing_game(results))   # {label: {n, hits, hit_rate, chance, excluded}}
```

`model.eval()` 상태로, GPU에서는 `x`를 GPU에 올려서 넘깁니다. 한 번에 64개씩 묶어 forward하므로 메모리가 부족하면 `batch_size`를 줄입니다.

## 3. 검증 기록

| 확인 | 방법 | 결과 |
|---|---|---|
| 계산 | `python tests/test_xai.py` (합성 모델: 특정 영역만 보는 점수 함수) | 통과. 625개 창, 지도 최댓값이 그 영역 안, 영역 밖은 0, pointing game 집계 |
| 실제 patch (D2 완료 기준) | `python tests/smoke_xai_resnet.py <repo> <데이터경로> patches_v2.csv out.png` — ImageNet ResNet-50, test 순수 결함 patch 6장(클래스별 1장) | 끝까지 동작. 지도는 매끄럽고 비어 있지 않음. ImageNet 헤드라 ImageNet top-1 클래스를 설명했으므로 hit율은 의미 없음 |
| 속도 | 같은 실행, CPU 8스레드 | **patch당 약 57초** → 정량 평가는 Colab GPU에서 돌립니다. GPU 시간은 첫 실행 때 기록합니다 |

`patches_v2.csv`는 A의 `src/patches.py`로 다시 만들어 sha256이 `data/PATCHES.md`의 동결본과 같은 것을 확인한 뒤 썼습니다.

## 4. 남은 작업

- deletion test(D6)와 bbox 가림(D5)은 같은 `parse_boxes`·`scale_boxes`를 써서 추가합니다.
- 클래스 순서와 정규화 값은 config(S2)에 잠겼습니다. D6을 돌리려면 B1에서 두 가지가 더 필요합니다: (1) run 폴더에서 **이미지 → logit 모델**(backbone + probe head)을 다시 만드는 함수, (2) 학습 때와 같은 **patch 전처리 함수**(128px crop → 224 리사이즈 보간법 + 정규화). 지도와 학습 입력이 같은 전처리를 거쳐야 합니다.
- XAI 라이브러리(grad-cam, captum)는 쓰지 않습니다. occlusion은 이 파일로 충분하고, Grad-CAM·attention 그림(D9)은 그림용이라 hook 몇 줄로 직접 만듭니다.
