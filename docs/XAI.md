# XAI (D 파트 결정 기록)

모든 모델의 근거를 **같은 방법·같은 설정**으로 잽니다. 공통 코드는 `src/xai.py`, 동작 확인은 `python tests/test_xai.py`입니다. patch 형식은 A의 `data/PATCHES.md`를 따릅니다(128px crop을 모델 입력 224로 리사이즈).

## 1. 결정 사항과 근거

| 항목 | 결정 | 근거 |
|---|---|---|
| **설명 대상 (D1)** | **정답 클래스**를 설명합니다. 예측이 틀린 patch도 정답 클래스의 지도를 잽니다 | 우리 질문은 "모델이 주석자가 결함으로 표시한 영역을 근거로 판단하는가"입니다. 예측 클래스를 설명하면 정확도가 낮은 모델(M1 등)에서 다른 클래스의 지도를 정답 박스와 비교하게 되어 모델 간 비교가 깨집니다 |
| 정량 지도 | **occlusion**을 모든 모델에 씁니다 | Grad-CAM은 CNN 전용이고, attention map은 클래스와 무관하며 linear probe 헤드를 반영하지 않습니다. 둘은 그림 자료로만 씁니다 (팀 문서 #5) |
| 점수 | 정답 클래스의 **log-odds** `z_정답 − logsumexp(나머지 logit)`가 가렸을 때 얼마나 떨어지는가 (`class_logodds`) | 확률 `p`의 log-odds는 `p`에 대해 단조 증가라서 "정답 확률이 얼마나 떨어지나"와 같은 순서이지만, 확신이 강한 모델에서 float32 `softmax`가 정확히 1.0이 되는 포화가 없습니다. 포화되면 어디를 가려도 점수가 그대로라 지도가 전부 0이 됩니다(11/26 성현 님 리뷰). pointing game은 지도의 **최댓값 위치만** 쓰므로 모델마다 log-odds 크기가 달라도 비교에 영향이 없습니다. 확률 곡선(deletion test)에는 `class_prob`를 씁니다 |
| 창·간격 | 32px 창, 8px 간격 (224 입력에서 25×25 = 625 위치) | 표면결함 box(한 변 30~50px, 224 기준 약 50~90px)를 창 1~3개가 덮는 크기입니다. 패치당 forward 626번 |
| 가림 값 | 정규화된 입력에서 **0** (= 각 모델 정규화 기준의 평균색) | 검은색(0 픽셀)으로 가리면 검은 여백·그림자와 비슷한 인공 단서가 생깁니다 |
| pointing game | `occupancy < 0.5`인 **결함** patch만. 지도 최댓값이 같은 클래스 box 중 하나라도 안에 있으면 hit. 클래스별 hit율 옆에 **우연 기준선(occupancy 평균)**과 **제외 개수**를 함께 보고. **평평한 지도**(최댓값 − 최솟값 ≤ 1e-6)는 최댓값이 없으므로 miss가 아니라 `FLAT`으로 따로 세고(`flat` 개수), `n`·`hit_rate`·`chance`에서 뺍니다. 최댓값은 8px 평탄 구간의 **중심**을 씁니다(`argmax`는 항상 왼쪽 위 모서리를 골라 최대 약 7px 치우침) | `data/PATCHES.md` 3절과 팀 문서 #3. box가 patch를 많이 덮으면 아무 데나 찍어도 hit라 정량 평가에서 뺍니다. 정상 patch는 box가 없어 제외합니다 |
| faithfulness (deletion test) | 지도가 높은 픽셀부터 가리며(평균색, 0.01~1.0 비율 10단계) `class_prob` 곡선을 그리고, **무작위 순서**(5회 평균)와 곡선 아래 넓이(AUC)를 비교. `gap = auc_random − auc_heat` | `gap > 0`이면 지도가 무작위보다 빨리 점수를 떨어뜨림(faithful), ≈ 0이면 무작위와 같음(평평한 지도는 구성상 0), < 0이면 엉뚱한 픽셀을 가리킴. 확률 곡선이라 `class_prob`를 씁니다(`class_logodds`는 단위가 달라 곡선을 읽기 어려움). 같은 평균색 가림을 써서 pointing game·bbox 가림과 조건이 같습니다 |
| deletion 비교 기준 (11/30 진단) | 한 가지 기준선에 의존하지 않고 **세 가지를 함께** 보고: ① `gap`(무작위 픽셀 대비), ② `gap_cell`(무작위 8px 칸 대비, 지도도 8px 칸으로 지움), ③ `lerf_minus_morf`(덜 중요한 곳부터 지운 곡선 − 중요한 곳부터 지운 곡선) | 흩어진 평균색 점은 한 덩어리를 지우는 것보다 CNN을 훨씬 빨리 망가뜨려서 ①은 표본에 따라 부호가 바뀝니다(M2 seed 0: 640개 −0.03, 91개 표본 +0.02). ③은 모양이 같은 두 순서끼리라 기준선이 필요 없고, ②는 모양을 맞춘 무작위 기준선입니다. M2 seed 0 91 patch: ③ +0.27(97% patch에서 양수), ② +0.01(0 근처) → 지도는 방향은 맞지만 같은 크기의 무작위 칸 삭제보다 낫다고는 말할 수 없음 |

## 2. 사용법

각 파트는 **입력(정규화된 224 이미지) → logit**을 내는 모델을 넘기면 됩니다. linear probe라면 backbone과 head를 묶은 모델입니다.

클래스 번호는 `configs/_base.yaml`의 `locked.classes` 순서(0 normal, 1 Corrosion … 9 Wheel-burn)를 씁니다. 결함 1~9는 `boxes_in_crop`의 원 데이터셋 id와 같아서 변환이 필요 없습니다. `boxes_in_crop`의 id 0은 Broken-rail(제외 클래스)이지만, pointing game은 결함 patch의 클래스(1~9)와 같은 id의 box만 보므로 id 0 box는 결과에 영향이 없습니다.

```python
import sys, yaml; sys.path.insert(0, 'src')
from xai import parse_boxes, scale_boxes, class_logodds, class_prob, occlusion_map, pointing_hit, pointing_game, deletion_test
CLASSES = yaml.safe_load(open('configs/_base.yaml', encoding='utf-8'))['locked']['classes']

SPLIT = 'val'                                     # 개발은 val. 'test'는 C6에서 한 번만 (C2 eval.py의 --allow-test)
patches = patches[(patches.pure == 1) & (patches['copy'] == 0) & (patches.split == SPLIT)]   # patches: patches_v2.csv

results = []
for row, x in patches_and_inputs(patches):        # row: patches 한 행, x: (3, 224, 224) 정규화된 입력
    if row.label == 'normal' or float(row.occupancy) >= 0.5:
        results.append((row.label, float(row.occupancy), None)); continue   # 제외 개수만 셈
    cls = CLASSES.index(row.label)                # 모델 출력 index = boxes_in_crop의 클래스 id
    heat = occlusion_map(class_logodds(model, cls), x)                     # (224, 224), 포화 안 됨
    boxes = scale_boxes(parse_boxes(row.boxes_in_crop), int(row.crop_size), 224)
    results.append((row.label, float(row.occupancy), pointing_hit(heat, boxes, cls)))
print(pointing_game(results))   # {label: {n, hits, hit_rate, chance, excluded, flat}}

# faithfulness: 같은 heat에 deletion test (patch 하나)
r = deletion_test(class_prob(model, cls), x, heat)   # {fractions, heat_curve, random_curve, auc_heat, auc_random, gap, lerf_minus_morf, gap_cell, ...}
```

**`copy`는 반드시 `patches['copy']`로 쓰세요.** `patches.copy`는 열이 아니라 DataFrame의 `copy` 메서드라서 `(patches.copy == 0)`은 오류 없이 항상 거짓이 되고 0행이 남습니다. `query()`를 쓸 때는 `engine="python"`을 붙입니다(B1 공지, `src/data.py`의 `split_rows`).

`model.eval()` 상태로, GPU에서는 `x`를 GPU에 올려서 넘깁니다. 한 번에 64개씩 묶어 forward하므로 메모리가 부족하면 `batch_size`를 줄입니다.

## 3. 검증 기록

| 확인 | 방법 | 결과 |
|---|---|---|
| 계산 | `python tests/test_xai.py` (합성 모델: 특정 영역만 보는 점수 함수) | 통과 (8개). 625개 창, 지도 최댓값이 그 영역 안, 영역 밖은 0, pointing game 집계 |
| 포화 (D6 사전 수정) | 합성 모델: 정답 logit이 나머지보다 37 이상 커서 float32 softmax가 정확히 1.0 | `class_prob` 지도는 완전히 평평 → `FLAT`으로 집계(miss 아님). `class_logodds` 지도는 영역에서 최대가 되어 hit. 정상 patch(`None`)가 `flat`으로 세어지지 않는 것, log-odds = log(p/(1−p)), 평탄 구간 중심 선택도 테스트 |
| 실제 patch (D2 완료 기준) | `python tests/smoke_xai_resnet.py <repo> <데이터경로> patches_v2.csv out.png` — ImageNet ResNet-50, test 순수 결함 patch 6장(클래스별 1장) | 끝까지 동작. 지도는 매끄럽고 비어 있지 않음. ImageNet 헤드라 ImageNet top-1 클래스를 설명했으므로 hit율은 의미 없음 |
| 속도 | 같은 실행, CPU 8스레드 | **patch당 약 57초** → 정량 평가는 Colab GPU에서 돌립니다. GPU 시간은 첫 실행 때 기록합니다 |
| 속도 (GPU) | `src/xai_run.py`, Colab T4, fp16 autocast, ResNet 계열 M2 | **patch당 약 0.93초** (occlusion 625 + deletion 약 60 forward). val 결함 640개 약 10분 |
| 실제 모델 점검 (D6 첫 실행) | M2 fine-tune seed 0 `lr0.0001`(임시)의 val 1,037행 accuracy·macro-F1을 `load_run` 모델로 다시 계산해 `result.json`과 비교 | 두 값 모두 소수점 4자리까지 일치(0.6962 / 0.6504). `load_run`·`load_patch`·클래스 순서가 학습과 같다는 뜻 |

`patches_v2.csv`는 A의 `src/patches.py`로 다시 만들어 sha256이 `data/PATCHES.md`의 동결본과 같은 것을 확인한 뒤 썼습니다.

## 4. 남은 작업

- deletion test(`deletion_test`)는 구현을 마쳤고 합성 모델로 확인했습니다(지도가 맞으면 gap > 0.3, 반대 지도는 < −0.1, 평평한 지도는 ≈ 0). 실제 모델 결과는 체크포인트로 처음 돌릴 때 기록합니다. bbox 가림(D5)은 `src/bbox_mask.py`로 완료했습니다(`docs/BBOX_MASK.md`).
- 포화 수정 후에도 `flat` 개수가 큰 모델이 있으면 결과표에 함께 적습니다. 실제 모델에서 `flat`이 얼마나 나오는지는 체크포인트가 나온 뒤 처음 실행 때 기록합니다.
- 클래스 순서와 정규화 값은 config(S2)에 잠겼습니다. D6에 필요하다고 요청한 두 가지는 B1 PR #16(`b1-train`)에 들어 있습니다(merge 전): `from src.train import load_run` → `model, cfg = load_run(run_dir)`(eval 모드, backbone + head, 최고 val 가중치), `from src.data import load_patch` → `load_patch(row, cfg)`(학습과 같은 전처리, 128→224는 **bicubic, antialias 없음**, `locked.data.resize`). XAI 입력은 `augment=False`로 만듭니다. 이 문서의 `xai.py`는 B1을 import하지 않으므로 #16과 따로 merge할 수 있습니다.
- XAI 라이브러리(grad-cam, captum)는 쓰지 않습니다. occlusion은 이 파일로 충분하고, Grad-CAM·attention 그림(D9)은 그림용이라 hook 몇 줄로 직접 만듭니다.

## 5. 실행 (`src/xai_run.py`, run 폴더 하나 → pointing game + deletion test)

```
python -m src.xai_run --run_dir <railguard>/runs/M2/finetune/all/seed0/lr0.0001 --split val --tag <tag>
```

- 먼저 점검 관문: val 전체 accuracy·macro-F1을 다시 계산해 `result.json`과 0.01 넘게 다르면 멈춥니다. 이 관문이 통과해야 지도를 만듭니다.
- 대상은 결함 patch(`label != normal`, `copy == 0`, `occupancy < 0.5`)이고, 지도는 `class_logodds`, deletion test는 `class_prob`를 씁니다. patch마다 CSV에 바로 덧붙이므로 Colab이 끊겨도 같은 명령으로 이어 갑니다.
- 결과는 `<railguard>/results/xai/<model>-<mode>-<budget>-seed<n>-lr<lr>-<split>-<tag>.csv`와 `_summary.json`입니다. `--per_class 2`로 작게 먼저 돌려 볼 수 있습니다.
- test는 팀 규칙(C6에서 한 번만)상 `--allow_test`가 있어야 돌아갑니다. 점검 관문은 test를 돌릴 때도 val로 하고, 같은 run의 test summary가 이미 있으면 거부합니다(`--tag`가 달라도).

### M2 fine-tune all, `selection.json`의 chosen_runs(lr 1e-4, seed 0·1·2), val (11/30)

```
python -m src.xai_run --run_dir <railguard>/runs/M2/finetune/all/seed{0,1,2}/lr0.0001 --split val --tag chosen
```

결함 640 patch씩, 지도가 평평한 경우(`flat`) 0개, 점검 관문 3개 모두 통과. 값은 seed 평균±표준편차(seed 0 / 1 / 2).

| 지표 | seed 0 / 1 / 2 | 평균±표준편차 | 해석 |
|---|---|---|---|
| pointing game hit율 | 0.606 / 0.678 / 0.702 | **0.662±0.041** (우연 기준선 0.211) | 우연의 3배 |
| `gap` (무작위 픽셀 대비) | −0.027 / −0.108 / −0.046 | −0.060±0.035 | 기준선이 부적절(11/30 진단), 결과표 지표로 쓰지 않음 |
| `gap_cell` (무작위 8px 칸 대비) | −0.003 / 0.084 / 0.057 | 0.046±0.036 | 0 근처, 양수인 patch 비율 0.53±0.07 → 같은 크기 무작위 삭제보다 낫다고 말할 수 없음 |
| `lerf_minus_morf` | 0.295 / 0.271 / 0.341 | **0.302±0.029** | 양수인 patch 비율 0.943±0.008 → 지도가 중요도 방향은 맞음 |

클래스별 hit율(seed 평균±표준편차): Flakings 0.908±0.007, Corrosion 0.864±0.037, Wheel-burn 0.713±0.172(n=29), Spalling 0.616±0.088, Cracks 0.532±0.090, Shelling 0.517±0.042, Squats 0.434±0.079, Joints 0.667±0.236(n=6), Missing-fastener n=1(해석하지 않음). `lerf_minus_morf`는 Squats(0.136)·Wheel-burn(0.078)에서 특히 작습니다.

읽는 법: 모델은 결함 위치를 우연보다 훨씬 잘 가리키고(pointing), 지도의 높고 낮음은 중요도와 같은 방향입니다(LeRF−MoRF). 그러나 같은 크기의 무작위 칸을 지운 것과 비교하면 차이가 작아서(gap_cell) "지도가 무작위 삭제보다 정확히 중요한 곳을 짚는다"고까지는 말할 수 없습니다. 클래스 수가 적은 칸(Missing-fastener, Joints)과 seed 간 차이가 큰 칸(Wheel-burn)은 해석에서 제외합니다. M2 fine-tune 하나의 결과입니다. 아래에서 M1·M2 probe와 비교하고, M3·M4·M5에도 같은 명령으로 돌려 이어 붙입니다.

### 모델 비교 (12/1, `selection.json`의 chosen_runs, seed 0·1·2, val 결함 640 patch, seed 평균±표준편차)

| 모델 | val macro-F1(전체) | pointing hit율 | `gap_cell` | `lerf_minus_morf` | LeRF>MoRF인 patch 비율 |
|---|---|---|---|---|---|
| M1 scratch (SmallCNN, lr 3e-4) | 0.493±0.017 | 0.562±0.032 | −0.034±0.027 | 0.185±0.025 | 0.944±0.025 |
| M2 probe (ResNet, lr 1e-2) | 0.523±0.007 | 0.468±0.006 | 0.009±0.013 | 0.167±0.008 | 0.930±0.005 |
| M2 fine-tune (ResNet, lr 1e-4) | 0.654±0.012 | 0.662±0.041 | 0.046±0.036 | 0.302±0.029 | 0.943±0.008 |
| M3b probe (SimCLR ResNet-50, lr 3e-3) | 0.500±0.009 | 0.361±0.006 | −0.021±0.007 | 0.107±0.007 | 0.939±0.005 |
| M4 probe (DINO ViT-S/16, lr 1e-3) | 0.553±0.016 | 0.504±0.011 | 0.008±0.020 | 0.382±0.002 | 0.969±0.004 |
| M4 fine-tune (DINO ViT-S/16, lr 1e-5) | 0.664±0.008 | **0.755±0.033** | 0.040±0.043 | 0.368±0.010 | 0.955±0.010 |
| M5 probe (CLIP ViT-B/16, lr 1e-2) | 0.492±0.004 | 0.458±0.006 | 0.082±0.004 | 0.148±0.003 | 0.904±0.004 |
| M3b fine-tune (SimCLR ResNet-50, lr 3e-5) | 0.651±0.016 | 0.628±0.028 | −0.032±0.017 | 0.222±0.017 | 0.948±0.032 |
| M3a fine-tune (SimCLR ResNet-50, lr 3e-4) | 0.501±0.030 | 0.539±0.028 | −0.028±0.006 | 0.193±0.042 | 0.931±0.014 |

위 세 모델(M1·M2) 설명은 12/1 결과이고, M3b·M4·M5 네 행은 12/2에 추가했습니다(같은 val 결함 640 patch, seed 0·1·2, 점검 관문 12개 run 모두 통과, 지도가 평평한 경우 0개, 우연 기준선 0.211). 구현·점검은 M1·M2와 같은 `src/xai_run.py`이고, 이 네 모델에도 `load_run`이 그대로 작동했습니다.

### M3b·M4·M5 추가 결과 (12/2)

- **M4 fine-tune(DINO)이 hit율 0.755±0.033으로 가장 높습니다.** F1(0.664)도 가장 높고, M2 fine-tune(0.662)보다 위치 정확도가 높습니다. M4 fine-tune의 lr 1e-5는 후보 중 가장 작은 값이라 선택이 후보 끝값에 걸려 있습니다(결과표 주석 필요).
- **M3b probe(SimCLR)는 hit율 0.361±0.006으로 가장 낮습니다.** 우연(0.211)보다는 높지만, F1이 비슷한 M2 probe(0.523 → hit 0.468)보다 낮습니다. 레일 이미지로 직접 SSL한 표현은 이 probe에서 위치 단서를 가장 덜 씁니다. `gap_cell`도 −0.021±0.007로 0 아래입니다.
- **M4 probe(0.504)와 M5 probe(0.458)는 M2 probe(0.468)와 비슷한 구간**입니다. M5 probe는 `gap_cell` 0.082±0.004로 이 중 유일하게 0과 뚜렷이 다르지만, 값 자체는 작습니다.
- **`gap_cell`은 M3b·M4 probe에서 0과 구분되지 않고** M4 fine-tune(0.040±0.043)도 seed 간 차이가 커서, 앞 절과 같이 "같은 크기의 무작위 칸보다 정확히 짚는다"고는 말하지 않습니다. `lerf_minus_morf`는 M4 probe·fine-tune(0.38·0.37)이 가장 크고 M3b(0.107)가 가장 작습니다.
- **클래스별 hit율**(seed 평균, 괄호는 우연 기준선): Spalling(n 171, 0.130) M3b 0.271 / M4 probe 0.682 / M4 ft 0.856 / M5 0.649. Cracks(n 79, 0.118) 0.118 / 0.312 / 0.688 / 0.127. Corrosion(n 71, 0.368) 0.484 / 0.277 / 0.728 / 0.563. Shelling(n 120, 0.163) 0.106 / 0.392 / 0.717 / 0.239. Flakings(n 120, 0.322) 0.811 / 0.761 / 0.875 / 0.767. Squats(n 43, 0.193) 0.233 / 0.271 / 0.357 / 0.078. Wheel-burn(n 29, 0.312) 0.575 / 0.264 / 0.690 / 0.218.
  - probe류는 Cracks에서 우연 수준(M3b 0.118, M5 0.127, 우연 0.118)이고, M3b·M5는 Shelling·Squats·Wheel-burn 일부에서 우연 아래입니다. M4 fine-tune만 Cracks 0.688로 높습니다.
  - Joints(n 6)·Missing-fastener(n 1)는 해석하지 않습니다.
- 정확도와 위치 정확도는 이번에도 같이 움직이지 않습니다. M3b는 F1이 M1과 비슷한데(0.50 vs 0.49) hit율은 더 낮습니다(0.36 vs 0.56). 반대로 fine-tune 두 모델은 F1과 hit율이 모두 높습니다.
- 한계는 앞 절과 같습니다(seed 3개, val, 일부 클래스 n 작음). 지도 하나(occlusion, window 32·stride 8)에 대한 결과이고, ViT의 attention map이나 Grad-CAM 그림과는 별개입니다.

우연 기준선(hit율)은 세 모델 모두 0.211입니다. 점검 관문은 6개 run 모두 통과했고, 지도가 평평한 경우는 0개입니다.

- **세 모델 모두 결함 위치를 우연(0.211)보다 잘 가리킵니다.** 다만 정확도(val F1)와 위치 정확도(hit율)는 같이 움직이지 않습니다. M1과 M2 probe는 F1이 비슷한데(0.49 vs 0.52) M1의 hit율이 더 높습니다(0.56 vs 0.47). 사전학습 특징을 얼려 두고 마지막 층만 학습한 probe는 위치 단서를 덜 씁니다.
- **fine-tune이 가장 낫습니다**(F1 0.65, hit율 0.66, `lerf_minus_morf` 0.30). 지도의 순서가 중요도와 같은 방향(LeRF>MoRF)인 patch 비율은 세 모델이 거의 같고(0.93~0.94), 크기(`lerf_minus_morf`)가 다릅니다.
- **`gap_cell`은 세 모델 모두 0 근처**여서 "같은 크기의 무작위 칸 삭제보다 정확히 중요한 곳을 짚는다"고는 어느 모델에도 말할 수 없습니다.
- 클래스별로 보면 M1은 Shelling hit율이 0.100±0.018로 우연(0.163)보다 낮고, M2 probe는 Squats가 0.209±0.000으로 우연(0.193)과 같습니다. Flakings는 세 모델 모두 0.78 이상으로 높습니다.
- **주의**: seed 3개, val, 클래스별 patch 수가 적은 칸(Missing-fastener n=1, Joints n=6)은 해석하지 않습니다. M1은 일부 run이 30 epoch 상한 근처에서 best가 나와서 덜 학습됐을 수 있습니다(A 보고). 따라서 "M1이 약하다"가 아니라 "이 학습 설정의 M1"로 읽습니다.
- **정밀도 확인(태호님 리뷰 요청)**: 지도 계산을 fp16과 fp32로 각각 돌려 25개 patch를 비교했을 때 hit가 모두 같았습니다(hit율 0.56 = 0.56, `lerf_minus_morf` 평균 차 0.003). fp32는 patch당 2.04초로 fp16(1.09초)의 약 1.9배 느려서 기본은 fp16이고, `--map_precision fp32`로 바꿀 수 있습니다. 표본이 25개라 더 작은 차이는 보지 못했습니다.

### M3b·M3a fine-tune 추가 결과 (12/2, 5080 큐에서 실행)

같은 val 결함 640 patch, seed 0·1·2, 점검 관문 6개 run 모두 통과, 지도가 평평한 경우 0개. 두 모델 모두 `load_run`이 그대로 작동했습니다.

- **M3b fine-tune(SimCLR, lr 3e-5)은 F1(0.651)과 hit율(0.628±0.028)이 M2 fine-tune(0.654, 0.662±0.041)과 같은 수준**입니다. 같은 ResNet-50에서 레일 SSL 사전학습이 위치 정확도를 바꿨다는 증거는 없습니다. 같은 SimCLR 표현의 probe(hit 0.361)보다는 크게 올라, fine-tune이 위치 단서를 만든다는 쪽입니다.
- **M3a fine-tune(lr 3e-4)은 F1 0.501±0.030, hit율 0.539±0.028**로 낮지만 우연(0.211)보다는 높습니다. 정확도가 낮은 모델이라 위치 정확도 차이는 사전학습의 효과보다 분류 성능 차이와 먼저 연결해서 읽습니다.
- **`gap_cell`은 두 모델 모두 0 아래(−0.032, −0.028)**라 "같은 크기의 무작위 칸보다 정확히 짚는다"고 말하지 않습니다. `lerf_minus_morf`(0.222, 0.193)는 M2 fine-tune(0.302)보다 작습니다.
- **클래스별 hit율**(M3b ft / M3a ft, 괄호는 우연): Spalling(171, 0.130) 0.637 / 0.604. Cracks(79, 0.118) 0.511 / 0.367. Corrosion(71, 0.368) 0.765 / 0.634. Shelling(120, 0.163) 0.422 / 0.242. Flakings(120, 0.322) 0.908 / 0.897. Squats(43, 0.193) 0.333 / 0.248. Wheel-burn(29, 0.312) 0.690 / 0.667. M3a ft의 Shelling·Squats는 우연에 가깝습니다. Joints(n 6)·Missing-fastener(n 1)는 해석하지 않습니다.
- **후보 끝값 주의**: M3b fine-tune의 lr 3e-5는 후보(3e-5/1e-4/3e-4) 중 **가장 작은 값**입니다(lr 선택 지표 val, Joints 제외 9클래스, 위 표의 10클래스 F1과 다름: 0.639/0.617/0.609, 이웃과 차이 0.022 ≈ sd 0.010의 2배). M3a fine-tune의 lr 3e-4는 **가장 큰 값**입니다(같은 지표, 0.439/0.520/0.536, 이웃과 차이 0.015 < sd 0.036). M4 fine-tune의 lr 1e-5도 가장 작은 값입니다. 결과표에 모두 주석으로 남깁니다.

## D9 Grad-CAM·attention 그림 (`src/xai_figs.py`, 12/3)

```
python -m src.xai_figs --run_dirs <M1> <M2> <M3b> <M4> <M5> --per_class 2 --tag chosen
```

- 대상: M1 scratch, M2·M3b·M4 fine-tune, M5 probe의 seed 0 chosen run. val 결함 patch를 클래스당 최대 2개(seed 고정) 뽑아 모두 같은 patch를 씁니다. 결과는 Drive `results/xai_figs/`.
- 점검: 그림의 occlusion hit 판정은 D6 CSV와 5개 모델 모두 17/17 일치했습니다.
- 그림에는 정답 클래스 box만 그립니다.
- 캡션에 적을 것: Grad-CAM·attention은 그림용이고 정량 지표는 occlusion입니다. attention은 클래스와 무관하며 probe 헤드를 반영하지 않습니다. Grad-CAM과 attention은 서로 다른 방법이라 열끼리 직접 비교하지 않고, 모델 간 비교는 occlusion 열로 합니다.
- M5(CLIP) attention은 흩어진 점으로 나타나고 box 밖인 경우가 많이 보였습니다. 원인은 확인하지 않았으므로 hit/miss를 해석하지 않습니다.
- Joints·Missing-fastener는 표본이 매우 적어 해석하지 않습니다.
