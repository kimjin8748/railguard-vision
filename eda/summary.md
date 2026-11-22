# 메인 데이터 EDA (2026-11-19)

대상: `rail defects detection.yolov8/rail defects detection.v18i.yolov8/` (Roboflow v18 export)
재현: `python -I eda/stats.py <데이터경로>`, `python -I eda/viz.py <데이터경로> eda`

## 1. 구조
- **`data.yaml` 없음** → 클래스 이름은 논문 Table 2와 대조해 확정 (아래 3절)
  - 논문: Mordia & Verma, "Multi-class rail defect detection using advanced artificial intelligence", *High-speed Railway* (2026), doi:10.1016/j.hspr.2026.03.002 (오픈 액세스)
  - 수집: 인도 North Western Railways(Jodhpur)에서 차량에 Galaxy S21 FE를 달고 찍은 영상 45개, 원본 1080×2400, 주석자 1명
- 해상도: 전부 640×640 (Roboflow 리사이즈, 회전·기울기 증강으로 검은 테두리 있음)
- 논문은 "영상 단위 split, 증강은 train에만, 80/12/8(6070/910/607)"이라고 쓰지만, **Mendeley 배포본은 그렇지 않다** (split 수도 다르고 영상이 모든 split에 걸쳐 있음, 2절). 논문의 Table 2 "pre-augmentation" 수치도 실제로는 증강된 train(×3)을 포함한 합계와 일치함

| split | 이미지 | 라벨 | 원본(증강 제거) |
|---|---|---|---|
| train | 6,781 | 6,691 | 2,227 (원본당 사본 3개) |
| valid | 606 | 616 | 606 |
| test | 310 | 310 | 300 |

- `(1)`이 붙은 파일 140개(이미지 110, 라벨 30)는 원본과 바이트 단위로 같은 중복 → 버린다. 배포본의 이미지-라벨 짝 불일치는 전부 이 중복본 때문이고, 원본에는 짝이 있다
- 빈 라벨 34개

## 2. ⚠️ 데이터 누수
- 이미지의 약 90%가 **동영상 프레임**(`<영상>_mp4-<프레임번호>`)이고, 영상은 36개뿐
- **36개 영상이 모두 train/valid/test에 걸쳐 있음** → 인접 프레임이 train과 test에 함께 들어가 있음
- 제공된 split을 그대로 쓰면 test 성능이 부풀려진다 → **영상 단위로 다시 split해야 함**

## 3. 클래스 분포 (train 기준, 증강 포함)
클래스 이름 = 논문 10종의 알파벳순. id별 bbox 합계(train+valid+test)가 논문 Table 2와 10개 모두 정확히 일치.

| id | 이름 | 합계 (논문) | train bbox | train 이미지 | bbox 면적 중앙값 | 샘플을 보고 판단 |
|---|---|---|---|---|---|---|
| 0 | Broken-rail | 138 | 138 | 75 | 5.6% | 파단 맞음. **train에만 있고** 촬영 출처가 다름 |
| 1 | Corrosion | 6,028 | 5,241 | 1,578 | 2.1% | 헤드 측면 녹 띠, 맞음 |
| 2 | Cracks | 4,855 | 4,199 | 1,781 | 0.26% | ⚠️ 균열이라기보다 아주 작은 점. 라벨 품질 의심 |
| 3 | Flakings | 4,737 | 4,190 | 1,590 | 0.68% | 헤드 위 작은 박리 |
| 4 | Joints | 396 | 363 | 288 | 1.8% | 이음매 틈, 맞음 |
| 5 | Missing-fastener | 510 | 480 | 357 | 2.1% | 클립이 빠지고 인서트만 남은 자리 |
| 6 | Shelling | 6,245 | 5,501 | 2,069 | 0.38% | 헤드 모서리의 작은 흠 |
| 7 | Spalling | 4,945 | 4,336 | 2,195 | 0.29% | 검은 점·긁힘 |
| 8 | Squats | 3,654 | 3,208 | 2,115 | 0.61% | 구분이 애매함 |
| 9 | Wheel-burn | 4,041 | 3,561 | 2,427 | 3.1% | 넓은 변색 패치, 맞음 |

```yaml
names: [Broken-rail, Corrosion, Cracks, Flakings, Joints, Missing-fastener, Shelling, Spalling, Squats, Wheel-burn]
```

- valid/test에서 클래스 4는 19/8장, 클래스 5는 15/7장뿐
- 이미지당 bbox가 6개 이상인 이미지가 30%로 결함이 빽빽함 → 정상 패치를 뽑을 자리가 적음
- 2·6·7 클래스 bbox는 640px 기준 약 32px 정사각형 수준

샘플: `eda/class_<k>.jpg` (윗줄: 빨강=해당 클래스, 노랑=다른 클래스 / 아랫줄: 가장 큰 bbox 확대)

## 4. 재분할 결과 (split_v1, 확정)
`python -I src/make_split.py <데이터경로>` → [data/split_v1.csv](../data/split_v1.csv) (열: image, label, split, group, source, classes; 경로는 데이터 루트 기준)

- 증강 사본 중 원본마다 1장, `(1)` 중복과 라벨 없는 이미지는 제외 → **3,133장 / 96그룹**
- 그룹: 영상 36개 = 영상 id, 휴대폰 사진 208장 = 30초 넘게 간격이 벌어지는 지점에서 끊은 촬영 세션(19개), 나머지 웹 이미지 41장 = 각자 1그룹
  - 처음엔 5분 기준으로 끊었더니 세션 하나가 Joints·Missing-fastener의 65%를 차지해서 30초로 줄임
- 그룹 단위 랜덤 탐색(2만 회)으로 클래스별 bbox 비율이 70/15/15에 가깝게 배정. 자체검증: 같은 그룹이 여러 split에 걸치지 않음, 원본 중복 없음

| | train | val | test |
|---|---|---|---|
| 그룹 | 68 | 15 | 13 |
| 이미지 | 2,315 (74%) | 350 (11%) | 468 (15%) |
| 0 Broken-rail | 34 | 3 | 9 |
| 1 Corrosion | 1,721 | 326 | 487 |
| 2 Cracks | 1,362 | 353 | 341 |
| 3 Flakings | 1,353 | 344 | 247 |
| 4 Joints | 122 | 17 | 15 |
| 5 Missing-fastener | 134 | 36 | 20 |
| 6 Shelling | 1,914 | 255 | 407 |
| 7 Spalling | 1,456 | 263 | 337 |
| 8 Squats | 1,114 | 148 | 254 |
| 9 Wheel-burn | 1,231 | 205 | 231 |
(숫자 = bbox 수 = 결함 패치 수)

남은 한계: 증강 사본만 있어서 회전·밝기 변형이 섞여 있음. 같은 장소를 다른 영상에서 다시 찍었을 가능성은 이름만으로 확인할 수 없음

## 5. 결정할 것 (제안)
1. ~~영상 단위로 재분할~~ → 완료 (4절)
2. **Broken-rail(0) 제외**: 수가 적고 train에만 있으며 도메인도 다름
3. **패치**: bbox 중심 + 문맥 여백으로 고정 크기(예: 96~128px)를 자른 뒤 224로 리사이즈. 정상 패치는 레일 헤드 위에서 bbox와 겹치지 않는 영역에서 뽑음
4. **라벨 1%**: 클래스 4·5는 1%면 1~3장밖에 안 됨 → 비율 대신 **클래스당 1/5/10/50-shot** + 100%로 실험
5. 표면결함 6종(Cracks·Flakings·Shelling·Spalling·Squats + 일부 Corrosion)은 크기가 작고 서로 비슷하며 주석자도 1명 → 세분류는 라벨 노이즈가 결과를 좌우할 수 있음. 대안: **(a) 10종 그대로 / (b) Surface-defect·Corrosion·Wheel-burn·Joints·Missing-fastener·Normal 6종으로 병합**. 1차 결과를 보고 결정
6. 발표 포인트: 논문은 영상 단위 split이라고 했지만 배포본은 프레임 누수가 있음 → 우리가 영상 단위로 다시 나눈 점이 실험 설계의 차별점
