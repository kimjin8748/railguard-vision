# RailGuard Vision

라벨이 적은 철도 레일 결함 이미지에서 SSL·CLIP 사전학습 표현이 얼마나 효과적인지, 그리고 모델이 주석자가 표시한 결함 영역을 근거로 판단하는지(XAI)를 검증하는 심층신경망개론(SWE-3052) Final Project입니다.

계획·결정 사항·회의 안건은 [계획서-EDA 통합본](https://claude.ai/artifact/3McmF1EBrq4LaeLS69ncWt) 한 곳에서 관리합니다.

## 폴더 구조

```
├── data/split_v2.csv    # 현재 고정 split (모든 모델 공유, 수정 금지; split_v1.csv는 기록용)
├── data/dup_videos.csv  # split_v2에서 합친 중복 영상 목록과 근거
├── data/fewshot_v2.csv  # few-shot 고정 목록 (seed 0~9 × k 1/5/10/50), 모든 모델 공유
├── data/PATCHES.md      # patch 목록 규칙·열 정의·필터 방법 (patches_v1.csv는 Drive)
├── src/                 # 공통 코드 (make_split.py, patches.py, fewshot.py, 이후 eval.py · xai.py)
├── notebooks/           # 파트별 노트북 (A_baseline.ipynb, B_ssl.ipynb, ...)
├── eda/                 # 데이터 분석 스크립트와 결과 (summary.md)
└── results/             # 실험 결과 CSV
```

`notebooks/`와 `results/`는 첫 파일을 넣을 때 만듭니다.

## 시작하기

1. 레포를 clone하고 의존성을 설치합니다.
   ```
   pip install -r requirements.txt
   ```
2. 데이터를 받습니다. [Mendeley](https://data.mendeley.com/datasets/88sh5y3tmj/2)에서 `rail defects detection.yolov8.zip`(458 MB)을 받아 **레포 바깥**(예: 레포의 상위 폴더)에 압축을 풉니다. 모든 스크립트는 아래 데이터 루트를 인자로 받습니다. 레포 안에 풀어도 `.gitignore`가 제외합니다.
   ```
   <데이터경로> = rail defects detection.yolov8/rail defects detection.v18i.yolov8   # 안에 train, valid, test
   ```
3. split을 재현해 봅니다. 결과가 커밋된 `data/split_v2.csv`와 같아야 합니다(`git diff`가 비어 있어야 함). 출력 경로와 옵션을 빼면 이전 `split_v1.csv`가 그대로 재현됩니다.
   ```
   python -I src/make_split.py "../rail defects detection.yolov8/rail defects detection.v18i.yolov8" data/split_v2.csv --merge data/dup_videos.csv --min-groups 3
   ```

EDA 스크립트도 같은 데이터 경로를 인자로 받습니다.

```
python -I eda/stats.py <데이터경로>                        # 클래스·split 통계
python -I eda/viz.py <데이터경로> eda                      # 클래스별 샘플 이미지
python -I eda/verify_review.py <데이터경로> data/split_v1.csv  # 출처 구성·클래스 혼재율
```

### Colab

데이터와 가중치는 Google Drive 공유 폴더 `railguard/`(`data/`, `patches/`, `checkpoints/`)에 두고, 코드는 레포에서 받습니다. 공유받은 폴더는 각자 "내 드라이브에 바로가기 추가"를 해야 `MyDrive` 경로로 보입니다. Drive에서 작은 파일을 하나씩 읽으면 느리므로 ZIP을 Colab 로컬로 풀어서 씁니다.

```python
from google.colab import drive
drive.mount('/content/drive')
!git clone https://github.com/<계정>/railguard-vision.git
%cd railguard-vision
!unzip -q "/content/drive/MyDrive/railguard/data/rail defects detection.yolov8.zip" -d /content/data
DATA = '/content/data/rail defects detection.v18i.yolov8'   # 압축 해제 후 실제 경로 확인
```

## split_v2 (현재)

split_v1에서 **이름만 다른 같은 영상**(WhatsApp 재공유, 프레임 번호까지 일치) 12쌍이 발견되어, 이들을 한 그룹으로 합치고 다시 나눈 것이 `data/split_v2.csv`입니다(84그룹: train 57 / val 13 / test 14, 이미지 2,147 / 398 / 588). split_v1에서는 test의 29%, val의 24%가 train에 같은 영상이 있는 이미지였습니다. 합친 쌍과 근거는 `data/dup_videos.csv`, patch 규칙은 `data/PATCHES.md`에 있습니다.

```
python -I src/make_split.py <데이터경로> data/split_v2.csv --merge data/dup_videos.csv --min-groups 3
```

## split_v1 (이전, 기록용)

배포본 split은 같은 영상의 인접 프레임이 train과 test에 함께 들어 있어서 쓰지 않습니다. 증강 사본과 `(1)` 중복을 제거한 원본 3,133장을 96개 그룹(영상 36개, 휴대폰 촬영 세션 19개, 웹 이미지 41장)으로 묶고, 그룹 단위로 나눴습니다.

| | train | val | test |
|---|---|---|---|
| 그룹 | 68 | 15 | 13 |
| 이미지 | 2,315 | 350 | 468 |

`data/split_v1.csv`의 열은 `image, label, split, group, source, classes`이고, 경로는 데이터 루트(`rail defects detection.v18i.yolov8/`) 기준입니다. 클래스 id는 `0 Broken-rail, 1 Corrosion, 2 Cracks, 3 Flakings, 4 Joints, 5 Missing-fastener, 6 Shelling, 7 Spalling, 8 Squats, 9 Wheel-burn`입니다(Broken-rail은 실험에서 제외). 자세한 분석은 [eda/summary.md](eda/summary.md)에 있습니다.

## 작업 규칙

- **split 고정:** `data/split_v2.csv`는 고치지 않습니다(`split_v1.csv`는 기록용). 하이퍼파라미터와 클래스 병합은 val로만 정하고, test는 마지막에 한 번만 봅니다.
- **공통 코드:** `src/`를 바꿀 때는 PR을 열고 한 명이 확인한 뒤 merge합니다.
- **노트북:** 파트별로 따로 만들고(`notebooks/<파트>_<내용>.ipynb`), 다른 사람의 노트북은 고치지 않습니다. 여러 노트북이 쓰는 로직은 `src/`로 옮겨 import합니다.
- **결과:** 실험 결과는 `results/`에 아래 열을 가진 CSV로 남깁니다. 열 이름은 패치 형식이 정해지면 확정합니다.
  ```
  model, train_mode, shots, seed, eval_split, defect_recall, macro_f1, accuracy
  ```
- **git에 넣지 않는 것:** 원본 데이터, 패치, 모델 가중치(Drive에 저장), 과제 공지 PDF, 학번이 들어간 제출 문서.

## 데이터 출처와 라이선스

- 메인: R. Mordia, A. K. Verma, *Multi-class defects in railway tracks*, Mendeley Data v2, [doi:10.17632/88sh5y3tmj.2](https://data.mendeley.com/datasets/88sh5y3tmj/2), CC BY 4.0
- 논문: Mordia & Verma, *Multi-class rail defect detection using advanced artificial intelligence*, High-speed Railway (2026), [doi:10.1016/j.hspr.2026.03.002](https://doi.org/10.1016/j.hspr.2026.03.002)
- 보조로 쓸 Kaggle *Railway Track Fault Detection* 데이터는 재배포가 금지되어 있어 레포와 공유 폴더에 올리지 않습니다.
