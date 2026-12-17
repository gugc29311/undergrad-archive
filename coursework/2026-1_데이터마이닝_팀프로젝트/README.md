# 웨이퍼맵 불량 패턴 분류 및 Feature 중요도 해석

> 2026년 1학기 데이터마이닝 팀프로젝트 (3조, 4인)

반도체 웨이퍼맵 데이터셋 **WM-811K**로 8가지 불량 패턴을 분류하고, 모델이 어떤 공간적 특성을 근거로 판단했는지 해석했다.
CNN 대신 사람이 이해할 수 있는 **hand-craft 피처**와 트리 기반 모델(Random Forest, XGBoost)을 썼다.

**최종 결과:** XGBoost Macro F1 **0.8688**. 가장 어려운 Scratch의 정분류는 109건 → **189건**(재현율 79%)으로 늘었다.

## 1. 과제 개요

**웨이퍼맵:** 웨이퍼 표면을 격자(다이)로 나눠 양불을 2D 배열로 나타낸 것이다. 각 셀은 0 = 미검사, 1 = 정상, 2 = 불량이다. 불량 다이가 만드는 모양이 특정 공정 문제를 가리킨다.

| 패턴 | 모양 | 관련 공정 문제 |
|---|---|---|
| Center | 중심부에 불량 집중 | 장비 중심부 압력 불균일 |
| Donut | 중심은 비고 주변이 링 | 스핀 코팅 불균일 |
| Edge-Ring | 가장자리 전체 링 | 엣지 부근 화학적 불균일 |
| Edge-Loc | 가장자리 일부 | 로봇 암 접촉, 국소 오염 |
| Loc | 내부 특정 위치 | 국소 파티클, 오염 |
| Near-Full | 거의 전체 불량 | 공정 전반 실패 |
| Random | 불규칙 분포 | 랜덤 파티클 |
| Scratch | 선형 | 기계적 긁힘 |

**과제 요구사항** (교수님 가이드라인)
1. 가이드라인의 hand-craft 피처 14개(밀도, 무게중심, 반경 분포, 클러스터 수, 대칭성)를 구현한다.
2. Random Forest(baseline)와 XGBoost(advanced)를 비교한다.
3. Accuracy가 아니라 Macro F1과 Confusion Matrix로 평가한다.
4. Permutation Importance와 클래스별 중요도 Heatmap으로 피처 기여도를 해석하고, 공정 관점에서 설명한다.

**데이터:** WM-811K (Wu et al., 2015). 811,457장 중 레이블이 'none'이거나 없는 웨이퍼를 빼고 **불량 웨이퍼 25,519장**을 썼다.

| Edge-Ring | Edge-Loc | Center | Loc | Scratch | Random | Donut | Near-Full |
|---|---|---|---|---|---|---|---|
| 9,680 | 5,189 | 4,294 | 3,593 | 1,193 | 866 | 555 | 149 |

최다 클래스와 최소 클래스의 차이가 약 65배다. 웨이퍼마다 가로·세로 크기도 달라서, 모든 위치는 웨이퍼 중심을 원점, 반경을 1로 둔 상대 좌표로 계산했다.

![무작위 100장 샘플](results/report_figures/eda_100sample_grid.jpg)

## 2. 파이프라인

```
웨이퍼맵 ─▶ 적응형 노이즈 제거 ─▶ 15차원 피처 추출 ─▶ 층화 분할 8:2
        ─▶ Custom SMOTE ─▶ RF / XGBoost ─▶ Macro F1, 혼동 행렬 ─▶ 중요도 해석
```

### (1) 밀도 기반 적응형 노이즈 제거
작은 불량 클러스터를 노이즈로 보고 정상으로 바꾸되, 웨이퍼의 불량 밀도에 따라 기준을 다르게 둔다.

| 불량 밀도 | 해석 | 제거할 최소 클러스터 크기 |
|---|---|---|
| ≥ 0.35 | Random 의심군 → 신호 보존 | 3 미만 |
| < 0.35 | 일반 웨이퍼 → 적극 제거 | 4 미만 |

- 3×3 중앙값 필터, 크기 기반(방향 1), 고립도 기반(방향 3)과 비교해 이 방식(방향 2)을 골랐다.
- 노이즈 제거만으로 Macro F1이 RF 0.8409 → 0.8667, XGB 0.8480 → 0.8688로 올랐다.

![노이즈 제거 전후](results/report_figures/noise_filter_before_after.png)

### (2) 피처: 가이드라인 14개 → 최종 15개

| 그룹 | 피처 | 비고 |
|---|---|---|
| 구역별 밀도 | density_inner / mid / outer | 가이드라인 |
| 반경 분포 | radial_0 \~ radial_4 | 가이드라인 |
| 클러스터 수 | num_clusters | 가이드라인 |
| 대칭 지수 | sym_horizontal / sym_vertical | 가이드라인 |
| ~~전체 불량률~~ | ~~defect_ratio~~ | **제거**: 형태 대신 불량 양에 의존해 Loc을 Scratch로 오분류 |
| ~~무게중심~~ | ~~centroid_x / centroid_y~~ | **제거**: Scratch와 좌표가 겹쳐 Edge-Loc·Loc과 혼동 |
| 응집도 | largest_cluster_ratio | **추가**: 가장 큰 군집의 비율 (Loc ↑, Random ↓) |
| 형태 | cluster_aspect_ratio (CAR) | **추가**: 가장 큰 군집의 단축/장축 (Scratch ↓, Loc ↑) |
| 직선성 | hough_peak_score | **추가**: 허프 변환 피크 강도 |
| 연속성 | LCI | **추가**: 허프 피크 주변 누적 강도 / 피크값. 선이 얼마나 이어지는지 |

출발점은 가이드라인 14개 피처의 혼동 행렬이었다. Scratch 238장 중 109장만 맞혔고, 88장이 Loc으로 분류됐다. 새 피처 4개는 이 Scratch ↔ Loc 혼동을 줄이려고 설계했다. 자세한 근거는 [분석 메모](notes/분석메모.md)에 있다.

### (3) Custom SMOTE
- 모든 클래스를 최다 클래스(Edge-Ring, train 7,744장) 수준으로 늘린다.
- 공정상 가장 중요한 Scratch만 그 1.2배인 9,292장으로 더 늘린다.

### (4) 모델
- **Random Forest:** n_estimators=100
- **XGBoost:** n_estimators=100, max_depth=8, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8
- 공통: random_state=42, train 20,415장 / test 5,104장 층화 분할

## 3. 결과

### 4대 대조군: 피처와 SMOTE의 기여 분리 (XGBoost, Scratch 행 기준)

| 조건 | Scratch 정분류 | Scratch → Loc | Loc → Scratch |
|---|---|---|---|
| Matrix 1: 14개 피처, SMOTE 없음 | 109 | 88 | 42 |
| Matrix 2: 15개 피처, SMOTE 없음 | 174 | 31 | 23 |
| Matrix 3: 14개 피처, Custom SMOTE | 147 | 57 | **99** |
| Matrix 4: 15개 피처, Custom SMOTE (최종) | **189** | **21** | 40 |

- SMOTE만 쓰면(Matrix 3) Scratch는 더 잡지만, Loc을 Scratch로 잘못 부르는 오경보가 2.3배로 늘어난다.
- 새 피처를 함께 쓰면(Matrix 4) Scratch 검출이 가장 높으면서 오경보도 줄어든다.

### 최종 성능 (Test set 5,104장)

| 모델 | Accuracy | Macro F1 | Scratch F1 |
|---|---|---|---|
| Random Forest | 0.89 | 0.8667 | 0.77 |
| **XGBoost (최종)** | 0.89 | **0.8688** | 0.77 |

![XGBoost 혼동 행렬](results/report_figures/confusion_matrix_xgb.png)

남은 주요 오분류는 Edge-Ring → Edge-Loc(100건)과 Loc → Edge-Loc(86건)이다. 위치가 겹치는 패턴끼리 헷갈린다.

### Feature 중요도

| Permutation Importance | 클래스별 중요도 Heatmap |
|---|---|
| ![](results/report_figures/permutation_importance_xgb.png) | ![](results/report_figures/feature_heatmap_xgb.png) |

- 전체 성능에 가장 중요한 피처는 radial_0, radial_3, density_outer, sym_vertical, LCI 순이다.
- 클래스별로 보면 피처가 뚜렷하게 나뉜다.
  - **Center ← radial_0 (0.779):** 중심부 집중. 증착·식각 챔버 중앙의 가스·플라즈마 불균형과 연결된다.
  - **Near-Full ← density_outer (0.816):** 외곽부터 번지는 전면 오염
  - **Scratch ← LCI (0.315), hough_peak_score (0.183):** 새로 설계한 선형성 피처가 Scratch에서만 강하게 작동한다. 이송 장비의 기계적 긁힘을 뒷받침한다.
  - **Random ← largest_cluster_ratio (0.233), num_clusters (0.112):** 큰 덩어리 없이 잘게 흩어진 구조

## 4. 한계와 개선 방향
- **곡선 Scratch:** 허프 변환은 직선용이라 S자나 원호 모양 Scratch는 놓칠 수 있다. Generalized Hough나 RANSAC으로 보완할 수 있다.
- **SMOTE의 공간 왜곡:** 피처 공간에서 만든 합성 샘플은 실제 웨이퍼맵으로 되돌리면 물리적으로 불가능한 모양일 수 있다. GAN/VAE로 이미지 수준에서 증식하는 방법이 대안이다.

## 폴더 구성

```
code/
├── features.py        데이터 로드, 적응형 노이즈 제거, 피처 추출 함수
├── main.py            최종 파이프라인 (EDA → 학습·평가 → 중요도 → 대조 실험)
└── supplementary.py   추가 실험 S1~S5 (아래 참고)
data/
└── README.md          LSWMD.pkl을 여기에 두면 됨 (약 2GB라 레포에는 없음)
notes/
└── 분석메모.md         피처 설계 근거, 대조군 해석, 노이즈 필터 근거, 한계
results/report_figures/ 실행 결과 그림
```

## 실행

```bash
pip install -r requirements.txt
# Kaggle "WM811K wafer map"에서 LSWMD.pkl을 받아 data/ 에 넣는다
cd code
python main.py            # 최종 파이프라인. 그림은 results/figures/ 에 저장
python supplementary.py   # 추가 실험. 설정마다 피처를 다시 뽑아 오래 걸림
```

Colab에서는 Drive를 마운트한 뒤 `python main.py /content/drive/MyDrive/LSWMD.pkl`처럼 경로를 넘기면 된다.

## 추가 실험 (`supplementary.py`)

노이즈 필터와 불균형 처리 방식을 정할 때 비교한 실험이다.

| 번호 | 내용 |
|---|---|
| S1 | 불균형 처리 방식 비교: 처리 없음 / `class_weight='balanced'` / Custom SMOTE |
| S2 | 'none' 웨이퍼의 불량 밀도 분포 (density_threshold 근거) |
| S3 | 노이즈 제거 방식 비교: 없음 / 3×3 중앙값 / 크기 기반(방향 1) / 밀도 적응형(방향 2) / 고립도 기반(방향 3) |
| S4 | density_threshold 0.20\~0.50 탐색 |
| S5 | RF MDI와 XGBoost Permutation 중요도 비교 |
