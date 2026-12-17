# 결측·불균형 반도체 공정 데이터에서 핵심 공정 선정

> 2026년 여름 논문 스터디 (2026.07.15 – 08.20)

**논문:** Lee, D.-H., Yang, J.-K., Lee, C.-H., & Kim, K.-J. (2019). A data-driven approach to selection of critical process steps in the semiconductor manufacturing process considering missing and imbalanced data. *Journal of Manufacturing Systems*, 52, 146–156. https://doi.org/10.1016/j.jmsy.2019.07.001

논문을 읽고 5단계 방법(정제 → EM 결측 대체 → SMOTE → Modified MeanDiff → 분류 검증)을 직접 구현해 재현했다. 재현하면서 **논문의 실험 순서에 데이터 누수가 있다**는 것을 확인하고, 순서를 바로잡았을 때 결과가 어떻게 바뀌는지 SECOM 데이터로 보였다.

**정리**
- 토이 예제에서 Modified MeanDiff는 강한 신호 4개 중 3개를 골랐다. 원래 MeanDiff가 7위로 둔 X103을 1위로 올렸다.
- EM·SMOTE를 빼면 accuracy는 0.86\~0.90으로 높지만 Fail을 5개 중 0\~1개만 잡는다 (accuracy paradox).
- 결측률 80%에서 accuracy는 20%일 때와 비슷하지만, 선택되는 feature의 일치도(Jaccard)는 1.00 → 0.33으로 떨어진다.
- 논문은 train/test를 나누기 **전에** 전체 데이터로 SMOTE와 feature 선택을 했다. 분할을 먼저 하면 precision이 0.6대 → 0.1대로 떨어진다.
- SECOM 전체에서 누수 없이 돌리면 SVM F-measure는 0.231로, 논문이 보고한 0.88\~0.91에 크게 못 미친다.

## 1. 논문이 푸는 문제

wafer 한 장은 수백 개 공정 단계를 거친다. 그중 수율과 관련이 큰 **핵심 공정 단계**를 데이터로 찾고 싶은데, 실제 공정 데이터에는 기존 feature selection이 가정하지 않은 세 가지 문제가 있다.

| 문제 | 원인 | SECOM에서 |
|---|---|---|
| ①&nbsp;높은&nbsp;결측률 | 장비 용량이 부족해 일부 wafer만 측정 | 전체 4.54%, 센서 538/590개에 결측, 최대 91% |
| ②&nbsp;무작위&nbsp;측정 | 공정마다 측정하는 wafer가 다름 | 5개 공정을 20%씩만 측정하면 모두 측정된 wafer는 0.2⁵ = 0.032% |
| ③&nbsp;불균형 | 안정된 공정일수록 Fail이 적음 | Pass 1,463 : Fail 104 (14 : 1) |

불균형 때문에 모두 Pass로 예측해도 accuracy가 93.4%다.

| 기존 접근 | 반도체&nbsp;공정 | 결측&nbsp;처리 | 불균형&nbsp;처리 |
|---|---|---|---|
| 일반 제조 feature selection (PCA·회귀계수, 래퍼 등) | 일부 | X | X |
| Virtual Metrology (센서로 측정값 예측) | O | O | X |
| **이 논문** | O | O | O |

**논문의 기여:** EM, SMOTE, MeanDiff는 각각 새로운 기법이 아니다. 핵심은 문제를 "feature selection 알고리즘을 어떻게 개선할까"가 아니라 **"실제 공정 데이터를 feature selection이 가능한 상태로 어떻게 만들까"**로 다시 정의하고, 세 문제를 함께 다루는 파이프라인을 제안한 데 있다.

## 2. 방법

```
Step 1 정제         3σ 이상치, 모든 wafer에서 값이 같은 센서 제거 (590 → 470)
Step 2 결측 대체    EM: 다른 센서와의 공분산으로 조건부 평균을 반복 추정 (결측 메커니즘 ≈ MAR 가정)
Step 3 재표본       SMOTE: Fail 표본과 그 이웃(k=5) 사이를 보간해 Fail을 Pass 수만큼 생성
Step 4 핵심 공정    Modified MeanDiff T_j로 순위를 매겨 상위 10% 선택
Step 5 검증         선택한 센서로 DT·LR·k-NN·SVM 학습, 25% holdout, Fail = positive
```

**순서의 이유:** SMOTE는 표본 사이를 보간하므로 결측을 먼저 채워야 한다. T_j는 불균형 상태에서 Fail 쪽 분산 추정이 불안정하므로 균형을 맞춘 뒤 계산한다.

**Modified MeanDiff.** 원래 MeanDiff(Kerdprasop & Kerdprasop, 2011)는 Pass·Fail 평균 차이만 본다. 센서마다 단위가 달라(0.001 단위 \~ 수천 단위) 값이 큰 센서가 무조건 유리하다. 논문은 이를 Welch t-통계량으로 바꿔 단위에 영향받지 않게 했다.

$$T_j = \frac{|\bar{x}_{\text{Fail},j} - \bar{x}_{\text{Pass},j}|}{\sqrt{s^2_{\text{Fail},j}/n_{\text{Fail}} + s^2_{\text{Pass},j}/n_{\text{Pass}}}}$$

**평가 지표.** Fail을 Pass로 놓치면 불량이 출하되고(FN), Pass를 Fail로 잡으면 공장 안에서 손실이 난다(FP). FN 비용이 훨씬 크므로 accuracy보다 **TP rate(Fail 탐지율)·F-measure**를 본다.

## 3. 토이 예제로 단계별 재현 (`02_toy_pipeline.py`)

590개 센서를 다 쓰면 단계마다 무엇이 바뀌는지 보기 어렵다. 그래서 SECOM에서 센서 8개, wafer 200개(Pass 180 : Fail 20)를 골라 작은 예제를 만들었다.
- **강한 신호 4개** (X59, X103, X28, X129): 590개 전체의 Welch t-통계량 상위
- **노이즈 4개** (X2, X108, X105, X132): t-통계량 최하위

이렇게 두면 Step 4가 강한 신호를 골라내는지 직접 확인할 수 있다. 결측은 논문처럼 센서별로 무작위 삭제해 주입했다(메인 30%, 민감도 분석 20/50/80%).

| 단계 | 결과 |
|---|---|
| Step 1 | 상수 센서 없음, 3σ 이상치 10셀을 NaN으로 처리 (행을 지우면 나머지 7개 정상값까지 버리게 되므로 셀 단위) |
| Step 2 | 결측 30.6% → 0%, EM 124회 반복 후 수렴. 예: X59의 NaN이 단순 평균 3.41이 아닌 2.83으로 채워짐 |
| Step 3 | Fail 20 → 180 (합성 160개). 합성 표본은 기존 Fail 주변에만 생김 |
| Step 4 | X103, X59, X28 선택 (강한 신호 4개 중 3개, 노이즈 0개) |

![SMOTE 전후](results/figures/02_smote_pca.png)

**원래 MeanDiff vs Modified MeanDiff**

| 센서 | 강한 신호 | 평균 차이 | 원래 순위 | T_j | Modified 순위 |
|---|---|---|---|---|---|
| X103 | O | 0.0019 | 7 | 6.81 | **1** |
| X59 | O | 3.71 | 2 | 4.65 | 2 |
| X28 | O | 1.20 | 3 | 3.85 | 3 |
| X2 | | 7.65 | **1** | 3.50 | 4 |
| X129 | O | 0.30 | 4 | 3.01 | 5 |

X103은 평균 차이가 0.002뿐이지만 표준편차가 0.003으로 매우 작아 가장 강한 신호다. X2는 평균 차이가 가장 크지만 표준편차가 32라 Pass·Fail이 크게 겹친다.

**EM·SMOTE를 빼면** (논문 Sec 4.1 vs 4.2)

| 모델 | Step 2·3 없이 Accuracy | TP rate | 전체 파이프라인 Accuracy | TP rate |
|---|---|---|---|---|
| Decision Tree | 0.86 | 0.20 (1/5) | 0.67 | 0.62 |
| k-NN | 0.90 | **0.00 (0/5)** | 0.63 | 0.73 |
| Logistic Regression | 학습 불가 (결측) | | 0.59 | 0.60 |
| SVM | 학습 불가 (결측) | | 0.59 | 0.53 |

accuracy가 높을수록 오히려 Fail을 못 잡는다. 또 EM 없이 고른 센서는 X129, X103, X28로 달라져, **어떤 공정을 핵심으로 지목하는지 자체가 바뀐다.**

**결측률이 높아지면** (논문 Sec 4.3, 4.4): 결측률별로 무작위 삭제를 3번씩 반복했다.

| 결측률 | 3회 선택 결과 | 평균 Jaccard | DT / SVM 평균 accuracy |
|---|---|---|---|
| 20% | {X103, X129, X59} × 3 | 1.00 | 0.73 / 0.70 |
| 50% | 한 번 노이즈 X132 포함 | 0.47 | 0.72 / 0.68 |
| 80% | 한 번 {X105, X129, X2} (노이즈 2개) | 0.33 | 0.73 / 0.54 |

![정확도 vs 선택 안정성](results/figures/02_accuracy_vs_stability.png)

**예측 성능이 좋다고 선택된 핵심 공정을 믿을 수 있는 것은 아니다.** 정확도는 "어떤 센서로든 그럴듯하게 분류하는가"를, 일치도는 "매번 같은 공정을 핵심으로 지목하는가"를 재는 별개의 축이다. 결측률이 높으면 두 지표를 함께 봐야 한다. 논문 Sec 4.4의 결론과 같다.

## 4. 문제점: 실험 순서의 데이터 누수

논문 Table 3을 보면 SMOTE 후 데이터가 **전체** Pass 1,463 : Fail 1,463이다. train(75%)에만 SMOTE를 했다면 1,097 : 1,097이어야 한다. 즉 논문은 분할 전에 전체 데이터로 EM·SMOTE·feature 선택을 했다.

```
논문 순서   정제 → EM(전체) → SMOTE(전체) → 선택(전체) → 75:25 분할 → 평가
분할 먼저   75:25 분할 → 정제 → EM(train으로 추정) → SMOTE(train만) → 선택(train만) → 평가
```

- **SMOTE 누수:** 합성 Fail은 실제 Fail 이웃 사이를 보간해 만든다. 합성 표본이 test로 가고 그 원본이 train에 남으면, 모델은 이미 본 것과 거의 같은 점으로 평가받는다.
- **선택 누수:** test까지 포함한 데이터로 핵심 센서를 고르므로, "보지 않은 데이터"라는 test의 전제가 깨진다.
- 게다가 논문 순서의 test는 Pass : Fail = 1 : 1(합성 포함)이라, 실제 공정 비율(14 : 1)에서의 오탐을 보여 주지 못한다.

**토이 예제** (`03_leakage_toy.py`): 같은 결측 패턴에서 순서만 바꿨다. test의 Fail이 5개뿐이라 분할 하나로는 TP rate가 0.2 단위로 흔들려, 분할 seed 30개의 평균으로 비교했다.

| 모델 | 논문 순서 Precision | 분할 먼저 Precision | 논문 순서 F | 분할 먼저 F |
|---|---|---|---|---|
| Decision Tree | 0.69 | 0.11 | 0.68 | 0.16 |
| Logistic Regression | 0.63 | 0.12 | 0.62 | 0.19 |
| k-NN | 0.64 | 0.11 | 0.68 | 0.18 |
| SVM | 0.62 | 0.10 | 0.59 | 0.17 |

![누수 비교](results/figures/03_leakage_toy.png)

accuracy 차이는 0.01\~0.13에 그치지만 precision·F-measure는 0.6대에서 0.1대로 떨어진다. 실제 비율의 test(Pass 45 : Fail 5)에서는 Pass 오탐이 Fail 탐지보다 많기 때문이다. 선택된 3개 중 강한 신호 수도 평균 2.83개 → 2.40개로 줄어, 논문 순서가 선택 결과까지 낙관적으로 만든다.

**SECOM 전체** (`04_secom_full_conditions.py`): 590개 센서 전체에서 처음 한 번만 분할(test 392개, Fail 26)하고, 단계를 하나씩 더하며 비교했다. 모든 단계는 train으로만 학습한다.

| 조건 | DT | LR | k-NN | SVM |
|---|---|---|---|---|
| 1 원본 (결측·불균형) | 0.222 | 학습 불가 | 학습 불가 | 학습 불가 |
| 2 + 분산 0 센서 제거 (590 → 474) | 0.237 | 학습 불가 | 학습 불가 | 학습 불가 |
| 3 + 결측 대체 | **0.295** | 0.172 | 0.074 | 0.000 |
| 4 + SMOTE (train만) | 0.135 | **0.189** | 0.123 | 0.062 |
| 5 + Modified MeanDiff 상위 47개 | 0.127 | 0.155 | **0.210** | **0.231** |

F-measure 기준. 결측 대체는 다른 센서로 회귀해 반복 추정하는 IterativeImputer(EM 계열)를 썼고, 결측이 없는 조건에서는 train 기준으로 표준화했다.

![SECOM 조건별 F-measure](results/figures/04_secom_conditions.png)

- **accuracy paradox:** 조건 3의 SVM은 accuracy 0.934로 가장 높지만 Fail을 하나도 잡지 못한다. 전부 Pass로 예측했을 때와 같은 정확도다.
- **SMOTE가 늘 도움이 되지는 않는다:** SMOTE만 더하면 k-NN accuracy가 0.936 → 0.311로 무너지고 DT의 F도 0.295 → 0.135로 떨어진다. 474차원에서 합성 Fail이 넓게 퍼지기 때문이다.
- **feature 선택이 거리·마진 기반 모델을 살린다:** 47개로 줄이면 k-NN(0.123 → 0.210)과 SVM(0.062 → 0.231)의 F가 크게 오른다. 고차원에 가장 취약한 모델들이다.
- **논문 수치와의 차이:** 논문은 결측률 20\~80%에서 SVM F-measure를 0.88\~0.91로 보고했지만, 누수 없는 순서로는 원래 결측(4.5%)에서도 0.231이다. 논문 수치의 상당 부분은 분할 전 SMOTE·선택에 의한 과대추정으로 보인다.

## 5. 논문의 추가 한계

- **상위 10% 기준의 근거가 없다.** 임계값이 바뀌면 선택 센서와 분류 성능이 모두 달라진다.
- **단계별 기여를 분리하지 않았다.** "Step 2·3 없이"와 "포함" 두 조건만 비교해 EM과 SMOTE 각각의 효과를 알 수 없다. 위 SECOM 실험처럼 하나씩 더해 보면 SMOTE는 모델에 따라 오히려 성능을 떨어뜨린다.
- **가정 검토가 없다.** EM은 다변량 정규분포를, SMOTE는 Fail 표본이 feature 공간에 모여 있다는 것을 가정하지만 SECOM에서 확인하지 않았다.
- **연관 ≠ 원인.** "공정 A 이상 → 공정 C 변화 → 수율 감소"라면 T_j가 가장 큰 것은 C지만 원인은 A다.
- **공정 간 상호작용을 보지 않는다.** T_j는 센서를 하나씩 평가해, 앞 공정의 영향이 뒤로 전파되는 구조(노광 → 식각 → CMP)를 반영하지 못한다.

## 6. 폴더 구조와 실행

```
2026-여름_핵심공정선정/
├── README.md
├── requirements.txt
├── code/
│   ├── common.py                    # 데이터 로드, EM·SMOTE·Modified MeanDiff 직접 구현, 평가 지표
│   ├── 01_secom_overview.py         # 결측·불균형 확인
│   ├── 02_toy_pipeline.py           # 토이 예제 5단계, EM·SMOTE 생략 비교, 결측률 민감도·안정성
│   ├── 03_leakage_toy.py            # 논문 순서 vs 분할 먼저 (토이, 30회 반복)
│   └── 04_secom_full_conditions.py  # SECOM 전체에서 단계를 하나씩 더한 5조건 × 4모델
├── data/
│   ├── README.md
│   └── uci-secom.csv
└── results/
    ├── figures/
    └── tables/
```

```bash
pip install -r requirements.txt
cd code
python 01_secom_overview.py
python 02_toy_pipeline.py
python 03_leakage_toy.py          # 약 1분
python 04_secom_full_conditions.py   # 결측 대체 때문에 약 15분
```

## 참고

- Lee, D.-H. et al. (2019). 위 논문. https://doi.org/10.1016/j.jmsy.2019.07.001
- Kerdprasop, K., & Kerdprasop, N. (2011). Feature selection and boosting techniques to improve fault detection accuracy in the semiconductor manufacturing process. *IMECS 2011*.
- Chawla, N. V. et al. (2002). SMOTE: Synthetic minority over-sampling technique. *JAIR*, 16, 321–357. https://doi.org/10.1613/jair.953
- Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *JRSS B*, 39(1), 1–38.
- McCann, M., & Johnston, A. (2008). SECOM [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C54305
