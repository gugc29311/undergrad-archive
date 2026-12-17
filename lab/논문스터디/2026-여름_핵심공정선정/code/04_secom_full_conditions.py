"""실제 SECOM 전체(590개 센서, 1,567 wafer)에서 단계를 하나씩 더해 가며 4개 모델을 비교한다.

누수가 없도록 맨 처음 한 번만 75:25로 나누고, 모든 단계는 train으로만 학습해 test에 적용한다.
  조건 1  원본 그대로 (결측·불균형)
  조건 2  + Step 1  분산 0 센서 제거
  조건 3  + Step 2  결측 대체 (IterativeImputer: 다른 센서로 회귀해 반복 추정하는 EM 계열 방법)
  조건 4  + Step 3  SMOTE (train만)
  조건 5  + Step 4  Modified MeanDiff 상위 10% (47개, train만으로 선택)
결측이 없는 조건에서는 StandardScaler(train fit)를 쓴다. 센서 값 범위가 0.001~수천으로 제각각이라
스케일링 없이는 SVM·LR이 제대로 학습되지 않는다.
"""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from common import METRICS, MODELS, RANDOM_STATE, header, load_secom, plt, save_fig, save_table

TOP_K = 47   # 470개의 10% (논문 기준)


def get_models():
    return {'Decision Tree': DecisionTreeClassifier(random_state=RANDOM_STATE),
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            'k-NN': KNeighborsClassifier(), 'SVM': SVC(random_state=RANDOM_STATE)}


def evaluate(model, Xtr, ytr, Xte, yte):
    model.fit(Xtr, ytr)
    TP, FN, FP, TN = confusion_matrix(yte, model.predict(Xte), labels=[1, -1]).ravel()
    prec = TP / (TP + FP) if TP + FP else np.nan
    tpr = TP / (TP + FN)
    return {'Accuracy': (TP + TN) / (TP + FP + FN + TN), 'TP Rate': tpr, 'FP Rate': FP / (FP + TN),
            'Precision': prec, 'F-measure': 2 * prec * tpr / (prec + tpr) if prec + tpr > 0 else 0.0,
            'TP': TP, 'FN': FN, 'FP': FP, 'TN': TN}


def meandiff_t(X, y):
    """Modified MeanDiff T_j (Welch t). y: 1 = Fail, −1 = Pass."""
    f, p = X[y == 1], X[y == -1]
    return (f.mean() - p.mean()).abs() / np.sqrt(f.var(ddof=1) / len(f) + p.var(ddof=1) / len(p))


def run_conditions(conds, yte):
    rows = []
    for cname, (Xtr, Xte, ytr) in conds.items():
        missing = Xtr.isna().any().any() or Xte.isna().any().any()
        if not missing:
            sc = StandardScaler().fit(Xtr)
            Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
        for mname, model in get_models().items():
            try:
                r = evaluate(model, Xtr, ytr, Xte, yte)
            except ValueError:            # 결측이 있으면 LR·k-NN·SVM은 학습 자체가 불가능
                r = {k: np.nan for k in METRICS}
            rows.append({'조건': cname, '모델': mname, **r})
    return pd.DataFrame(rows).set_index(['조건', '모델'])


def main():
    X, _, y = load_secom()                    # y: 원래 표기 (1 = Fail, −1 = Pass)
    Xtr0, Xte0, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y)
    header('[분할] 처음 한 번만')
    print(f'train {len(ytr)} (Fail {(ytr == 1).sum()}) / test {len(yte)} (Fail {(yte == 1).sum()})')

    zero = Xtr0.columns[Xtr0.var() == 0]
    Xtr2, Xte2 = Xtr0.drop(columns=zero), Xte0.drop(columns=zero)
    imp = IterativeImputer(max_iter=10, random_state=RANDOM_STATE)
    Xtr3 = pd.DataFrame(imp.fit_transform(Xtr2), columns=Xtr2.columns)
    Xte3 = pd.DataFrame(imp.transform(Xte2), columns=Xte2.columns)
    Xtr4, ytr4 = SMOTE(k_neighbors=5, random_state=RANDOM_STATE).fit_resample(Xtr3, ytr.reset_index(drop=True))
    top = meandiff_t(Xtr4, ytr4).sort_values(ascending=False).head(TOP_K).index
    print(f'분산 0 센서 {len(zero)}개 제거 → {Xtr2.shape[1]}개, SMOTE 후 train {len(ytr4)} (1:1), '
          f'T_j 상위 {TOP_K}개: {list(top[:5])} …')
    ytr_ = ytr.to_numpy()
    conds = {'1 원본': (Xtr0, Xte0, ytr_), '2 +분산0 제거': (Xtr2, Xte2, ytr_),
             '3 +결측 대체': (Xtr3, Xte3, ytr_), '4 +SMOTE': (Xtr4, Xte3, ytr4),
             '5 +MeanDiff 47개': (Xtr4[top], Xte3[top], ytr4)}

    header('[결과] 조건 × 모델 (test: 원래 비율 366 : 26, positive = Fail)')
    res = run_conditions(conds, yte)
    print(res[METRICS].round(3).to_string())
    save_table(res.round(4), 'secom_conditions.csv')
    f = res['F-measure'].unstack()[MODELS]
    print('\nF-measure 요약:'); print(f.round(3).to_string())
    print('\n→ 조건 3 SVM은 accuracy 0.934인데 Fail을 하나도 못 잡는다 (전부 Pass 예측과 같은 정확도)')
    print('→ SMOTE만 더하면(조건 4) k-NN accuracy가 0.31로 무너진다: 474차원 거리에서 합성 Fail이 넓게 퍼짐')
    print('→ 47개로 줄이면(조건 5) k-NN·SVM의 F가 회복된다: 거리·마진 기반 모델이 차원에 가장 민감')

    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for m, mk in zip(MODELS, 'osD^'):
        ax.plot(range(5), f[m], mk + '-', label=m)
    ax.set_xticks(range(5), ['원본', '+분산0\n제거', '+결측\n대체', '+SMOTE', '+MeanDiff\n47개'])
    ax.set_ylabel('F-measure (Fail)'); ax.set_ylim(0, 0.4)
    ax.set_title('단계를 하나씩 더할 때 F-measure (분할 먼저, 점 없음 = 학습 불가)')
    ax.legend(frameon=False, fontsize=8)
    save_fig('04_secom_conditions.png')


if __name__ == '__main__':
    main()
