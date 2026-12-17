"""논문 실험 순서의 데이터 누수 확인 (토이 예제).

논문 Table 3에서 SMOTE 후 전체 데이터가 Pass 1,463 : Fail 1,463이 된다 → train/test를 나누기 전에
전체 데이터로 EM·SMOTE·feature 선택을 했다는 뜻이다. 그러면
  (1) SMOTE 누수: 합성 Fail이 test에 들어가고, 그것을 만든 원본 이웃은 train에 남는다
  (2) 선택 누수: test까지 본 데이터로 critical feature를 고른다
두 순서를 같은 데이터·같은 결측 패턴에서 비교한다. test의 Fail이 5개뿐이라 한 번의 분할은
TP Rate가 0.2 단위로 흔들리므로, 분할 seed 30개로 반복한 평균을 함께 본다.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from common import (METRICS, MODELS, RANDOM_STATE, STRONG, build_toy, em_impute, em_transform,
                    evaluate_models, header, inject_missing, load_secom, modified_meandiff,
                    outliers_to_nan, plt, remove_constant_features, results_table, save_fig,
                    save_table, select_top, smote)

N_REPEAT = 30


def paper_order(Xm, y, seed):
    """EM(전체) → SMOTE(전체) → 선택(전체) → 75:25 분할."""
    Xi, _ = em_impute(Xm)
    Xr, yr = smote(Xi, y, random_state=seed)
    feats = select_top(modified_meandiff(Xr, yr), min_features=3)
    Xtr, Xte, ytr, yte = train_test_split(Xr[feats], yr, test_size=0.25, random_state=seed, stratify=yr)
    return evaluate_models(Xtr, Xte, ytr, yte, seed), feats, yte


def split_first(Xm, y, seed):
    """75:25 분할 → EM(train으로 추정, test는 그 값으로 대체만) → SMOTE(train만) → 선택(train만)."""
    Xtr, Xte, ytr, yte = train_test_split(Xm, y, test_size=0.25, random_state=seed, stratify=y)
    Xtr_i, info = em_impute(Xtr, return_params=True)
    Xte_i = em_transform(Xte, info['params'])
    Xr, yr = smote(Xtr_i.reset_index(drop=True), ytr.reset_index(drop=True), random_state=seed)
    feats = select_top(modified_meandiff(Xr, yr), min_features=3)
    return evaluate_models(Xr[feats], Xte_i[feats], yr, yte, seed), feats, yte


def main():
    X, y, _ = load_secom()
    Xs, ys = build_toy(X, y)
    X1, _ = remove_constant_features(Xs)
    X1, _ = outliers_to_nan(X1)
    Xm = inject_missing(X1, 0.30)

    header(f'[1] 한 번의 분할 (seed {RANDOM_STATE})')
    one = {}
    for name, fn in [('논문 순서', paper_order), ('분할 먼저', split_first)]:
        res, feats, yte = fn(Xm, ys, RANDOM_STATE)
        one[name] = results_table(res)
        print(f'\n{name}: 선택 {feats}, test {len(yte)}개 (Fail {int(yte.sum())}) ')
        print(one[name].round(3).to_string())
    save_table(pd.concat(one).round(3), 'leakage_toy_single_split.csv')

    header(f'[2] 분할 seed {N_REPEAT}개 반복 평균')
    rows, strong_hit = [], {'논문 순서': [], '분할 먼저': []}
    strong = {'X' + c for c in STRONG}
    for s in range(N_REPEAT):
        for name, fn in [('논문 순서', paper_order), ('분할 먼저', split_first)]:
            res, feats, _ = fn(Xm, ys, s)
            strong_hit[name].append(len(set(feats) & strong))
            for m in MODELS:
                rows.append({'순서': name, '모델': m, 'seed': s, **{k: res[m][k] for k in METRICS}})
    rep = pd.DataFrame(rows)
    summ = rep.groupby(['순서', '모델'], sort=False)[METRICS].agg(['mean', 'std'])
    mean = rep.groupby(['순서', '모델'], sort=False)[METRICS].mean()
    print(mean.round(3).to_string())
    print('\n선택된 3개 중 강한 신호 개수 평균:',
          {k: round(np.mean(v), 2) for k, v in strong_hit.items()})
    diff = (mean.loc['분할 먼저'] - mean.loc['논문 순서'])
    print('\n분할 먼저 − 논문 순서:')
    print(diff.round(3).to_string())
    print('\n→ accuracy는 비슷하지만 Precision·F-measure가 0.6대 → 0.1대로 떨어진다. 논문 순서의 test는'
          ' 절반이 Fail(대부분 train 표본 사이를 보간한 합성)이라 Fail을 맞히기 쉽고 오탐이 적게 보인다.'
          ' 원래 비율(Fail 10%)의 test에서는 Pass 45개 중 오탐이 Fail 5개보다 많아 precision이 0.1 수준이 된다.')
    save_table(summ.round(3), 'leakage_toy_repeated.csv')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, met in zip(axes, ['Precision', 'F-measure']):
        x = np.arange(len(MODELS))
        for i, (name, col) in enumerate([('논문 순서', '#9a9a9a'), ('분할 먼저', '#C44E52')]):
            mu = summ.loc[name][(met, 'mean')].reindex(MODELS)
            sd = summ.loc[name][(met, 'std')].reindex(MODELS)
            ax.bar(x + (i - 0.5) * 0.38, mu, 0.38, yerr=sd, capsize=3, color=col, label=name)
        ax.set_xticks(x, ['DT', 'LR', 'k-NN', 'SVM'])
        ax.set_title(f'{met} (분할 seed {N_REPEAT}개 평균 ± 표준편차)')
        ax.set_ylim(0, 1)
    axes[0].legend(frameon=False)
    save_fig('03_leakage_toy.png')


if __name__ == '__main__':
    main()
