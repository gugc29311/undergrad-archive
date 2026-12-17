"""토이 예제(8개 센서 × 200 wafer)로 논문의 5단계를 한 단계씩 재현하고 논문의 비교 실험을 따라 한다.

강한 신호 4개(X59, X103, X28, X129)와 노이즈 4개(X2, X108, X105, X132)를 섞어 두어,
Modified MeanDiff가 강한 신호를 실제로 골라내는지 눈으로 확인할 수 있게 했다.
"""
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

from common import (RANDOM_STATE, STRONG, WEAK, build_toy, em_impute, evaluate_models, header,
                    inject_missing, load_secom, modified_meandiff, original_meandiff, outliers_to_nan,
                    plt, remove_constant_features, results_table, save_fig, save_table, select_top,
                    smote)

MISSING_RATE = 0.30           # 메인 파이프라인 (논문 case study는 80%)
RATES, SEEDS = [0.20, 0.50, 0.80], [101, 102, 103]


def split_eval(X, y, feats, seed=RANDOM_STATE):
    Xtr, Xte, ytr, yte = train_test_split(X[feats], y, test_size=0.25, random_state=seed, stratify=y)
    return evaluate_models(Xtr, Xte, ytr, yte, random_state=seed), yte


def main():
    X, y, _ = load_secom()
    Xs, ys = build_toy(X, y)
    header('[0] 토이 예제')
    print(f'{Xs.shape}, Pass {int((ys == 0).sum())} : Fail {int((ys == 1).sum())}')
    print(pd.DataFrame({'평균': Xs.mean(), '표준편차': Xs.std(), '결측률': Xs.isna().mean()}).round(4).to_string())
    print('→ X2는 평균 2,198, X103은 −0.01로 단위가 크게 다르다 (Step 4에서 중요)')

    # Step 1
    header('[Step 1] Data cleaning: 상수 feature 제거 + 3σ 이상치 → NaN')
    X1, const = remove_constant_features(Xs)
    X1, out_counts = outliers_to_nan(X1)
    print('상수 feature:', const or '없음', '| 이상치 셀:', out_counts, f'(합 {sum(out_counts.values())})')

    # Step 2
    header(f'[Step 2] EM 결측 대체 (feature별 {MISSING_RATE:.0%} 무작위 삭제 후)')
    Xm = inject_missing(X1, MISSING_RATE)
    Xi, info = em_impute(Xm)
    print(f'대체 전 결측률 {Xm.isna().values.mean():.1%} → 대체 후 {Xi.isna().values.mean():.0%}, '
          f'EM {info["iterations"]}회 반복 (수렴: {info["converged"]})')
    r = Xm.index[Xm['X59'].isna()][0]
    print(f'예: wafer {r}의 X59 NaN → {Xi.loc[r, "X59"]:.4f} (단순 평균 {Xs["X59"].mean():.2f}이 아닌 조건부 평균)')

    # Step 3
    header('[Step 3] SMOTE (k=5)')
    Xr, yr = smote(Xi, ys)
    print(f'Pass {int((ys == 0).sum())} : Fail {int((ys == 1).sum())} → '
          f'Pass {int((yr == 0).sum())} : Fail {int((yr == 1).sum())} (합성 {len(yr) - len(ys)}개)')
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(Xi)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharex=True, sharey=True)
    for ax, (XX, yy, t) in zip(axes, [(Xi, ys, 'SMOTE 전'), (Xr, yr, 'SMOTE 후')]):
        Z = pca.transform(XX)
        ax.scatter(Z[yy == 0, 0], Z[yy == 0, 1], s=16, alpha=0.5, color='#4C72B0', label='Pass')
        ax.scatter(Z[yy == 1, 0], Z[yy == 1, 1], s=20, alpha=0.8, color='#DD8452', marker='x', label='Fail')
        ax.set_title(f'{t} (Pass {int((yy == 0).sum())}, Fail {int((yy == 1).sum())})')
        ax.set_xlabel('PC1'); ax.legend()
    axes[0].set_ylabel('PC2')
    save_fig('02_smote_pca.png')

    # Step 4
    header('[Step 4] Modified MeanDiff vs 원래 MeanDiff')
    rk_mod, rk_org = modified_meandiff(Xr, yr), original_meandiff(Xr, yr)
    crit = select_top(rk_mod, min_features=3)
    cmp_ = rk_mod[['Feature', '순위', 'T_j']].rename(columns={'순위': 'Modified 순위'}).merge(
        rk_org[['Feature', '순위', 'MeanDiff']].rename(columns={'순위': '원래 순위'}), on='Feature')
    cmp_['강한 신호'] = cmp_['Feature'].isin(['X' + c for c in STRONG]).map({True: 'O', False: ''})
    print(cmp_.round(4).to_string(index=False))
    print(f'선택(상위 10%, 최소 3개): {crit}  → 강한 신호 4개 중 3개, 노이즈 0개')
    print('X103: 평균 차이 0.002로 원래 방식 7위지만 분산이 매우 작아 T_j 1위 / '
          'X2: 평균 차이 7.65로 원래 방식 1위지만 분산도 커서 4위')
    save_table(cmp_.round(4), 'toy_meandiff_rank.csv', index=False)

    # Step 5 + 비교 실험 (논문 Sec 4.1 vs 4.2)
    header('[Step 5] 평가와 Step 2·3 생략 비교 (positive = Fail)')
    res_b, yte_b = split_eval(Xr, yr, crit)
    crit_a = select_top(modified_meandiff(Xm, ys), min_features=3)
    res_a, yte_a = split_eval(Xm, ys, crit_a)
    print(f'A. Step 2·3 없이 (결측 30% + 9:1 그대로), 선택 {crit_a}, test Fail {int(yte_a.sum())}/{len(yte_a)}')
    print(results_table(res_a).round(3).to_string())
    print(f'\nB. 전체 파이프라인, 선택 {crit}, test Fail {int(yte_b.sum())}/{len(yte_b)}')
    print(results_table(res_b).round(3).to_string())
    print('\n→ A는 accuracy 0.86~0.88인데 Fail을 1/5, 0/5개만 잡는다 (accuracy paradox).'
          ' LR·SVM은 결측 때문에 모델을 만들 수 없다.')
    ab = pd.concat({'A. Step 2·3 없이': results_table(res_a), 'B. 전체 파이프라인': results_table(res_b)})
    save_table(ab.round(3), 'toy_with_without_em_smote.csv')

    # 결측률 민감도와 선택 안정성 (논문 Sec 4.3, 4.4)
    header('[민감도] 결측률 20/50/80% × 3회')
    recs = []
    for rate in RATES:
        for t, seed in enumerate(SEEDS, 1):
            Xi_, inf_ = em_impute(inject_missing(X1, rate, seed))
            Xr_, yr_ = smote(Xi_, ys, random_state=seed)
            feats = select_top(modified_meandiff(Xr_, yr_), min_features=3)
            res, _ = split_eval(Xr_, yr_, feats, seed)
            recs.append({'rate': rate, 'trial': t, 'features': feats, 'converged': inf_['converged'], 'res': res})
    perf = pd.DataFrame([{'결측률': f"{r['rate']:.0%}", '모델': m, 'Accuracy': r['res'][m]['Accuracy'],
                          'TP Rate': r['res'][m]['TP Rate']} for r in recs for m in r['res']])
    perf = perf.groupby(['결측률', '모델'], sort=False).mean()
    print(perf.round(3).unstack().to_string())

    stab, jac = [], {}
    for rate in RATES:
        sets = [set(r['features']) for r in recs if r['rate'] == rate]
        jac[rate] = np.mean([len(a & b) / len(a | b) for a, b in combinations(sets, 2)])
        for r in recs:
            if r['rate'] == rate:
                stab.append({'결측률': f'{rate:.0%}', '시행': r['trial'], '선택된 feature': ', '.join(sorted(r['features'])),
                             '노이즈 포함': ', '.join(sorted(set(r['features']) & {'X' + c for c in WEAK})) or '-',
                             'EM 수렴': r['converged'], '평균 Jaccard': round(jac[rate], 3)})
    stab = pd.DataFrame(stab)
    header('[안정성] 같은 결측률에서 3회 선택 결과의 평균 쌍별 Jaccard')
    print(stab.to_string(index=False))
    save_table(perf.round(3), 'toy_missing_rate_performance.csv')
    save_table(stab, 'toy_selection_stability.csv', index=False)

    acc = perf['Accuracy'].unstack()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for m in acc.columns:
        axes[0].plot(acc.index, acc[m], 'o-', label=m)
    axes[0].set_ylim(0, 1); axes[0].set_title('분류 정확도 (3회 평균): 거의 평평')
    axes[0].set_xlabel('결측률'); axes[0].legend(frameon=False, fontsize=8)
    xs = [f'{r:.0%}' for r in RATES]
    axes[1].plot(xs, [jac[r] for r in RATES], 'o-', color='#C44E52')
    for x_, v in zip(xs, [jac[r] for r in RATES]):
        axes[1].annotate(f'{v:.2f}', (x_, v), xytext=(0, 8), textcoords='offset points', ha='center')
    axes[1].set_ylim(0, 1.1); axes[1].set_title('선택된 feature의 일치도 (Jaccard): 급락')
    axes[1].set_xlabel('결측률')
    save_fig('02_accuracy_vs_stability.png')
    print('\n→ 결측률 80%에서도 accuracy는 비슷하지만 선택되는 feature는 매번 달라진다:'
          ' 예측 성능과 선택 안정성은 따로 봐야 한다')


if __name__ == '__main__':
    main()
