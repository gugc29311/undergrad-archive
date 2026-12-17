"""SECOM 데이터에서 논문이 말하는 세 가지 문제(높은 결측, 무작위 측정, 불균형)를 확인한다."""
import numpy as np
import pandas as pd

from common import header, load_secom, plt, save_fig, save_table


def main():
    X, y, _ = load_secom()
    header('[1] 크기와 클래스 분포')
    n_pass, n_fail = int((y == 0).sum()), int((y == 1).sum())
    print(f'wafer {X.shape[0]}개 × 센서 {X.shape[1]}개')
    print(f'Pass {n_pass} / Fail {n_fail} → {n_pass / n_fail:.2f} : 1 (Fail {n_fail / len(y):.1%})')
    print(f'전부 Pass로 예측해도 accuracy {n_pass / len(y):.1%} → accuracy만으로는 평가할 수 없다')

    header('[2] 결측')
    col_missing = X.isna().mean()
    print(f'전체 결측률 {X.isna().values.mean():.2%} (논문: 약 5%)')
    print(f'결측이 있는 센서 {(col_missing > 0).sum()} / {X.shape[1]}')
    print(f'센서별 결측률: 중앙값 {col_missing.median():.2%}, 최대 {col_missing.max():.2%}')
    for th in (0.5, 0.9):
        print(f'  결측 {th:.0%} 이상인 센서: {(col_missing >= th).sum()}개')
    print('\n결측률 상위 5개 센서:')
    print((col_missing.sort_values(ascending=False).head(5) * 100).round(2).to_string())
    zero_var = X.columns[X.var() == 0]
    print(f'\n분산 0인 센서: {len(zero_var)}개 (논문 Table 1은 120개 제거, 590 → 470)')
    print('5개 공정에서 각각 20%만 측정하면 다섯 값을 모두 가진 wafer의 비율 = 0.2^5 = '
          f'{0.2 ** 5:.3%}  → 무작위 측정이 다변량 분석을 막는 이유')

    save_table(pd.DataFrame({'항목': ['wafer', '센서', 'Pass', 'Fail', '전체 결측률(%)',
                                       '결측 있는 센서', '분산 0 센서'],
                              '값': [X.shape[0], X.shape[1], n_pass, n_fail,
                                    round(X.isna().values.mean() * 100, 2),
                                    int((col_missing > 0).sum()), len(zero_var)]}),
               'secom_overview.csv', index=False)

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    axes[0].bar(['Pass', 'Fail'], [n_pass, n_fail], color=['#4C72B0', '#DD8452'])
    for i, v in enumerate([n_pass, n_fail]):
        axes[0].text(i, v + 15, f'{v} ({v / len(y):.1%})', ha='center')
    axes[0].set_title('클래스 분포 (14 : 1)')
    axes[1].hist(col_missing * 100, bins=np.arange(0, 101, 5), color='steelblue', edgecolor='white')
    axes[1].set_yscale('log')
    axes[1].set_title('센서별 결측률 분포')
    axes[1].set_xlabel('결측률 (%)'); axes[1].set_ylabel('센서 수 (로그)')
    row_missing = X.isna().sum(axis=1)
    axes[2].hist(row_missing, bins=30, color='darkorange', edgecolor='white')
    axes[2].set_title('wafer별 결측 센서 수')
    axes[2].set_xlabel('결측 센서 수')
    save_fig('01_secom_overview.png')


if __name__ == '__main__':
    main()
