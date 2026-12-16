"""2단계: 매입 특허 제거 → 세 그룹 라벨링 → EDA (연도별 특허 수, CPC 변화)."""
import numpy as np
import pandas as pd

from common import (GROUPS, G1, GROUP_COLORS, RENAME_DATE, header, label_groups,
                    load_preprocessed, save_fig, save_table, plt)

CPC_DESC = {
    'G02B': '광학 소자·렌즈·도파관', 'G06F': '입력·인터페이스·데이터 처리', 'G06T': '영상 처리·그래픽',
    'H04N': '영상 신호·카메라', 'G09G': '디스플레이 구동 제어', 'H04R': '스피커·마이크',
    'H04S': '입체 음향', 'G06V': '영상 인식', 'H01L': '반도체 소자', 'G02F': '광 제어(액정 등)',
    'H04L': '디지털 전송', 'G06N': 'AI·기계학습', 'H04W': '무선 네트워크', 'G01S': '거리·위치 측정',
    'A61B': '생체 신호 측정', 'H10K': '유기 발광 소자', 'H10H': '무기 발광 소자(LED)',
    'H01Q': '안테나', 'G02C': '안경', 'H05K': '전자 부품 실장',
}


def cpc4(s):
    return sorted({c.strip()[:4] for c in str(s).split(';;') if c.strip() and c != 'nan'})


def main():
    raw = load_preprocessed()
    df, removed = label_groups(raw)

    header('[1] 매입 특허 제거')
    print(f'입력 {len(raw)}건 → 매입 특허 {len(removed)}건 제거 → {len(df)}건')
    print('가장 이른 권리자별:', removed['first_owner'].value_counts().head(6).to_dict())
    save_table(removed[['Display Key', 'Title', 'first_owner', 'Applicants',
                        'Earliest Priority Date', 'Application Date']],
               'purchased_removed.csv', index=False)

    header('[2] 세 그룹')
    counts = df['group'].value_counts().reindex(GROUPS)
    print(counts.to_string())
    print('\n① 인수 확보 기업별:')
    print(df.loc[df['group'] == G1, 'acquired_company'].value_counts().to_string())
    save_table(counts.rename('count').to_frame(), 'group_counts.csv')

    # 그림: 출원연도별 특허 수 (그룹 누적 막대)
    yearly = (df.pivot_table(index='appl_year', columns='group', values='#', aggfunc='count',
                             fill_value=0).reindex(columns=GROUPS, fill_value=0))
    header('[3] 출원연도별 특허 수')
    print(yearly.assign(합계=yearly.sum(axis=1)).T.to_string())
    fig, ax = plt.subplots(figsize=(9, 5))
    bottom = np.zeros(len(yearly))
    for g in GROUPS:
        ax.bar(yearly.index, yearly[g], bottom=bottom, color=GROUP_COLORS[g], label=g,
               width=0.75, edgecolor='white')
        bottom += yearly[g].to_numpy()
    ax.axvline(2021.3, color='gray', ls='--', lw=1)
    ax.text(2021.2, ax.get_ylim()[1] * 0.97, '사명 변경 (2021.10) →', color='gray',
            fontsize=9, va='top', ha='right')
    ax.set_xticks(yearly.index)
    ax.tick_params(axis='x', rotation=45)
    ax.set_xlabel('출원연도')
    ax.set_ylabel('특허 수 (건)')
    ax.set_title(f'출원연도별 특허 수와 세 그룹 구성 (n={len(df):,})')
    ax.legend(frameon=False, loc='upper left')
    save_fig('02_yearly_by_group.png')

    # CPC 서브클래스: 특허를 서브클래스 수만큼 나눠 담아 구간별 합이 100%가 되게
    own = df[df['group'] != G1].copy()
    own['cpc4'] = own['CPC Classifications'].apply(cpc4)
    own = own[own['cpc4'].str.len() > 0]
    own['period'] = np.where(own['appl_year'].between(2017, 2020), '2017–2020',
                             np.where(own['appl_year'].between(2022, 2024), '2022–2024', None))
    own = own.dropna(subset=['period'])
    long = own[['period', 'cpc4']].explode('cpc4')
    long['w'] = long.index.map(1 / own['cpc4'].str.len())
    share = long.groupby(['cpc4', 'period'])['w'].sum().unstack(fill_value=0)
    share = share / own['period'].value_counts() * 100
    share['변화 (%p)'] = share['2022–2024'] - share['2017–2020']
    share['의미'] = share.index.map(lambda c: CPC_DESC.get(c, ''))
    header('[4] CPC 서브클래스 비중 변화 (②③, 2017–2020 → 2022–2024)')
    print('특허당 서브클래스 수:',
          own.groupby('period')['cpc4'].apply(lambda s: round(s.str.len().mean(), 2)).to_dict())
    big = share.reindex(share['변화 (%p)'].abs().sort_values(ascending=False).index).head(8)
    print(big.round(2).to_string())
    save_table(share.sort_values('변화 (%p)').round(3), 'cpc_share_change.csv')

    top = big.sort_values('변화 (%p)')
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh([f'{c}  {CPC_DESC.get(c, "")}' for c in top.index], top['변화 (%p)'],
            color=['#E4572E' if v < 0 else '#17A2A2' for v in top['변화 (%p)']])
    ax.axvline(0, color='k', lw=0.8)
    ax.set_xlabel('비중 변화 (%p)')
    ax.set_title('비중 변화가 큰 CPC 서브클래스 (2017–2020 → 2022–2024)')
    save_fig('02_cpc_share_change.png')


if __name__ == '__main__':
    main()
