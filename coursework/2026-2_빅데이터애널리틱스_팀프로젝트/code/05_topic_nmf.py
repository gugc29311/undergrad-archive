"""5단계 (주 분석): NMF 토픽 모델링 → 시기 비교 → 연도별 추이 → PCA → 추세 연장.

특허 한 건을 여러 토픽의 비중(합 100%)으로 나타내, 군집분석처럼 한 영역에만 넣을 때 생기는
경계 특허 문제를 피한다. 토픽 학습은 4,090건 전체, 시기 비교는 ②·③ 자체 출원 3,989건으로 한다.
"""
import os

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import linregress, t as t_dist
from sklearn.decomposition import NMF, PCA
from sklearn.preprocessing import normalize

from common import (G1, G2, G3, GROUPS, TAB_DIR, build_tfidf, header, load_labeled,
                    save_fig, save_table, plt)

K, SEED, N_BOOT = 8, 0, 2000
# 토픽 이름: 상위 10단어와 그 토픽 비중이 가장 큰 대표 특허 3건의 제목을 함께 보고 붙였다.
# NMF 토픽 순서가 바뀌어도 맞게, 대표 단어의 가중치가 가장 큰 토픽에 이름을 붙인다.
NAME_KEY = [('렌즈·광학 조립', 'len'), ('사용자 상호작용·가상 환경', 'environ'),
            ('반도체·광학 소재 공정', 'semiconductor'), ('이미지 센싱', 'camera'),
            ('광원·도파관', 'waveguid'), ('오디오·신호', 'audio'),
            ('디스플레이·시선 추적', 'gaze'), ('무선 통신·데이터 처리', 'wireless')]
OPTICS = ['렌즈·광학 조립', '광원·도파관', '디스플레이·시선 추적']     # 광학 묶음
WIRELESS, INTERACT = '무선 통신·데이터 처리', '사용자 상호작용·가상 환경'


def fit_nmf(X, k, init='nndsvda', seed=SEED, **kw):
    """W·H 크기를 H 행 길이 1로 맞춘 뒤, 특허별 토픽 비중 S (행 합 1)."""
    m = NMF(n_components=k, init=init, max_iter=kw.pop('max_iter', 800), random_state=seed, **kw)
    W = m.fit_transform(X)
    H = m.components_
    scale = np.linalg.norm(H, axis=1)
    H, W = H / scale[:, None], W * scale
    S = W / np.clip(W.sum(axis=1, keepdims=True), 1e-12, None)
    return S, H, m


def npmi(B, p_word, top):
    n = B.shape[0]
    vals = []
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            a, b = top[i], top[j]
            p_ab = B[:, a].multiply(B[:, b]).sum() / n
            vals.append(-1.0 if p_ab == 0 else np.log(p_ab / (p_word[a] * p_word[b])) / -np.log(p_ab))
    return np.mean(vals)


def topic_k_selection(X):
    header('[1] 토픽 수 k: 재구성 오차와 토픽 품질 지표')
    B = (X > 0).astype(float).tocsc()
    p_word = np.asarray(B.sum(axis=0)).ravel() / X.shape[0]
    base = np.linalg.norm(X.toarray())
    rows = []
    for k in range(4, 17):
        _, H, m = fit_nmf(X, k)
        row = {'k': k, '재구성 오차': m.reconstruction_err_, 'R(k)': m.reconstruction_err_ / base}
        if k >= 6:
            tops = [h.argsort()[::-1][:10] for h in H]
            sims = []
            for s in (1, 2, 3):
                _, H2, _ = fit_nmf(X, k, init='random', seed=s)
                Cs = normalize(H) @ normalize(H2).T
                r, c = linear_sum_assignment(-Cs)
                sims.append(Cs[r, c].mean())
            row.update({'일관성 (NPMI)': np.mean([npmi(B, p_word, t) for t in tops]),
                        '중복 없음': len(set(np.concatenate(tops))) / (10 * k),
                        '안정성': np.mean(sims)})
        rows.append(row)
    ktab = pd.DataFrame(rows)
    print(ktab.round(3).to_string(index=False))
    print('→ 재구성 오차는 꺾이는 점 없이 줄고, 세 품질 지표는 모두 k=8에서 가장 높다')
    save_table(ktab.round(4), 'nmf_k_selection.csv', index=False)

    q = ktab.dropna()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(ktab['k'], ktab['재구성 오차'], 'o-')
    axes[0].set_title('재구성 오차 (꺾이는 점 없음)')
    for col, mk in [('일관성 (NPMI)', 'o-'), ('중복 없음', 's-'), ('안정성', '^-')]:
        axes[1].plot(q['k'], q[col], mk, label=col)
    axes[1].set_title('토픽 품질 지표')
    axes[1].legend(frameon=False)
    for a in axes:
        a.axvline(K, color='orange', ls='--')
        a.set_xlabel('토픽 수 k')
    save_fig('05_nmf_k_selection.png')


def compare(Smat, labels, g):
    """그룹별 평균 비중, ③−②, 부트스트랩 95% 신뢰구간, 판정."""
    res = pd.DataFrame({grp: Smat[g == grp].mean(axis=0) * 100 for grp in GROUPS}, index=labels)
    res['③−② (%p)'] = res[G3] - res[G2]
    rng = np.random.default_rng(SEED)
    i2, i3 = np.where(g == G2)[0], np.where(g == G3)[0]
    boot = np.array([Smat[rng.choice(i3, len(i3))].mean(0) - Smat[rng.choice(i2, len(i2))].mean(0)
                     for _ in range(N_BOOT)]) * 100
    res['95% 하한'] = np.percentile(boot, 2.5, axis=0)
    res['95% 상한'] = np.percentile(boot, 97.5, axis=0)
    d = res['③−② (%p)']
    ci_out = (res['95% 하한'] > 0) | (res['95% 상한'] < 0)
    big = d.abs() >= 3
    res['판정'] = np.where(ci_out & big & (d > 0), '확장',
                  np.where(ci_out & big & (d < 0), '상대적 축소',
                  np.where(ci_out, '유지 (3%p 기준 미달)', '유지 (CI가 0 포함)')))
    return res


def main():
    df = load_labeled()
    X, vocab = build_tfidf(df['abstract_final'])
    g = df['group'].to_numpy()
    year = df['appl_year'].to_numpy()
    own = g != G1

    topic_k_selection(X)

    # ── 토픽 8개 ────────────────────────────────────────────
    S, H, m = fit_nmf(X, K)
    widx = {w: i for i, w in enumerate(vocab)}
    names = [None] * K
    for nm, w in NAME_KEY:
        t = int(np.argmax(H[:, widx[w]]))
        assert names[t] is None, f'토픽 {t} 이름 충돌'
        names[t] = nm
    TN = names
    header(f'[2] NMF k={K} 토픽 (반복 {m.n_iter_}회, 재구성 오차 {m.reconstruction_err_:.4f})')
    rows = []
    for t in range(K):
        reps = S[:, t].argsort()[::-1][:3]
        rows.append({'토픽': f'T{t}', '이름': TN[t],
                     '상위 10단어': ', '.join(vocab[H[t].argsort()[::-1][:10]]),
                     '주 토픽 특허 수': int((S.argmax(1) == t).sum()),
                     '평균 비중 (%)': round(S[:, t].mean() * 100, 1),
                     '대표 특허': ' / '.join(f"{df.loc[i, 'Display Key']} {df.loc[i, 'Title'][:60]}"
                                         for i in reps)})
    topics = pd.DataFrame(rows)
    for _, r in topics.iterrows():
        print(f"{r['토픽']} {r['이름']:<14} 주 토픽 {r['주 토픽 특허 수']:>3}건 · {r['평균 비중 (%)']:>4}%"
              f" | {r['상위 10단어']}")
    mixed = (S.max(axis=1) < 0.5).mean() * 100
    print(f'가장 큰 토픽의 비중도 50% 미만인 특허: {mixed:.1f}% → 한 영역에만 넣으면 정보를 잃는다')
    save_table(topics, 'nmf_topics.csv', index=False)

    # ── ② → ③ 비교 ─────────────────────────────────────────
    header('[3] 그룹별 토픽 비중 (판정: 95% CI가 0 제외 + |③−②| ≥ 3%p)')
    share = compare(S, TN, g).sort_values('③−② (%p)', ascending=False)
    print(share.round(2).to_string())
    save_table(share.round(3), 'nmf_group_share.csv')

    ti = {n: i for i, n in enumerate(TN)}
    opt = S[:, [ti[n] for n in OPTICS]].sum(axis=1)
    header('[4] 광학 묶음 (렌즈 + 광원·도파관 + 디스플레이·시선)')
    bundle = compare(opt[:, None], ['광학 묶음'], g)
    print(bundle.round(2).to_string())
    print('\nk를 줄이면 NMF가 직접 합치는 토픽 (k=8 토픽과 코사인 유사도 ≥ 0.3):')
    for k in (4, 5, 6):
        _, Hk, _ = fit_nmf(X, k)
        t = int(np.argmax(Hk[:, widx['waveguid']]))
        sims = Hk[t] @ H.T
        print(f'  k={k}: ' + ' + '.join(f'{TN[j]}({sims[j]:.2f})' for j in sims.argsort()[::-1] if sims[j] >= 0.3))

    fig, ax = plt.subplots(figsize=(8, 4.8))
    s_ = share.sort_values('③−② (%p)')
    err = np.vstack([s_['③−② (%p)'] - s_['95% 하한'], s_['95% 상한'] - s_['③−② (%p)']])
    colors = ['#17A2A2' if v == '확장' else '#E4572E' if v == '상대적 축소' else '#9a9a9a' for v in s_['판정']]
    ax.barh(s_.index, s_['③−② (%p)'], xerr=err, color=colors, capsize=3)
    for v in (-3, 3):
        ax.axvline(v, color='orange', ls=':')
    ax.axvline(0, color='k', lw=0.8)
    ax.set_xlabel('③ Meta 시기 - ② Facebook 시기 (%p), 막대 = 95% 부트스트랩 CI')
    ax.set_title('Facebook 시기 → Meta 시기 토픽 비중 변화 (점선 = ±3%p 판정선)')
    save_fig('05_nmf_group_share_diff.png')

    # ── 토픽 가중 건수 ─────────────────────────────────────
    header('[5] 연평균 토픽 가중 건수 (②·③, 2017–2020 → 2022–2024)')
    cols = TN + ['광학 묶음']
    Y = pd.DataFrame(np.column_stack([S[own], opt[own]]), columns=cols)
    Y['연도'] = year[own]
    cnt = Y.groupby('연도')[cols].sum()
    cnt['전체 특허 수'] = Y.groupby('연도').size()
    a, b = cnt.loc[2017:2020].mean(), cnt.loc[2022:2024].mean()
    wc = pd.DataFrame({'2017–2020 연평균': a, '2022–2024 연평균': b, '배수': b / a})
    print(wc.round(2).to_string())
    save_table(wc.round(3), 'nmf_weighted_count.csv')

    # ── 연도별 비중 ────────────────────────────────────────
    yearly = Y.groupby('연도')[cols].mean().loc[2015:2024] * 100
    yearly['연결·상호작용'] = yearly[WIRELESS] + yearly[INTERACT]
    header('[6] 연도별 평균 토픽 비중 (②·③, %)')
    print(yearly[['광학 묶음', WIRELESS, INTERACT]].round(1).T.to_string())
    save_table(yearly.round(3), 'nmf_yearly_share.csv')

    # ── PCA: 연도별 포트폴리오 이동 ─────────────────────────
    header('[7] PCA: 연도별 평균 토픽 비중 (10개 연도 × 8개 토픽)')
    P = yearly[TN]
    pca = PCA(n_components=2).fit(P)
    Zp = pca.transform(P)
    load = pd.DataFrame(pca.components_.T, index=TN, columns=['PC1', 'PC2'])
    if load.loc[WIRELESS, 'PC1'] < 0:
        Zp[:, 0] *= -1; load['PC1'] *= -1
    if load.loc[INTERACT, 'PC2'] < 0:
        Zp[:, 1] *= -1; load['PC2'] *= -1
    pcs = pd.DataFrame(Zp, index=P.index, columns=['PC1', 'PC2'])
    move = np.linalg.norm(np.diff(Zp, axis=0), axis=1)
    pcs['전년 대비 이동'] = np.r_[np.nan, move]
    print('설명 비율:', pca.explained_variance_ratio_.round(3),
          f'| PC1과 연도의 상관: {np.corrcoef(pcs.index, pcs["PC1"])[0, 1]:.2f}')
    print(load.round(3).to_string())
    print(pcs.round(1).T.to_string())
    save_table(pcs.round(3), 'nmf_pca_scores.csv')

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot(pcs.PC1, pcs.PC2, '-', color='gray', alpha=0.5)
    sc = ax.scatter(pcs.PC1, pcs.PC2, c=pcs.index, cmap='viridis', s=70, zorder=3)
    for y_, r in pcs.iterrows():
        ax.annotate(str(y_), (r.PC1, r.PC2), xytext=(5, 5), textcoords='offset points')
    f = 0.8 * np.abs(Zp).max() / np.abs(load.values).max()
    for n, (lx, ly) in load.iterrows():
        ax.arrow(0, 0, lx * f, ly * f, color='tab:red', alpha=0.5, head_width=0.4)
        if np.hypot(lx, ly) > 0.4:      # 많이 실린 토픽만 이름 표시
            ax.text(lx * f * 1.08, ly * f * 1.08, n, color='tab:red', fontsize=8,
                    ha='left' if lx > 0 else 'right')
    ax.axhline(0, color='k', lw=0.5); ax.axvline(0, color='k', lw=0.5)
    ax.set_xlim(-14, 14)
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
    ax.set_title('연도별 토픽 구성의 이동 (PCA, 2015–2024)')
    plt.colorbar(sc, label='출원연도')
    save_fig('05_nmf_pca_trajectory.png')

    # ── 추세와 2027년 연장 (OLS, 2017–2024) ────────────────
    header('[8] 연도별 비중 추세 (OLS, 2017–2024)와 2027년 연장')
    xs = np.arange(2017, 2025)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.axvspan(2024.5, 2027.5, color='#F2F2F2', zorder=0)
    rows = []
    for col, color, extend in [('광학 묶음', '#E4572E', False), (INTERACT, '#1F3A68', True),
                               (WIRELESS, '#17A2A2', True)]:
        y = yearly.loc[2017:2024, col].to_numpy()
        lr = linregress(xs, y)
        ax.plot(yearly.index, yearly[col], 'o-', color=color, label=col, zorder=3)
        row = {'영역': col, '기울기 (%p/년)': lr.slope, 'R²': lr.rvalue ** 2, 'p': lr.pvalue}
        if extend:
            xf = np.arange(2024, 2028)
            yf = lr.intercept + lr.slope * xf
            n = len(xs)
            s = np.sqrt(((y - (lr.intercept + lr.slope * xs)) ** 2).sum() / (n - 2))
            se = s * np.sqrt(1 + 1 / n + (xf - xs.mean()) ** 2 / ((xs - xs.mean()) ** 2).sum())
            tq = t_dist.ppf(0.975, n - 2)
            ax.plot(xf, yf, '--', color=color, zorder=2)
            ax.fill_between(xf, yf - tq * se, yf + tq * se, color=color, alpha=0.12, lw=0)
            ax.text(2027.1, yf[-1] + (0.9 if col == WIRELESS else -0.9), f'{yf[-1]:.0f}%',
                    color=color, va='center', fontweight='bold')
            row.update({'2027 연장 (%)': yf[-1], '95% 예측구간': f'{yf[-1] - tq * se[-1]:.1f}~{yf[-1] + tq * se[-1]:.1f}'})
        rows.append(row)
    trend = pd.DataFrame(rows).set_index('영역')
    print(trend.round(3).to_string())
    print('광학 묶음은 2021년부터 29~31%로 평평해 직선 연장에서 뺐다')
    save_table(trend.round(4), 'nmf_trend_extension.csv')
    ax.axvline(2021.8, color='gray', ls=':', lw=1)
    ax.text(2021.9, 3, '사명 변경', color='gray', fontsize=8)
    ax.set_xlim(2014.6, 2027.8); ax.set_ylim(0, 55)
    ax.set_xlabel('출원연도'); ax.set_ylabel('연도별 평균 토픽 비중 (%)')
    ax.set_title('광학 묶음은 2019년에 크게 줄고, 무선 통신·상호작용은 꾸준히 늘었다\n'
                 '(점선·색 띠 = 2017–2024 OLS 추세 연장과 95% 예측구간)')
    ax.legend(loc='upper right', frameon=False)
    save_fig('05_nmf_yearly_trend.png')

    # ── 강건성: k를 바꿔도 결론이 같나 ──────────────────────
    header('[9] 토픽 수 k별 ③−② (%p)')
    keys = {WIRELESS: 'wireless', INTERACT: 'environ'}
    rob = []
    for k in [6, 7, 8, 9, 10, 12]:
        Sk, Hk, _ = fit_nmf(X, k)
        row = {'k': k}
        for lab, w in keys.items():
            t = int(np.argmax(Hk[:, widx[w]]))
            row[lab] = (Sk[g == G3, t].mean() - Sk[g == G2, t].mean()) * 100
        rob.append(row)
    rob = pd.DataFrame(rob).set_index('k')
    print(rob.round(2).T.to_string())
    save_table(rob.round(3), 'nmf_robustness_k.csv')

    # ── 인수 기업이 가져온 토픽 ─────────────────────────────
    header('[10] ① 인수 기업별 평균 토픽 비중 (%)')
    acq = pd.DataFrame(S[g == G1] * 100, columns=TN)
    acq['기업'] = df.loc[g == G1, 'acquired_company'].to_numpy()
    acq_mean = acq.groupby('기업')[TN].mean()
    acq_mean.insert(0, '특허 수', acq.groupby('기업').size())
    acq_mean['가장 큰 토픽'] = acq_mean[TN].idxmax(axis=1)
    acq_mean = acq_mean.sort_values('특허 수', ascending=False)
    print(acq_mean[['특허 수', '가장 큰 토픽']].join(acq_mean[TN].max(axis=1).round(1).rename('비중')).head(6).to_string())
    save_table(acq_mean.round(2), 'nmf_acquired_company_topics.csv')

    # ── 교차 확인: 합의 군집 영역과 대응 ────────────────────
    path = os.path.join(TAB_DIR, 'clusters_consensus_k8.csv')
    if os.path.exists(path):
        cons = pd.read_csv(path)
        assert (cons['#'].to_numpy() == df['#'].to_numpy()).all()
        ct = pd.crosstab(pd.Series(np.array(TN)[S.argmax(1)], name='NMF 주 토픽'),
                         cons['area_consensus'].to_numpy(), normalize='index') * 100
        header('[11] NMF 주 토픽(행) × 합의 군집 영역(열), 행 기준 %')
        print(ct.round(0).astype(int).to_string())
        save_table(ct.round(1), 'nmf_vs_consensus.csv')

    out = pd.concat([df[['#', 'Display Key', 'group', 'appl_year']].reset_index(drop=True),
                     pd.DataFrame(S, columns=TN).round(4)], axis=1)
    save_table(out, 'nmf_doc_topics.csv', index=False)


if __name__ == '__main__':
    main()
