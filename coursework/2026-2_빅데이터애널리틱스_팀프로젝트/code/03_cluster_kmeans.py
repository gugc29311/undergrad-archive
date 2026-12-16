"""3단계: TF-IDF → TruncatedSVD(LSI, 100차원) → K-means로 기술 영역(군집) 9개 도출.

결과 파일: results/tables/clusters_kmeans_k9.csv (특허별 군집 번호)
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import normalize

from common import (GROUPS, G2, G3, GROUP_COLORS, build_tfidf, header, load_labeled,
                    save_fig, save_table, plt)

N_COMP, K, N_INIT, SEED = 100, 9, 10, 42
# 영역 이름: 군집별 대표 단어·구별 단어·상위 CPC·대표 특허를 보고 붙였다
NAMES = {
    0: '기구·웨어러블 하드웨어', 1: '오디오·공간 음향', 2: '픽셀·센서 회로와 신호 처리',
    3: '사용자 상호작용·가상 환경', 4: '무선 통신', 5: '광원·도파관 광학',
    6: '렌즈·광학 조립', 7: '카메라·3D 재구성', 8: '반도체·광학 소재 공정',
}
# 군집 번호는 실행 환경에 따라 바뀔 수 있어, 이름은 구별 단어로 찾아 붙인다
NAME_KEY = {'기구·웨어러블 하드웨어': 'strap', '오디오·공간 음향': 'acoust',
            '픽셀·센서 회로와 신호 처리': 'photodiod', '사용자 상호작용·가상 환경': 'avatar',
            '무선 통신': 'wireless', '광원·도파관 광학': 'waveguid', '렌즈·광학 조립': 'len',
            '카메라·3D 재구성': 'camera', '반도체·광학 소재 공정': 'etch'}


def name_clusters(X, vocab, labels):
    """구별 단어(전체 대비 평균 TF-IDF 배수)가 가장 큰 군집에 이름을 붙인다."""
    widx = {w: i for i, w in enumerate(vocab)}
    overall = np.asarray(X.mean(axis=0)).ravel()
    lift = np.vstack([np.asarray(X[labels == c].mean(axis=0)).ravel() / overall
                      for c in range(K)])
    names = {}
    for nm, w in NAME_KEY.items():
        c = int(np.argmax(lift[:, widx[w]]))
        assert c not in names, f'군집 {c} 이름 충돌'
        names[c] = nm
    return names, lift


def main():
    df = load_labeled()
    X, vocab = build_tfidf(df['abstract_final'])
    g = df['group'].to_numpy()
    header('[1] TF-IDF · SVD')
    print(f'TF-IDF: {X.shape[0]}문서 × {X.shape[1]}단어, 0 비율 {100 * (1 - X.nnz / np.prod(X.shape)):.1f}%')
    probe = TruncatedSVD(n_components=300, random_state=SEED).fit(X)
    cum = np.cumsum(probe.explained_variance_ratio_)
    print('누적 설명 분산:', {n: f'{cum[n - 1] * 100:.1f}%' for n in (50, 100, 150, 200, 300)})
    Z = normalize(TruncatedSVD(n_components=N_COMP, random_state=SEED).fit_transform(X))

    header('[2] 군집 수 k 비교')
    rows = []
    for k in range(5, 16):
        km = KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit(Z)
        sizes = np.bincount(km.labels_)
        rows.append({'k': k, 'inertia': km.inertia_, 'silhouette': silhouette_score(Z, km.labels_),
                     'min_size': sizes.min(), 'max_size': sizes.max()})
    ktab = pd.DataFrame(rows)
    print(ktab.round(4).to_string(index=False))
    save_table(ktab.round(4), 'kmeans_k_selection.csv', index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(range(1, 301), cum * 100)
    axes[0].axvline(N_COMP, color='gray', ls='--')
    axes[0].set_xlabel('SVD 차원 수'); axes[0].set_ylabel('누적 설명 분산 (%)')
    axes[0].set_title(f'SVD 차원 수 (선택 {N_COMP}, {cum[N_COMP - 1] * 100:.1f}%)')
    axes[1].plot(ktab['k'], ktab['silhouette'], 'o-', color='#eb6834')
    axes[1].axvline(K, color='gray', ls='--')
    axes[1].set_xlabel('군집 수 k'); axes[1].set_ylabel('실루엣 점수')
    axes[1].set_title('k별 실루엣 (k=9: 양옆보다 높은 봉우리)')
    save_fig('03_kmeans_svd_k_selection.png')

    header(f'[3] 최종 K={K}')
    km = KMeans(n_clusters=K, n_init=N_INIT, random_state=SEED).fit(Z)
    lab = km.labels_
    print(f'실루엣 {silhouette_score(Z, lab):.4f}')
    aris = [adjusted_rand_score(lab, KMeans(n_clusters=K, n_init=N_INIT, random_state=s).fit_predict(Z))
            for s in range(5)]
    print('시드 0~4와 일치도(ARI):', [round(a, 3) for a in aris], '→ 평균', round(np.mean(aris), 3))

    names, lift = name_clusters(X, vocab, lab)
    overall_rows = []
    for c in range(K):
        idx = lab == c
        mean = np.asarray(X[idx].mean(axis=0)).ravel()
        dist = lift[c].copy()
        dist[np.asarray((X[idx] > 0).sum(axis=0)).ravel() < 20] = 0   # 드문 단어 제외
        overall_rows.append({'영역': names[c], '건수': int(idx.sum()),
                             '비중 (%)': round(idx.mean() * 100, 1),
                             '대표 단어': ', '.join(vocab[mean.argsort()[::-1][:6]]),
                             '구별 단어': ', '.join(vocab[dist.argsort()[::-1][:5]])})
    areas = pd.DataFrame(overall_rows).sort_values('건수', ascending=False)
    print(areas.to_string(index=False))
    save_table(areas, 'kmeans_areas.csv', index=False)

    header('[4] 그룹별 비중과 ③−② 부트스트랩 95% 신뢰구간 (2,000회)')
    named = np.array([names[c] for c in lab])
    order = list(NAMES.values())
    share = pd.DataFrame({grp: pd.Series(named[g == grp]).value_counts(normalize=True)
                          .reindex(order, fill_value=0) * 100 for grp in GROUPS})
    share['③−② (%p)'] = share[G3] - share[G2]
    rng = np.random.default_rng(SEED)
    i2, i3 = np.where(g == G2)[0], np.where(g == G3)[0]
    onehot = (named[:, None] == np.array(order)[None, :]).astype(float)
    boot = np.array([onehot[rng.choice(i3, len(i3))].mean(0) - onehot[rng.choice(i2, len(i2))].mean(0)
                     for _ in range(2000)]) * 100
    share['95% 하한'] = np.percentile(boot, 2.5, axis=0)
    share['95% 상한'] = np.percentile(boot, 97.5, axis=0)
    share = share.sort_values('③−② (%p)', ascending=False)
    print(share.round(1).to_string())
    save_table(share.round(2), 'kmeans_group_share.csv')

    fig, ax = plt.subplots(figsize=(10, 5))
    y = np.arange(K)
    s_ = share.iloc[::-1]
    for i, grp in enumerate(GROUPS):
        ax.barh(y + (1 - i) * 0.26, s_[grp], height=0.24, color=GROUP_COLORS[grp], label=grp)
    ax.set_yticks(y); ax.set_yticklabels(s_.index)
    ax.set_xlabel('그룹 안 비중 (%)')
    ax.set_title('K-means 기술 영역 9개의 그룹별 비중 (위로 갈수록 Meta 시기에 커진 영역)')
    ax.legend(frameon=False, loc='lower right')
    save_fig('03_kmeans_group_share.png')

    save_table(pd.DataFrame({'#': df['#'], 'cluster_k9': lab, 'area_k9': named}),
               'clusters_kmeans_k9.csv', index=False)


if __name__ == '__main__':
    main()
