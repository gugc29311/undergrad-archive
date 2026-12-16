"""4단계: 합의 군집으로 기술 영역 안정화 (K-means 100회 → 함께 묶인 비율 → 계층적 군집 8개).

K-means 한 번의 결과는 시드에 따라 달라져서(ARI 0.656), 100번 돌려 늘 함께 묶이는 특허끼리 다시 묶는다.
결과 파일: results/tables/clusters_consensus_k8.csv
"""
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import normalize

from common import (GROUPS, G2, G3, GROUP_COLORS, build_tfidf, header, load_labeled,
                    save_fig, save_table, plt)

N_COMP, K_BASE, N_RUNS, K_FINAL, SEED = 100, 9, 100, 8, 42
# 이름 규칙: 구별 단어·CPC·대표 특허로 후보를 정하고, 두 번째 기술이 20% 이상이면 이름에 넣었다
NAME_KEY = {'카메라·디스플레이 영상 처리': 'camera', '반도체·광학 소재와 제조 공정': 'etch',
            '사용자 상호작용·가상 환경': 'avatar', '렌즈·광학 소자': 'len',
            '도파관·광원 광학': 'waveguid', '기구·웨어러블 하드웨어': 'strap',
            '무선 통신·컴퓨팅 시스템': 'wireless', '오디오·생체신호 센싱': 'acoust'}


def coassociation(Z, seeds, k=K_BASE):
    """두 특허가 몇 %의 실행에서 같은 군집에 들어갔는지 (4,090 × 4,090)."""
    H = np.hstack([np.eye(k, dtype=np.float32)[KMeans(n_clusters=k, n_init=1, random_state=s).fit_predict(Z)]
                   for s in seeds])
    return (H @ H.T) / len(seeds)


def consensus_cut(C, k):
    return AgglomerativeClustering(n_clusters=k, metric='precomputed',
                                   linkage='average').fit_predict(1.0 - C)


def cohesion(C, lab, k):
    """특허마다 각 영역의 특허들과 평균적으로 함께 묶인 비율."""
    onehot = np.eye(k, dtype=np.float32)[lab]
    return (C @ onehot) / onehot.sum(axis=0)


def main():
    df = load_labeled()
    X, vocab = build_tfidf(df['abstract_final'])
    g = df['group'].to_numpy()
    Z = normalize(TruncatedSVD(n_components=N_COMP, random_state=SEED).fit_transform(X))
    single = KMeans(n_clusters=K_BASE, n_init=10, random_state=SEED).fit_predict(Z)

    C = coassociation(Z, range(N_RUNS))
    header('[1] 합의 결과를 k개로 나눴을 때')
    rows = []
    for k in range(6, 13):
        lab = consensus_cut(C, k)
        own = cohesion(C, lab, k)[np.arange(len(df)), lab]
        sizes = np.bincount(lab)
        rows.append({'k': k, '가장 작은 영역': sizes.min(), '50건 미만 영역 수': int((sizes < 50).sum()),
                     '평균 합의 정도': round(float(own.mean()), 3),
                     '합의 0.5 미만 (%)': round(float((own < 0.5).mean() * 100), 1),
                     '영역 크기': sorted(sizes.tolist(), reverse=True)})
    ktab = pd.DataFrame(rows)
    print(ktab.to_string(index=False))
    print('→ 8개까지는 영역이 의미 있게 나뉘고, 9개부터는 50건 미만 조각만 생긴다')
    save_table(ktab, 'consensus_k_selection.csv', index=False)

    lab = consensus_cut(C, K_FINAL)
    lab_b = consensus_cut(coassociation(Z, range(100, 200)), K_FINAL)
    header(f'[2] 최종 {K_FINAL}개 영역의 재현성')
    print(f'다른 시드 100개로 다시 만든 합의 군집과 일치도(ARI): {adjusted_rand_score(lab, lab_b):.3f}')
    print(f'(참고) K-means 한 번 실행의 시드 간 일치도: 0.656')

    M = cohesion(C, lab, K_FINAL)
    own = M[np.arange(len(df)), lab]
    boundary = own < 0.5
    print(f'두 영역에 걸친 경계 특허(합의 정도 0.5 미만): {boundary.sum()}건 ({boundary.mean() * 100:.1f}%)')

    # 이름 붙이기: 구별 단어(전체 대비 평균 TF-IDF 배수)가 가장 큰 영역
    widx = {w: i for i, w in enumerate(vocab)}
    overall = np.asarray(X.mean(axis=0)).ravel()
    lift = np.vstack([np.asarray(X[lab == c].mean(axis=0)).ravel() / overall for c in range(K_FINAL)])
    names = {}
    for nm, w in NAME_KEY.items():
        c = int(np.argmax(lift[:, widx[w]]))
        assert c not in names, f'영역 {c} 이름 충돌'
        names[c] = nm
    named = np.array([names[c] for c in lab])

    header('[3] 영역별 건수 · 합의 정도 · 구별 단어')
    rows = []
    for c in range(K_FINAL):
        idx = lab == c
        dist = lift[c].copy()
        dist[np.asarray((X[idx] > 0).sum(axis=0)).ravel() < 20] = 0
        rows.append({'영역': names[c], '건수': int(idx.sum()),
                     '평균 합의 정도': round(float(own[idx].mean()), 3),
                     '경계 특허 (%)': round(float(boundary[idx].mean() * 100), 1),
                     '구별 단어': ', '.join(vocab[dist.argsort()[::-1][:6]])})
    areas = pd.DataFrame(rows).sort_values('건수', ascending=False)
    print(areas.to_string(index=False))
    save_table(areas, 'consensus_areas.csv', index=False)
    print('\nK-means 9개 영역(행) → 합의 군집 8개 영역(열)')
    print(pd.crosstab(single, named).to_string())

    header('[4] 그룹별 비중과 ③−②')
    order = list(NAME_KEY)
    share = pd.DataFrame({grp: pd.Series(named[g == grp]).value_counts(normalize=True)
                          .reindex(order, fill_value=0) * 100 for grp in GROUPS})
    share['③−② (%p)'] = share[G3] - share[G2]
    n2, n3 = (g == G2).sum(), (g == G3).sum()
    rng = np.random.default_rng(SEED)
    sim = (rng.multinomial(n3, share[G3] / 100, size=1000) / n3
           - rng.multinomial(n2, share[G2] / 100, size=1000) / n2) * 100
    share['95% 하한'] = np.percentile(sim, 2.5, axis=0)
    share['95% 상한'] = np.percentile(sim, 97.5, axis=0)
    core = ~boundary
    share['경계 특허 제외'] = [((named[core & (g == G3)] == a).mean() - (named[core & (g == G2)] == a).mean()) * 100
                         for a in order]
    share = share.sort_values('③−② (%p)', ascending=False)
    print(share.round(1).to_string())
    save_table(share.round(2), 'consensus_group_share.csv')

    fig, ax = plt.subplots(figsize=(10, 5))
    y = np.arange(K_FINAL)
    s_ = share.iloc[::-1]
    for i, grp in enumerate(GROUPS):
        ax.barh(y + (1 - i) * 0.26, s_[grp], height=0.24, color=GROUP_COLORS[grp], label=grp)
    ax.set_yticks(y); ax.set_yticklabels(s_.index)
    ax.set_xlabel('그룹 안 비중 (%)')
    ax.set_title('합의 군집 8개 영역의 그룹별 비중 (위로 갈수록 Meta 시기에 커진 영역)')
    ax.legend(frameon=False, loc='lower right')
    save_fig('04_consensus_group_share.png')

    save_table(pd.DataFrame({'#': df['#'], 'area_consensus': named, 'cohesion': own.round(3),
                             'boundary': boundary}), 'clusters_consensus_k8.csv', index=False)


if __name__ == '__main__':
    main()
