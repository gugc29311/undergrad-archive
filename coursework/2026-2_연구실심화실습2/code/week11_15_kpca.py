"""11~15주차: Kernel PCA의 원리, 커널·parameter 비교, PCA와의 비교, SECOM 적용.

실행: python week11_15_kpca.py
그림은 ../results/figures/ 에 저장된다.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA, KernelPCA
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import euclidean_distances

from common import header, save_fig, load_secom_raw, preprocess_secom

np.set_printoptions(precision=3, suppress=True)

# 12~14주차 공통 데이터: 반지름 1인 Class A, 반지름 2인 Class B
X = np.array([[1, 0], [0, 1], [-1, 0], [0, -1],
              [2, 0], [0, 2], [-2, 0], [0, -2]], dtype=float)
labels = np.array(['A'] * 4 + ['B'] * 4)
colors = ['tab:blue'] * 4 + ['tab:red'] * 4

# 2차 다항 커널 (x'y)^2 — Φ(x) = (x1², √2 x1x2, x2²)
POLY = dict(kernel='poly', degree=2, gamma=1, coef0=0)


# ============================================================
# 11주차: Kernel Matrix와 Centered Kernel Matrix
# ============================================================
header('11주차 | 선형 커널 k(x,y) = x\'y,  x1=(1,0), x2=(1,1), x3=(0,1)')
P = np.array([[1, 0], [1, 1], [0, 1]], dtype=float)
K = P @ P.T
n = len(P)
one_n = np.full((n, n), 1 / n)
K_c = K - one_n @ K - K @ one_n + one_n @ K @ one_n
print('K =\n', K)
print('행 평균:', K.mean(1), ' 전체 평균:', round(K.mean(), 3))
print('Centered K x 9 =\n', np.round(K_c * 9).astype(int))

lam, alpha = np.linalg.eigh(K_c)
order = np.argsort(lam)[::-1]
lam, alpha = lam[order], alpha[:, order]
print('Centered K 고유값:', lam)
proj_kpca = alpha[:, :2] * np.sqrt(np.clip(lam[:2], 0, None))
proj_pca = PCA(2).fit_transform(P)
print('KPCA 사영(고유벡터 x √λ):\n', proj_kpca)
print('PCA 사영과 크기 일치:', np.allclose(np.abs(proj_kpca), np.abs(proj_pca)))


# ============================================================
# 12주차: PCA vs Kernel PCA (2차 다항 커널)
# ============================================================
header('12주차 | PCA vs KPCA (poly, d=2)')
Z_pca = PCA(n_components=2).fit_transform(X)
kpca = KernelPCA(n_components=2, **POLY)
Z_kpca = kpca.fit_transform(X)
print(f'{"점":<9}{"클래스":<5}{"PCA PC1":>9}{"PCA PC2":>9}{"KPCA PC1":>10}{"KPCA PC2":>10}')
for i in range(len(X)):
    print(f'{str(tuple(X[i].astype(int))):<10}{labels[i]:<6}'
          f'{Z_pca[i, 0]:>8.3f}{Z_pca[i, 1]:>9.3f}{Z_kpca[i, 0]:>10.3f}{Z_kpca[i, 1]:>10.3f}')
print('KPCA 고유값:', np.round(kpca.eigenvalues_, 3))

# 손계산 확인: 합 방향 (x1² + x2²)/√2 에서 평균을 뺀 값
s = (X ** 2).sum(1) / np.sqrt(2)
print('(x1²+x2²)/√2 - 평균:', np.round(s - s.mean(), 3))


# ============================================================
# 13주차: RBF γ와 커널 종류에 따른 변화
# ============================================================
header('13주차 | RBF γ = 0.1, 0.5, 2.0 vs poly d=2')
settings = [('rbf', dict(gamma=0.1), 'RBF γ=0.1'),
            ('rbf', dict(gamma=0.5), 'RBF γ=0.5'),
            ('rbf', dict(gamma=2.0), 'RBF γ=2.0'),
            ('poly', dict(degree=2, gamma=1, coef0=0), 'poly d=2')]

print(f'{"설정":<11}{"λ1":>7}{"λ2":>7}{"λ3":>7}{"λ4":>7}{"λ4/λ1":>8}{"B/A 반경비":>11}')
fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
for ax, (k, kw, title) in zip(axes, settings):
    m = KernelPCA(n_components=4, kernel=k, **kw).fit(X)
    lam4 = np.zeros(4)
    lam4[:len(m.eigenvalues_)] = m.eigenvalues_
    Z = m.transform(X)[:, :2]
    r = np.linalg.norm(Z, axis=1)
    ratio = r[4:].mean() / r[:4].mean()
    print(f'{title:<11}' + ''.join(f'{v:>7.3f}' for v in lam4) + f'{lam4[3] / lam4[0]:>8.2f}{ratio:>11.3f}')
    ax.scatter(Z[:, 0], Z[:, 1], c=colors, s=40)
    ax.set_title(title); ax.set_xlabel('PC1'); ax.set_ylabel('PC2')
    ax.axhline(0, lw=0.5, c='gray'); ax.grid(alpha=0.3)
plt.tight_layout()
save_fig('week13_kernel_parameter_comparison.png')


# ============================================================
# 14주차: PCA와 KPCA 비교
# ============================================================
header('14주차 | PCA vs KPCA 설명 분산')
pca = PCA(n_components=2).fit(X)
print('PCA  고유값:', np.round(pca.explained_variance_, 3),
      ' 비율:', np.round(pca.explained_variance_ratio_ * 100, 1), '%')
lam_k = kpca.eigenvalues_
print('KPCA 고유값:', np.round(lam_k, 3),
      ' 비율:', np.round(lam_k / lam_k.sum() * 100, 1), '%')
print('KPCA PC2  A:', np.round(Z_kpca[:4, 1], 3), ' B:', np.round(Z_kpca[4:, 1], 3))

fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
for ax, Z, title in zip(axes, [Z_pca, Z_kpca], ['PCA', 'KPCA (poly d=2)']):
    ax.scatter(Z[:, 0], Z[:, 1], c=colors)
    ax.set_title(title); ax.set_xlabel('PC1'); ax.set_ylabel('PC2')
    ax.axis('equal'); ax.grid(alpha=0.25)
plt.tight_layout()
save_fig('week14_pca_vs_kpca.png')


# ============================================================
# 15주차: SECOM — 복원 오차 기반 불량 탐지로 PCA와 KPCA 비교
# ============================================================
header('15주차 | SECOM: 복원 오차 AUC')
X_raw, y = load_secom_raw()
Xs = preprocess_secom(X_raw)
print('변수 수:', Xs.shape[1])

cum = np.cumsum(PCA().fit(Xs).explained_variance_ratio_)
for k in [2, 10, 30]:
    print(f'PCA {k}개 누적 설명 분산: {cum[k - 1]:.3f}')
print('90% 도달 성분 수:', int(np.argmax(cum >= 0.9)) + 1)

# 정상 70%로만 학습 → 나머지 정상 + 전체 불량으로 평가
rng = np.random.RandomState(0)
ok, bad = np.where(y == -1)[0], np.where(y == 1)[0]
rng.shuffle(ok)
tr = ok[:int(0.7 * len(ok))]
te = np.r_[ok[int(0.7 * len(ok)):], bad]
y_te = (y[te] == 1).astype(int)
print(f'학습(정상) {len(tr)}개, 평가: 정상 {len(te) - len(bad)}개 + 불량 {len(bad)}개')

md = np.median(euclidean_distances(Xs[tr][:300]) ** 2)   # 거리 제곱의 중앙값


def recon_error(model):
    return ((Xs[te] - model.inverse_transform(model.transform(Xs[te]))) ** 2).sum(1)


rows = []
for k in [2, 10, 30]:
    auc_pca = roc_auc_score(y_te, recon_error(PCA(k, svd_solver='full').fit(Xs[tr])))
    aucs = []
    for m in [1, 4]:
        kp = KernelPCA(k, kernel='rbf', gamma=1 / (m * md),
                       fit_inverse_transform=True, alpha=1e-3).fit(Xs[tr])
        aucs.append(roc_auc_score(y_te, recon_error(kp)))
    rows.append((k, cum[k - 1], auc_pca, *aucs))
    print(f'n={k:>2}  누적분산 {cum[k - 1] * 100:4.1f}%  PCA AUC {auc_pca:.3f}  '
          f'KPCA γ=1/md {aucs[0]:.3f}  KPCA γ=1/(4md) {aucs[1]:.3f}')

ks = [r[0] for r in rows]
fig, ax = plt.subplots(figsize=(5, 3.2))
ax.plot(ks, [r[2] for r in rows], 'o-', label='PCA')
ax.plot(ks, [r[3] for r in rows], 's-', label='KPCA γ=1/md')
ax.plot(ks, [r[4] for r in rows], '^-', label='KPCA γ=1/(4md)')
ax.axhline(0.5, ls='--', c='gray', lw=1)
ax.set_xlabel('성분 수'); ax.set_ylabel('AUC (복원 오차)')
ax.set_title('SECOM 불량 탐지: PCA vs KPCA')
ax.set_ylim(0.45, 0.65); ax.legend(); ax.grid(alpha=0.3)
save_fig('week15_secom_auc.png')
