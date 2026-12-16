"""2~10주차: 고차원 데이터와 PCA의 원리, PCA의 한계, 커널의 기본 개념.

실행: python week02_10_pca.py
그림은 ../results/figures/ 에 저장된다.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from common import header, save_fig, load_secom_raw, preprocess_secom

np.set_printoptions(precision=3, suppress=True)

# 3~7주차 공통 예제: x1과 x2가 함께 증가하는 2차원 데이터 5개
data = np.array([[1, 2], [2, 4], [3, 5], [4, 6], [5, 8]], dtype=float)


# ============================================================
# 2주차: 고차원 데이터 — SECOM
# ============================================================
header('2주차 | SECOM 데이터의 규모')
X_raw, y = load_secom_raw()
n, p = X_raw.shape
n_fail = int((y == 1).sum())
print(f'웨이퍼 {n:,}개 x 센서 변수 {p}개, 불량 {n_fail}개')
print(f'변수 하나당 관측치: {n / p:.1f}개')
print(f'추정해야 할 분산·공분산 수: {p * (p + 1) // 2:,}개')


# ============================================================
# 3주차: 사영 방향에 따른 분산
# ============================================================
header('3주차 | 방향 θ로 사영했을 때의 분산')
for deg in [0, 45, 55, 90]:
    th = np.deg2rad(deg)
    proj = data @ np.array([np.cos(th), np.sin(th)])
    print(f'θ = {deg:>2}°  분산 = {proj.var(ddof=1):.2f}')

thetas = np.linspace(0, 180, 1801)
var_by_theta = [(data @ [np.cos(np.deg2rad(t)), np.sin(np.deg2rad(t))]).var(ddof=1) for t in thetas]
print(f'분산이 최대인 방향: θ ≈ {thetas[np.argmax(var_by_theta)]:.1f}°')

mean = data.mean(0)
fig, ax = plt.subplots(figsize=(4, 3.6))
ax.scatter(data[:, 0], data[:, 1], c='k', s=50, zorder=3)
for deg, color in [(0, 'gray'), (90, 'gray'), (55, 'crimson')]:
    th = np.deg2rad(deg)
    d = 2.3 * np.array([np.cos(th), np.sin(th)])
    ax.annotate('', xy=mean + d, xytext=mean,
                arrowprops=dict(arrowstyle='-|>', color=color, lw=2))
    ax.text(*(mean + d * 1.15), f'{deg}°', color=color, ha='center', va='center')
ax.set_xlim(-0.5, 7.5); ax.set_ylim(0.5, 8.5)
ax.set_xlabel('$x_1$'); ax.set_ylabel('$x_2$'); ax.grid(alpha=0.2)
save_fig('week03_projection_directions.png')


# ============================================================
# 4주차: 평균 중심화와 공분산 행렬
# ============================================================
header('4주차 | Centering과 Covariance Matrix')
centered = data - mean
print('평균:', mean)
print('중심화된 데이터:\n', centered)
C = centered.T @ centered / (len(data) - 1)
print('공분산 행렬 C = X\'X / (n-1):\n', C)
print('np.cov와 일치:', np.allclose(C, np.cov(data.T)))
r = C[0, 1] / np.sqrt(C[0, 0] * C[1, 1])
print(f'상관계수 r = {C[0, 1]:.2f} / sqrt({C[0, 0]:.2f} x {C[1, 1]:.2f}) = {r:.3f}')
th = np.deg2rad(55)
e = np.array([np.cos(th), np.sin(th)])
print(f"e'Ce (θ = 55°) = {e @ C @ e:.2f}  ← 3주차의 사영 분산과 같음")


# ============================================================
# 5주차: 고유값과 고유벡터
# ============================================================
header('5주차 | Eigenvalue / Eigenvector')
eigval, eigvec = np.linalg.eigh(C)
order = np.argsort(eigval)[::-1]
eigval, eigvec = eigval[order], eigvec[:, order]
eigvec *= np.sign(eigvec[0])           # 부호를 x1 성분이 양수가 되도록 통일
for i in range(2):
    print(f'λ{i + 1} = {eigval[i]:.3f},  e{i + 1} = {eigvec[:, i]}')
print(f'e1 · e2 = {eigvec[:, 0] @ eigvec[:, 1]:.3f}  (직교)')
print(f'PC1 방향각 = {np.degrees(np.arctan2(eigvec[1, 0], eigvec[0, 0])):.1f}°')


# ============================================================
# 6주차: PCA 전체 과정과 사영·복원
# ============================================================
header('6주차 | PCA Numerical Example')
e1 = eigvec[:, 0]
scores = centered @ e1
print('PC1 점수:', scores)
print(f'PC1 설명 분산 비율: {eigval[0] / eigval.sum() * 100:.2f}%')
print(f'PC1 점수의 분산: {scores.var(ddof=1):.3f}  (= λ1)')
recon = np.outer(scores, e1) + mean
resid = data - recon
print(f'복원 오차의 분산: {(resid ** 2).sum() / (len(data) - 1):.3f}  (= λ2)')


# ============================================================
# 7주차: scikit-learn PCA와 Explained Variance Ratio
# ============================================================
header('7주차 | sklearn PCA (2차원 예제)')
pca = PCA().fit(data)
for i, (lam, evr) in enumerate(zip(pca.explained_variance_, pca.explained_variance_ratio_)):
    print(f'PC{i + 1}: λ={lam:.3f}, EVR={evr * 100:.2f}%')

header('7주차 | SECOM에 PCA 적용')
print(f'결측치 비율: {np.isnan(X_raw).mean() * 100:.1f}%')
X = preprocess_secom(X_raw)
print(f'값이 하나뿐인 변수 {p - X.shape[1]}개 제거 → {X.shape[1]}개 잔존')
evr = PCA().fit(X).explained_variance_ratio_
cum = np.cumsum(evr)
n90 = int(np.argmax(cum >= 0.90)) + 1
n95 = int(np.argmax(cum >= 0.95)) + 1
print(f'PC1 EVR: {evr[0] * 100:.2f}%')
print(f'누적 90%: {n90}개, 누적 95%: {n95}개')

fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(np.arange(1, len(cum) + 1), cum * 100, lw=2)
for level, k, color, ty in [(90, n90, 'gray', 72), (95, n95, 'crimson', 82)]:
    ax.axhline(level, ls='--', c=color, lw=1)
    ax.axvline(k, ls=':', c=color, lw=1)
    ax.text(k + 8, ty, f'{level}%: {k} PCs', color=color)
ax.set_xlabel('Number of Principal Components')
ax.set_ylabel('Cumulative EVR (%)')
ax.grid(alpha=0.25)
save_fig('week07_secom_cumulative_evr.png')

fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(np.arange(1, 31), evr[:30] * 100, 'o-', ms=3)
ax.set_xlabel('Principal Component'); ax.set_ylabel('EVR (%)')
ax.set_title('SECOM Scree Plot (상위 30개)')
ax.grid(alpha=0.25)
save_fig('week07_secom_scree.png')


# ============================================================
# 9주차: PCA의 한계 — 선형 데이터 vs 원형 데이터
# ============================================================
header('9주차 | Case 1: 선형 데이터')
print(f'PC1 EVR = {PCA().fit(data).explained_variance_ratio_[0] * 100:.2f}%')

header('9주차 | Case 2: 원형 데이터')
X_circ = np.array([[1, 0], [0, 1], [-1, 0], [0, -1],      # Class A, 반지름 1
                   [2, 0], [0, 2], [-2, 0], [0, -2]], dtype=float)  # Class B, 반지름 2
pca_circ = PCA().fit(X_circ)
for i, (lam, evr_c) in enumerate(zip(pca_circ.explained_variance_, pca_circ.explained_variance_ratio_)):
    print(f'PC{i + 1}: λ={lam:.3f}, EVR={evr_c * 100:.2f}%')
print('공분산 행렬:\n', np.cov(X_circ.T))
print('x1축 사영  A:', X_circ[:4, 0], ' B:', X_circ[4:, 0])
print('반지름 r   A:', np.linalg.norm(X_circ[:4], axis=1), ' B:', np.linalg.norm(X_circ[4:], axis=1))

fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
axes[0].scatter(data[:, 0], data[:, 1], c='k')
axes[0].set_title('Case 1: 선형 데이터')
axes[1].scatter(X_circ[:4, 0], X_circ[:4, 1], c='tab:blue', label='Class A (r=1)')
axes[1].scatter(X_circ[4:, 0], X_circ[4:, 1], c='tab:red', label='Class B (r=2)')
axes[1].set_title('Case 2: 원형 데이터'); axes[1].legend(fontsize=8)
for ax in axes:
    ax.set_aspect('equal'); ax.grid(alpha=0.25)
    ax.set_xlabel('$x_1$'); ax.set_ylabel('$x_2$')
plt.tight_layout()
save_fig('week09_linear_vs_circular.png')


# ============================================================
# 10주차: Linear / Polynomial / RBF Kernel 직접 계산
# ============================================================
header('10주차 | Kernel 값 계산: x = (1, 2), y = (3, 1)')
x = np.array([1.0, 2.0])
yv = np.array([3.0, 1.0])

k_lin = x @ yv
print(f'Linear     k = x\'y = {k_lin:.0f}')

k_poly = (x @ yv + 1) ** 2
s2 = np.sqrt(2)
phi = lambda v: np.array([v[0] ** 2, s2 * v[0] * v[1], v[1] ** 2, s2 * v[0], s2 * v[1], 1.0])
print(f"Polynomial k = (x'y + 1)^2 = {k_poly:.0f}")
print('  Φ(x)       =', phi(x))
print('  Φ(y)       =', phi(yv))
print('  원소별 곱  =', phi(x) * phi(yv))
print(f'  <Φ(x),Φ(y)> = {phi(x) @ phi(yv):.0f}')

gamma = 0.1
d2 = ((x - yv) ** 2).sum()
print(f'RBF (γ={gamma}) ||x-y||^2 = {d2:.0f},  k = exp(-{gamma * d2:.1f}) = {np.exp(-gamma * d2):.3f}')
cos = k_lin / (np.linalg.norm(x) * np.linalg.norm(yv))
print(f'cos θ = {cos:.3f}  →  θ = {np.degrees(np.arccos(cos)):.0f}°')
