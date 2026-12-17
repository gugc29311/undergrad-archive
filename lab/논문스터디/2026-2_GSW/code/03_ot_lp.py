"""
Optimal Transport를 LP로 직접 풀기: 1D → 2D → 고차원

1. 1D: 3점 이산분포의 OT를 linprog로 풀고, quantile(F⁻¹) 방식과 W2가 같은지 확인
2. 2D: 같은 LP를 2D 비용으로 풀고, x좌표 정렬 매칭과 비용 비교
3. 고차원: histogram 표현의 support·coupling 수, support 수 K에 따른 LP 실행시간

실행: python 03_ot_lp.py
"""
import time

import numpy as np
import pandas as pd
from scipy.optimize import linprog
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from gsw_lib import FIG_DIR, TAB_DIR


# ---------------------------------------------------------------- LP 구성
def solve_ot_lp(C, p, q):
    """min Σ C_ij γ_ij  s.t.  Σ_j γ_ij = p_i,  Σ_i γ_ij = q_j,  γ ≥ 0"""
    m, n = C.shape
    A_src = np.kron(np.eye(m), np.ones((1, n)))   # 행 합 = p_i
    A_tgt = np.kron(np.ones((1, m)), np.eye(n))   # 열 합 = q_j
    res = linprog(C.ravel(), A_eq=np.vstack([A_src, A_tgt]), b_eq=np.concatenate([p, q]),
                  bounds=(0, None), method="highs")
    return res.x.reshape(m, n), res.fun


def w2_quantile_1d(x, p, y, q):
    """W2² = ∫₀¹ |F_μ⁻¹(z) − F_ν⁻¹(z)|² dz  (누적질량 구간별로 적분)"""
    ix, iy = np.argsort(x), np.argsort(y)
    x, p, y, q = x[ix], p[ix], y[iy], q[iy]
    cuts = np.unique(np.concatenate([[0], np.cumsum(p), np.cumsum(q)]).round(12))
    total = 0.0
    for a, b in zip(cuts[:-1], cuts[1:]):
        z = (a + b) / 2
        xi = x[np.searchsorted(np.cumsum(p), z)]
        yj = y[np.searchsorted(np.cumsum(q), z)]
        total += (b - a) * (xi - yj) ** 2
    return total


def draw_coupling(ax, X, Y, G, color="tab:green", label=None):
    for i in range(len(X)):
        for j in range(len(Y)):
            if G[i, j] > 1e-9:
                ax.annotate("", xy=Y[j], xytext=X[i],
                            arrowprops=dict(arrowstyle="->", color=color, lw=1 + 12 * G[i, j]))
                mid = (np.asarray(X[i]) + np.asarray(Y[j])) / 2
                ax.text(*mid, f"{G[i, j]:.2f}", color=color, fontsize=9, ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    if label:
        ax.plot([], [], color=color, label=label)


# ---------------------------------------------------------------- 1. 1D
def part_1d():
    x, p = np.array([0., 2., 4.]), np.array([0.2, 0.5, 0.3])
    y, q = np.array([1., 3., 5.]), np.array([0.4, 0.2, 0.4])
    C = (x[:, None] - y[None, :]) ** 2
    G, cost = solve_ot_lp(C, p, q)
    wq = w2_quantile_1d(x, p, y, q)
    print("[1D] cost matrix\n", C)
    print("[1D] optimal coupling\n", G.round(3))
    print(f"[1D] W2 (LP) = {np.sqrt(cost):.4f},  W2 (quantile) = {np.sqrt(wq):.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    axes[0].bar(x - 0.15, p, width=0.3, color="tab:blue", label="μ (source)")
    axes[0].bar(y + 0.15, q, width=0.3, color="tab:red", label="ν (target)")
    axes[0].set(title="1D 분포", xlabel="위치", ylabel="질량")
    axes[0].legend()
    ax = axes[1]
    X = [(xi, 1) for xi in x]
    Y = [(yj, 0) for yj in y]
    ax.scatter(x, [1] * 3, s=p * 1500, color="tab:blue", zorder=3)
    ax.scatter(y, [0] * 3, s=q * 1500, color="tab:red", zorder=3)
    draw_coupling(ax, X, Y, G)
    ax.set(title=f"LP 최적 coupling  (W₂ = {np.sqrt(cost):.4f})", yticks=[0, 1],
           yticklabels=["ν", "μ"], ylim=(-0.4, 1.4), xlabel="위치")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_ot_1d.png", dpi=150)
    plt.close(fig)
    return np.sqrt(cost), np.sqrt(wq)


# ---------------------------------------------------------------- 2. 2D
def part_2d():
    X = np.array([[0., 0.], [1., 10.], [2., 0.]])
    Y = np.array([[0., 10.], [1., 0.], [2., 10.]])
    p = q = np.full(3, 1 / 3)
    C = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
    G, cost = solve_ot_lp(C, p, q)
    xsort_cost = sum(C[i, j] for i, j in zip(np.argsort(X[:, 0]), np.argsort(Y[:, 0]))) / 3
    print("[2D] cost matrix\n", C)
    print("[2D] optimal coupling\n", G.round(3))
    print(f"[2D] LP 비용 = {cost:.2f} (W2 = {np.sqrt(cost):.3f}),  x좌표 정렬 매칭 비용 = {xsort_cost:.2f}")

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(*X.T, s=200, color="tab:blue", zorder=3, label="μ (source)")
    ax.scatter(*Y.T, s=200, color="tab:red", zorder=3, label="ν (target)")
    for i in range(3):
        ax.plot(*np.c_[X[i], Y[i]], "k--", lw=1)
        ax.annotate(f"x{i+1}", X[i], xytext=(-10, 10), textcoords="offset points")
        ax.annotate(f"y{i+1}", Y[i], xytext=(-10, 10), textcoords="offset points")
    ax.plot([], [], "k--", label=f"x좌표 정렬 매칭 (비용 {xsort_cost:.0f})")
    draw_coupling(ax, X, Y, G, label=f"LP 최적 (비용 {cost:.0f})")
    ax.set(title="2D: 정렬 매칭 vs LP 최적", xlim=(-0.7, 2.9), ylim=(-1.5, 12))
    ax.legend(loc="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_ot_2d.png", dpi=150)
    plt.close(fig)
    return cost, xsort_cost


# ---------------------------------------------------------------- 3. 고차원
def part_scaling(Ks=(4, 8, 16, 32, 64, 128, 256), reps=5, seed=0):
    B = 4
    hist = pd.DataFrame({"d": range(1, 6)})
    hist["cells K = B^d"] = B ** hist["d"]
    hist["coupling K² = B^(2d)"] = hist["cells K = B^d"] ** 2
    print("[histogram, B = 4]\n", hist.to_string(index=False))

    rng = np.random.default_rng(seed)
    rows = []
    for K in Ks:
        times = []
        for _ in range(reps):
            X, Y = rng.random((K, 2)), rng.random((K, 2))
            p, q = rng.random(K), rng.random(K)
            p, q = p / p.sum(), q / q.sum()
            C = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
            t = time.perf_counter()
            solve_ot_lp(C, p, q)
            times.append(time.perf_counter() - t)
        rows.append({"K": K, "coupling 변수": K * K, "실행시간(s, 중앙값)": np.median(times)})
        print(f"  K = {K:4d}  coupling {K*K:6d}  {np.median(times):.3f}s")
    rt = pd.DataFrame(rows)
    rt.to_csv(TAB_DIR / "ot_lp_runtime.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(rt["K"], rt["실행시간(s, 중앙값)"], "o-")
    axes[0].set(title="support 수 K에 따른 LP 실행시간", xlabel="K", ylabel="초 (5회 중앙값)")
    d = np.arange(1, 6)
    axes[1].semilogy(d, np.full(5, 100 ** 2), "o-", label="A. 샘플 N = 100 고정 → N²")
    axes[1].semilogy(d, (B ** d) ** 2, "o-", color="tab:red", label="B. histogram B = 4 → B^(2d)")
    axes[1].set(title="차원에 따른 coupling 변수 수", xlabel="차원 d", ylabel="변수 수 (log)", xticks=d)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_ot_scaling.png", dpi=150)
    plt.close(fig)
    return hist, rt


if __name__ == "__main__":
    part_1d()
    part_2d()
    part_scaling()
