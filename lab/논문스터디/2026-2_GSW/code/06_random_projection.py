"""
무작위 사영과 몬테카를로로 두 가우시안의 SW2 근사

Example 1 (평균 이동):    P = N((0,0), I),  Q = N((2,1), I)
Example 2 (공분산 이동):  P = N(0, I),      Q = N(0, diag(4,1))

1. 고정 4방향(0°, 45°, 90°, 135°) 사영: 표본 평균·분산 vs aᵀμ, aᵀΣa, 방향별 W2
2. 모든 방향의 W2(θ)와 비교해 고정 방향이 놓치는 최대 거리 방향 확인
3. θ ~ U(0, 2π)로 L개 방향을 뽑아 SW2 ≈ √((1/L) Σ W2²) 추정, L별 20회 반복

실행: python 06_random_projection.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from gsw_lib import FIG_DIR, TAB_DIR

EXAMPLES = {
    "Example 1 평균 이동": (np.zeros(2), np.eye(2), np.array([2., 1.]), np.eye(2)),
    "Example 2 공분산 이동": (np.zeros(2), np.eye(2), np.zeros(2), np.diag([4., 1.])),
}
FIXED = [0, 45, 90, 135]
LS = [10, 50, 100, 500, 1000, 5000]


def direction(theta):
    return np.array([np.cos(theta), np.sin(theta)])


def w2_1d(theta, m1, S1, m2, S2):
    """사영된 두 1D 정규분포의 W2 = √((aᵀμ1 − aᵀμ2)² + (s1 − s2)²), s = √(aᵀΣa)"""
    a = direction(theta)
    return np.sqrt((a @ m1 - a @ m2) ** 2 + (np.sqrt(a @ S1 @ a) - np.sqrt(a @ S2 @ a)) ** 2)


def sw2_exact(m1, S1, m2, S2, n_grid=100_000):
    th = np.linspace(0, np.pi, n_grid, endpoint=False)
    return np.sqrt(np.mean([w2_1d(t, m1, S1, m2, S2) ** 2 for t in th]))


def sw2_mc(rng, L, m1, S1, m2, S2):
    th = rng.uniform(0, 2 * np.pi, L)
    return np.sqrt(np.mean([w2_1d(t, m1, S1, m2, S2) ** 2 for t in th]))


def main():
    rng = np.random.default_rng(0)
    n = 5000
    ver_rows, fixed_rows, conv_rows = [], [], []
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for r, (name, (m1, S1, m2, S2)) in enumerate(EXAMPLES.items()):
        X = rng.multivariate_normal(m1, S1, n)
        Y = rng.multivariate_normal(m2, S2, n)

        # 1. 고정 4방향
        for deg in FIXED:
            a = direction(np.deg2rad(deg))
            for lab, Z, m, S in [("P", X, m1, S1), ("Q", Y, m2, S2)]:
                z = Z @ a
                ver_rows.append({"예제": name, "θ": deg, "분포": lab, "표본평균": z.mean(), "aᵀμ": a @ m,
                                 "표본분산": z.var(ddof=1), "aᵀΣa": a @ S @ a})
            fixed_rows.append({"예제": name, "θ": deg, "W2(θ)": w2_1d(np.deg2rad(deg), m1, S1, m2, S2)})

        # 2. 모든 방향
        th = np.linspace(0, np.pi, 1801)
        w = np.array([w2_1d(t, m1, S1, m2, S2) for t in th])
        i_max = int(np.argmax(w))
        exact = sw2_exact(m1, S1, m2, S2)
        print(f"{name}: W2(θ) 최대 {w[i_max]:.3f} at {np.rad2deg(th[i_max]):.2f}°, "
              f"최소 {w.min():.3f} at {np.rad2deg(th[np.argmin(w)]):.2f}°, SW2 = {exact:.4f}")

        # 3. 몬테카를로
        for L in LS:
            est = [sw2_mc(rng, L, m1, S1, m2, S2) for _ in range(20)]
            conv_rows.append({"예제": name, "L": L, "평균": np.mean(est), "표준편차": np.std(est, ddof=1),
                              "참값": exact})

        # 그림: 2D 분포 + 고정 방향
        ax = axes[r, 0]
        ax.scatter(*X[:1500].T, s=2, alpha=0.3, color="tab:blue", label="P")
        ax.scatter(*Y[:1500].T, s=2, alpha=0.3, color="tab:red", label="Q")
        for deg in FIXED:
            a = 3.5 * direction(np.deg2rad(deg))
            ax.annotate("", xy=a, xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=1.5))
            ax.text(*(a * 1.12), f"{deg}°", ha="center", va="center", fontsize=9)
        if np.any(m1 != m2):
            d = 3.5 * (m2 - m1) / np.linalg.norm(m2 - m1)
            ax.annotate("", xy=d, xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=1.5, color="tab:green"))
            ax.text(*(d * 1.15), "μ₂−μ₁", color="tab:green", fontsize=9)
        ax.set(aspect="equal", xlim=(-5, 6), ylim=(-4.5, 5), title=f"{name}: 2D 표본과 고정 방향")
        ax.legend(loc="lower right", markerscale=4)

        # 그림: 고정 방향 1D 밀도
        ax = axes[r, 1]
        x = np.linspace(-7, 7, 500)
        for deg, c in zip(FIXED, ["tab:blue", "tab:orange", "tab:green", "tab:purple"]):
            a = direction(np.deg2rad(deg))
            for m, S, ls in [(m1, S1, "-"), (m2, S2, "--")]:
                mu, v = a @ m, a @ S @ a
                ax.plot(x, np.exp(-(x - mu) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v), ls, color=c,
                        label=f"{deg}°" if ls == "-" else None)
        ax.set(title="고정 방향 사영: P (실선) vs Q (점선)", xlabel="aᵀx")
        ax.legend(fontsize=8)

        # 그림: W2(θ)
        ax = axes[r, 2]
        ax.plot(np.rad2deg(th), w, label="W₂(θ)")
        ax.plot(FIXED, [w2_1d(np.deg2rad(d), m1, S1, m2, S2) for d in FIXED], "o", color="k", label="고정 4방향")
        ax.plot(np.rad2deg(th[i_max]), w[i_max], "*", ms=14, color="tab:red",
                label=f"최대 {w[i_max]:.3f} ({np.rad2deg(th[i_max]):.1f}°)")
        ax.set(xlabel="θ (도)", title="방향별 1D W₂", xticks=range(0, 181, 45))
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_projections.png", dpi=150)
    plt.close(fig)

    ver = pd.DataFrame(ver_rows)
    fixed = pd.DataFrame(fixed_rows)
    conv = pd.DataFrame(conv_rows)
    ver.to_csv(TAB_DIR / "random_projection_verification.csv", index=False, encoding="utf-8-sig")
    conv.to_csv(TAB_DIR / "random_projection_convergence.csv", index=False, encoding="utf-8-sig")
    print(ver.round(3).to_string(index=False))
    print(fixed.round(3).to_string(index=False))
    print(conv.round(4).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, (name, g) in zip(axes, conv.groupby("예제", sort=False)):
        ax.errorbar(g["L"], g["평균"], yerr=g["표준편차"], fmt="o-", capsize=4, label="20회 평균 ± 표준편차")
        ax.axhline(g["참값"].iloc[0], color="k", ls="--", label=f"SW₂ = {g['참값'].iloc[0]:.4f}")
        ax.set(xscale="log", xticks=LS, xticklabels=LS, xlabel="무작위 방향 수 L", ylabel="추정 SW₂", title=name)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_mc_convergence.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
