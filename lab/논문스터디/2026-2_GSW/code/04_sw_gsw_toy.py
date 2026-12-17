"""
SW와 GSW를 2차원 예제로 직접 계산: 선형 사영 vs 3차 다항식 사영

1. 이산분포(03_ot_lp.py의 3점 예제, W2² = 34)
   - SW 손계산 방향 0°, 45°, 90°, 135°와 GSW 극단 방향 x1³, x2³의 1D W2²
   - slice 수 L = 4 … 256, 각 40회 반복한 SW²·GSW² 추정값
2. 가우시안 N(μ1, I) vs N(μ2, I), μ2 = (1,0), (2,0), (3,4)
   - 정확한 W2 = ‖μ1 − μ2‖, SW 이론값 = W2/√2, 표본 기반 SW·GSW

실행: python 04_sw_gsw_toy.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from gsw_lib import FIG_DIR, TAB_DIR

MU = np.array([[0., 0.], [1., 10.], [2., 0.]])
NU = np.array([[0., 10.], [1., 0.], [2., 10.]])
W2SQ_LP = 34.0
LS = [4, 8, 16, 32, 64, 128, 256]


# ---------------------------------------------------------------- 정의함수
def linear(X, theta):              # θ ∈ S¹
    return X @ theta


def poly3(X, theta):               # θ ∈ S³,  g = θ1 x1³ + θ2 x1²x2 + θ3 x1x2² + θ4 x2³
    x1, x2 = X[:, 0], X[:, 1]
    M = np.stack([x1 ** 3, x1 ** 2 * x2, x1 * x2 ** 2, x2 ** 3], axis=1)
    return M @ theta


def w2sq_1d(a, b):
    """같은 개수·균등질량 표본의 1D W2²: 정렬 후 같은 순번끼리"""
    return np.mean((np.sort(a) - np.sort(b)) ** 2)


def sliced_w2sq(X, Y, g, thetas):
    """(1/L) Σ_l W2²(g(X, θ_l), g(Y, θ_l))"""
    return np.mean([w2sq_1d(g(X, t), g(Y, t)) for t in thetas])


def sample_sphere(rng, L, dim):
    t = rng.standard_normal((L, dim))
    return t / np.linalg.norm(t, axis=1, keepdims=True)


# ---------------------------------------------------------------- 1. 이산분포
def part_discrete(rng):
    rows = []
    for deg in [0, 45, 90, 135]:
        r = np.deg2rad(deg)
        t = np.array([np.cos(r), np.sin(r)])
        rows.append({"방법": "SW", "방향": f"{deg}°", "1D W2²": w2sq_1d(linear(MU, t), linear(NU, t))})
    for name, t in [("x1³  θ=(1,0,0,0)", [1, 0, 0, 0]), ("x2³  θ=(0,0,0,1)", [0, 0, 0, 1])]:
        rows.append({"방법": "GSW", "방향": name, "1D W2²": w2sq_1d(poly3(MU, np.array(t, float)),
                                                                   poly3(NU, np.array(t, float)))})
    hand = pd.DataFrame(rows)
    sw4 = hand.loc[hand["방법"] == "SW", "1D W2²"].mean()
    print(hand.to_string(index=False))
    print(f"네 방향 평균 SW² = {sw4:.2f}  →  SW = {np.sqrt(sw4):.3f}  (W2 = {np.sqrt(W2SQ_LP):.3f})")

    # 큰 L로 구한 적분값 (참값 대용)
    sw_true = sliced_w2sq(MU, NU, linear, sample_sphere(rng, 200_000, 2))
    gsw_true = sliced_w2sq(MU, NU, poly3, sample_sphere(rng, 200_000, 4))
    print(f"적분값(L = 200,000)  SW² ≈ {sw_true:.2f},  GSW² ≈ {gsw_true:,.0f}")

    conv = []
    for L in LS:
        sw = [sliced_w2sq(MU, NU, linear, sample_sphere(rng, L, 2)) for _ in range(40)]
        gs = [sliced_w2sq(MU, NU, poly3, sample_sphere(rng, L, 4)) for _ in range(40)]
        conv.append({"L": L, "SW² 평균": np.mean(sw), "SW² 최소": np.min(sw), "SW² 최대": np.max(sw),
                     "GSW² 평균": np.mean(gs), "GSW² 최소": np.min(gs), "GSW² 최대": np.max(gs)})
    conv = pd.DataFrame(conv)
    conv.to_csv(TAB_DIR / "sw_gsw_discrete_L.csv", index=False, encoding="utf-8-sig")
    print(conv.round(2).to_string(index=False))

    # 그림 1: 방향별 1D 사영
    panels = [("SW 0°", linear, [1, 0]), ("SW 45°", linear, [2 ** -.5, 2 ** -.5]),
              ("SW 90°", linear, [0, 1]), ("SW 135°", linear, [-2 ** -.5, 2 ** -.5]),
              ("GSW x1³", poly3, [1, 0, 0, 0]), ("GSW x2³", poly3, [0, 0, 0, 1])]
    fig, axes = plt.subplots(2, 3, figsize=(12, 4.5))
    for ax, (title, g, t) in zip(axes.ravel(), panels):
        a, b = g(MU, np.array(t, float)), g(NU, np.array(t, float))
        ax.scatter(a, np.ones(3), s=120, color="tab:blue", label="μ")
        ax.scatter(b, np.zeros(3), s=120, color="tab:red", label="ν")
        for u, v in zip(np.sort(a), np.sort(b)):
            ax.plot([u, v], [1, 0], color="gray", lw=1)
        ax.set(title=f"{title}   W₂² = {w2sq_1d(a, b):,.2f}", yticks=[], ylim=(-0.5, 1.5))
    axes[0, 0].legend(loc="center right")
    fig.suptitle("방향별 1D 사영과 정렬 매칭 (회색 선)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_discrete_slices.png", dpi=150)
    plt.close(fig)

    # 그림 2: L 증가
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, key, true, c in [(axes[0], "SW²", sw_true, "tab:blue"), (axes[1], "GSW²", gsw_true, "tab:orange")]:
        ax.fill_between(conv["L"], conv[f"{key} 최소"], conv[f"{key} 최대"], color=c, alpha=0.2, label="40회 최소–최대")
        ax.plot(conv["L"], conv[f"{key} 평균"], "o-", color=c, label="40회 평균")
        ax.axhline(true, color=c, ls=":", label=f"적분값 ≈ {true:,.1f}")
        ax.set(xscale="log", xticks=LS, xticklabels=LS, xlabel="slice 수 L", title=f"{key} 추정값")
    axes[0].axhline(W2SQ_LP, color="k", ls="--", label="W₂² = 34 (LP)")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_discrete_L.png", dpi=150)
    plt.close(fig)
    return hand, conv, sw_true, gsw_true


# ---------------------------------------------------------------- 2. 가우시안
def part_gaussian(rng, n=5000, L=500):
    rows = []
    for mu2 in [(1, 0), (2, 0), (3, 4)]:
        mu2 = np.array(mu2, float)
        X = rng.standard_normal((n, 2))
        Y = rng.standard_normal((n, 2)) + mu2
        w2 = np.linalg.norm(mu2)
        sw = np.sqrt(sliced_w2sq(X, Y, linear, sample_sphere(rng, L, 2)))
        gsw = np.sqrt(sliced_w2sq(X, Y, poly3, sample_sphere(rng, L, 4)))
        rows.append({"μ2": f"({mu2[0]:.0f}, {mu2[1]:.0f})", "정확한 W2": w2, "SW 이론값 W2/√2": w2 / np.sqrt(2),
                     "SW (표본)": sw, "GSW Poly3 (표본)": gsw})
    res = pd.DataFrame(rows)
    res.to_csv(TAB_DIR / "sw_gsw_gaussian.csv", index=False, encoding="utf-8-sig")
    print(res.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(5.5, 5))
    g = np.linspace(-3.5, 7, 200)
    GX, GY = np.meshgrid(g, g)
    for m, c in [((0, 0), "tab:blue"), ((1, 0), "tab:green"), ((2, 0), "tab:orange"), ((3, 4), "tab:red")]:
        Z = np.exp(-((GX - m[0]) ** 2 + (GY - m[1]) ** 2) / 2)
        ax.contour(GX, GY, Z, levels=[0.14, 0.6], colors=c)
        ax.plot(*m, "o", color=c, label=f"μ = {m}")
    ax.legend(loc="upper left")
    ax.set(aspect="equal", title="N(μ, I₂): 평균만 이동")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_gaussian_contour.png", dpi=150)
    plt.close(fig)
    return res


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    part_discrete(rng)
    part_gaussian(rng)
