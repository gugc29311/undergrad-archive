"""
경사하강법(GD)의 거동: 학습률, 곡률, 목적함수 형태

Exp 1  f(x) = (x−3)²,  x0 = 0, η = 0.1                 기본 수렴
Exp 2  같은 f, η ∈ {0.01, 0.1, 0.5, 1.1}               학습률에 따른 수렴·즉시 수렴·발산
Exp 3  f(x,y) = x² + 4y², (4, 2), η = 0.1              축별 곡률 차이
Exp 4  f(x) = x⁴ − 3x², η = 0.05, 초기값 5개           non-convex, 초기값 민감성
Exp 5  P = N(0, I), Q = N(μ, I), μ0 = (2, 1), η = 0.1  목적함수 W₂ vs W₂²

실행: python 07_gradient_descent.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from gsw_lib import FIG_DIR, TAB_DIR


def gd(grad, x0, eta, T):
    xs = [np.asarray(x0, dtype=float)]
    for _ in range(T):
        xs.append(xs[-1] - eta * grad(xs[-1]))
    return np.array(xs)


def part_1d():
    f = lambda x: (x - 3) ** 2
    g = lambda x: 2 * (x - 3)
    # 한 스텝 숫자 예
    x1 = 5 - 0.1 * g(5)
    print(f"[한 스텝] x=5 → {x1:.2f}, f: {f(5):.2f} → {f(x1):.2f} ({1 - f(x1) / f(5):.0%} 감소)")

    rows = []
    for eta in [0.01, 0.1, 0.5, 1.1]:
        xs = gd(g, 0.0, eta, 20)
        closed = 3 + (0 - 3) * (1 - 2 * eta) ** np.arange(21)
        assert np.allclose(xs, closed)
        rows.append({"η": eta, "1−2η": 1 - 2 * eta, "x1": xs[1], "x2": xs[2], "x3": xs[3],
                     "x10": xs[10], "x20": xs[20], "f(x20)": f(xs[20])})
    tab = pd.DataFrame(rows)
    print(tab.round(4).to_string(index=False))
    tab.to_csv(TAB_DIR / "gd_learning_rate.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    xs = gd(g, 0.0, 0.1, 20)
    ax = axes[0]
    ax.plot(xs, "o-", ms=4, label="xₜ")
    ax.axhline(3, color="k", ls="--", lw=1, label="x* = 3")
    ax2 = ax.twinx()
    ax2.semilogy(f(xs), "s-", ms=3, color="tab:red", label="f(xₜ) (로그축)")
    ax.set(xlabel="t", ylabel="xₜ", title="Exp 1: η = 0.1, 오차 매 스텝 ×0.8")
    ax2.set_ylabel("f(xₜ)")
    ax2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8)

    ax = axes[1]
    for eta, c in [(0.01, "tab:blue"), (0.1, "tab:green"), (0.5, "tab:orange")]:
        ax.plot(gd(g, 0.0, eta, 20), "o-", ms=3, color=c, label=f"η = {eta} (×{1 - 2 * eta:.2f})")
    ax.axhline(3, color="k", ls="--", lw=1)
    ax.set(xlabel="t", ylabel="xₜ", title="Exp 2: 수렴하는 학습률")
    ax.legend(fontsize=8)

    ax = axes[2]
    xs = gd(g, 0.0, 1.1, 10)
    ax.plot(xs, "o-", ms=4, color="tab:red", label="η = 1.1 (×−1.20)")
    ax.axhline(3, color="k", ls="--", lw=1)
    ax.set(xlabel="t", ylabel="xₜ", title="Exp 2: η = 1.1 지그재그 발산")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_gd_1d.png", dpi=150)
    plt.close(fig)


def part_2d_nonconvex():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Exp 3
    g2 = lambda p: np.array([2 * p[0], 8 * p[1]])
    P = gd(g2, [4.0, 2.0], 0.1, 30)
    print("[Exp 3] t=0..3:", np.round(P[:4], 4).tolist())
    for t in [5, 10, 20]:
        print(f"   t={t}: x={P[t, 0]:.4f}, y={P[t, 1]:.2e}")
    ax = axes[0]
    X, Y = np.meshgrid(np.linspace(-5, 5, 300), np.linspace(-2.6, 2.6, 300))
    ax.contour(X, Y, X ** 2 + 4 * Y ** 2, levels=[0.5, 2, 5, 10, 18, 28], colors="gray", linewidths=0.8)
    Xq, Yq = np.meshgrid(np.linspace(-4.5, 4.5, 13), np.linspace(-2.2, 2.2, 9))
    ax.quiver(Xq, Yq, -2 * Xq, -8 * Yq, color="lightgray", angles="xy")
    ax.plot(P[:, 0], P[:, 1], "o-", ms=3, color="tab:red", label="GD 경로 (η = 0.1)")
    ax.set(aspect="equal", xlabel="x", ylabel="y",
           title="Exp 3: f = x² + 4y², x는 ×0.8, y는 ×0.2")
    ax.legend(loc="lower left", fontsize=8)

    # Exp 4
    f4 = lambda x: x ** 4 - 3 * x ** 2
    g4 = lambda x: 4 * x ** 3 - 6 * x
    rows = []
    ax = axes[1]
    xx = np.linspace(-2.2, 2.2, 400)
    ax.plot(xx, f4(xx), color="k", lw=1)
    for x0, c in zip([-2.0, -0.3, 0.1, 0.3, 2.0], plt.cm.tab10.colors):
        xs = gd(g4, x0, 0.05, 60)
        n_conv = int(np.argmax(np.abs(xs - xs[-1]) < 1e-4))
        rows.append({"x0": x0, "도달점": xs[-1], "f(도달점)": f4(xs[-1]), "1e-4 이내 도달 스텝": n_conv})
        ax.plot(xs, f4(xs), "o-", ms=3, color=c, alpha=0.8, label=f"x₀ = {x0} → {xs[-1]:+.4f}")
    ax.set(xlabel="x", ylabel="f(x)", ylim=(-2.6, 6), title="Exp 4: f = x⁴ − 3x², η = 0.05")
    ax.legend(fontsize=8, loc="upper center")
    tab = pd.DataFrame(rows)
    print(tab.round(4).to_string(index=False))
    tab.to_csv(TAB_DIR / "gd_nonconvex.csv", index=False, encoding="utf-8-sig")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_gd_2d_nonconvex.png", dpi=150)
    plt.close(fig)


def part_gaussian():
    """P = N(0, I) 고정, Q = N(μ, I)의 μ를 GD로 이동. Σ가 같아 W₂ = ‖μ‖."""
    mu_p = np.zeros(2)
    g_w = lambda m: (m - mu_p) / np.linalg.norm(m - mu_p)   # ∇ W₂
    g_w2 = lambda m: 2 * (m - mu_p)                         # ∇ W₂²
    T = 40
    out = {}
    for name, grad in [("W₂", g_w), ("W₂²", g_w2)]:
        M = gd(grad, [2.0, 1.0], 0.1, T)
        out[name] = np.linalg.norm(M - mu_p, axis=1)
    d = out["W₂"]
    print("[Exp 5] W₂ 목적함수 거리:", np.round(d[:3], 4).tolist(), "...", np.round(d[20:28], 4).tolist())
    print("        W₂² 목적함수 거리 t=10, 20, 40:", np.round(out["W₂²"][[10, 20, 40]], 6).tolist())
    pd.DataFrame({"t": np.arange(T + 1), "거리(목적 W2)": out["W₂"], "거리(목적 W2^2)": out["W₂²"]}) \
        .to_csv(TAB_DIR / "gd_gaussian.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    ax.plot(out["W₂"], "o-", ms=3, label="목적 W₂: 보폭 η로 고정")
    ax.plot(out["W₂²"], "s-", ms=3, label="목적 W₂²: 보폭이 거리에 비례")
    ax.set(xlabel="t", ylabel="‖μₜ − μ_P‖ = W₂(P, Qₜ)", title="Exp 5: 평균 μ_Q를 GD로 이동")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(np.arange(15, T + 1), out["W₂"][15:], "o-", ms=4, label="목적 W₂")
    for v in [0.036, 0.064]:
        ax.axhline(v, color="gray", ls=":", lw=1)
    ax.set(xlabel="t", ylabel="거리", title="t ≥ 15 확대: 0.036 ↔ 0.064 진동 (합 = η)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_gd_gaussian.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    part_1d()
    part_2d_nonconvex()
    part_gaussian()
