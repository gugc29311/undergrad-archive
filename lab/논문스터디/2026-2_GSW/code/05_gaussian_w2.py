"""
공분산이 다른 두 정규분포의 W2와 SW2

1. Bures-Wasserstein 닫힌 형태: 최적 변환 A*가 Σ1을 Σ2로 보내는지, 표본 OT와 맞는지 확인
2. 사영 성질 aᵀX ~ N(aᵀμ, aᵀΣa): 3방향 표본 검정, 0°~180° 연속 스캔
3. 1차원 W2 닫힌 형태 √((m1−m2)² + (s1−s2)²): 표준편차 vs 분산 대입 비교
4. SW2 = W2/√d 관계: 동일 공분산 / 등방(I vs 4I) / 비등방(diag(1,4) vs diag(4,1))

실행: python 05_gaussian_w2.py
"""
import numpy as np
import pandas as pd
import ot
from scipy.linalg import sqrtm
from scipy.stats import shapiro
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from gsw_lib import FIG_DIR, TAB_DIR

MU1, MU2 = np.array([0., 0.]), np.array([3., 4.])
CASES = {
    "동일 공분산 (I, I)": (np.eye(2), np.eye(2)),
    "등방 (I, 4I)": (np.eye(2), 4 * np.eye(2)),
    "비등방 (diag(1,4), diag(4,1))": (np.diag([1., 4.]), np.diag([4., 1.])),
}


# ---------------------------------------------------------------- 닫힌 형태
def w2sq_gaussian(m1, S1, m2, S2):
    """W2² = ‖μ1−μ2‖² + Tr(Σ1 + Σ2 − 2(Σ1^½ Σ2 Σ1^½)^½)"""
    r1 = np.real(sqrtm(S1))
    B = np.real(sqrtm(r1 @ S2 @ r1))
    return float(np.sum((m1 - m2) ** 2) + np.trace(S1 + S2 - 2 * B))


def optimal_map(S1, S2):
    """A* = Σ1^-½ (Σ1^½ Σ2 Σ1^½)^½ Σ1^-½"""
    r1 = np.real(sqrtm(S1))
    r1i = np.linalg.inv(r1)
    return r1i @ np.real(sqrtm(r1 @ S2 @ r1)) @ r1i


def w2sq_1d_gaussian(m1, s1, m2, s2):
    """N(m1, s1²) vs N(m2, s2²): (m1−m2)² + (s1−s2)², s는 표준편차"""
    return (m1 - m2) ** 2 + (s1 - s2) ** 2


def projected_w2sq(theta, m1, S1, m2, S2):
    """방향 θ로 사영한 두 1D 정규분포의 W2²"""
    a = np.array([np.cos(theta), np.sin(theta)])
    return w2sq_1d_gaussian(a @ m1, np.sqrt(a @ S1 @ a), a @ m2, np.sqrt(a @ S2 @ a))


def sw2sq_exact(m1, S1, m2, S2, n_grid=100_000):
    """단위원 위 균등 평균 (등간격 격자 적분)"""
    th = np.linspace(0, np.pi, n_grid, endpoint=False)
    return float(np.mean([projected_w2sq(t, m1, S1, m2, S2) for t in th]))


# ---------------------------------------------------------------- 1. W2 닫힌 형태 검증
def part_bures(rng):
    print("[1] Bures-Wasserstein")
    S1 = np.array([[2., 1.], [1., 2.]])        # 비대각(상관 있음) 예
    S2 = np.array([[1., -0.5], [-0.5, 3.]])
    A = optimal_map(S1, S2)
    print("  A* Σ1 A*ᵀ =\n", (A @ S1 @ A.T).round(6), "\n  Σ2 =\n", S2)
    rows = []
    for name, (s1, s2) in {**CASES, "비대각 (상관 있음)": (S1, S2)}.items():
        exact = w2sq_gaussian(MU1, s1, MU2, s2)
        n = 2000
        X = rng.multivariate_normal(MU1, s1, n)
        Y = rng.multivariate_normal(MU2, s2, n)
        emp = ot.emd2(np.full(n, 1 / n), np.full(n, 1 / n), ot.dist(X, Y))
        rows.append({"경우": name, "W2² (닫힌 형태)": exact, "W2² (표본 OT, n=2000)": emp})
    df = pd.DataFrame(rows)
    print(df.round(3).to_string(index=False))
    return df


# ---------------------------------------------------------------- 2. 사영 성질
def part_projection(rng):
    print("[2] 사영 성질, Σ = diag(4, 1)")
    S = np.diag([4., 1.])
    X = rng.multivariate_normal([0, 0], S, 2000)
    rows = []
    for name, a in [("(1, 0)", [1, 0]), ("(0, 1)", [0, 1]), ("(1/√2, 1/√2)", [2 ** -.5, 2 ** -.5])]:
        a = np.array(a)
        y = X @ a
        rows.append({"a": name, "표본평균": y.mean(), "표본분산": y.var(ddof=1),
                     "이론분산 aᵀΣa": a @ S @ a, "Shapiro p": shapiro(y).pvalue})
    df = pd.DataFrame(rows)
    print(df.round(3).to_string(index=False))

    X = rng.multivariate_normal([0, 0], S, 5000)
    th = np.deg2rad(np.arange(0, 181, 5))
    emp = [np.var(X @ np.array([np.cos(t), np.sin(t)]), ddof=1) for t in th]
    fine = np.linspace(0, np.pi, 400)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(np.rad2deg(fine), 1 + 3 * np.cos(fine) ** 2, label="이론 aᵀΣa = 1 + 3cos²θ")
    axes[0].plot(np.rad2deg(th), emp, "o", ms=4, label="표본 분산 (n = 5000)")
    axes[0].set(xlabel="θ (도)", ylabel="사영 분산", title="방향에 따른 사영 분산, Σ = diag(4, 1)",
                xticks=range(0, 181, 30))
    axes[0].legend()
    x = np.linspace(-6, 6, 400)
    for deg in [0, 30, 60, 90]:
        v = 1 + 3 * np.cos(np.deg2rad(deg)) ** 2
        axes[1].plot(x, np.exp(-x ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v), label=f"θ = {deg}°  (분산 {v:.2f})")
    axes[1].set(title="사영된 1D 분포 N(0, aᵀΣa)", xlabel="aᵀx")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_projection.png", dpi=150)
    plt.close(fig)
    return df


# ---------------------------------------------------------------- 3. 1D 닫힌 형태
def part_1d(rng):
    right = np.sqrt(w2sq_1d_gaussian(0, 1, 2, 2))
    wrong = np.sqrt(w2sq_1d_gaussian(0, 1, 2, 4))
    n = 200_000
    emp = np.sqrt(np.mean((np.sort(rng.normal(0, 1, n)) - np.sort(rng.normal(2, 2, n))) ** 2))
    print(f"[3] N(0,1) vs N(2,4): 표준편차 대입 {right:.3f}, 분산 대입 {wrong:.3f}, 표본(n = {n:,}) {emp:.3f}")
    return right, wrong, emp


# ---------------------------------------------------------------- 4. SW2 = W2/√d ?
def part_relation(rng):
    print("[4] SW2 vs W2/√2")
    rows = []
    for name, (S1, S2) in CASES.items():
        w2sq = w2sq_gaussian(MU1, S1, MU2, S2)
        four = np.mean([projected_w2sq(np.deg2rad(d), MU1, S1, MU2, S2) for d in [0, 45, 90, 135]])
        exact = sw2sq_exact(MU1, S1, MU2, S2)
        # 표본으로 사영 → 정렬 → 평균 (닫힌 형태를 쓰지 않는 계산)
        n, L = 5000, 2000
        X = rng.multivariate_normal(MU1, S1, n)
        Y = rng.multivariate_normal(MU2, S2, n)
        th = rng.uniform(0, 2 * np.pi, L)
        emp = np.mean([np.mean((np.sort(X @ [np.cos(t), np.sin(t)]) - np.sort(Y @ [np.cos(t), np.sin(t)])) ** 2)
                       for t in th])
        rows.append({"경우": name, "W2²": w2sq, "W2²/2": w2sq / 2, "SW2² (4방향)": four,
                     "SW2² (적분)": exact, "SW2² (표본)": emp,
                     "SW2": np.sqrt(exact), "W2/√2": np.sqrt(w2sq / 2)})
    df = pd.DataFrame(rows)
    df.to_csv(TAB_DIR / "gaussian_sw_relation.csv", index=False, encoding="utf-8-sig")
    print(df.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 3.8))
    th = np.linspace(0, np.pi, 400)
    for (name, (S1, S2)), c in zip(list(CASES.items())[1:], ["tab:green", "tab:red"]):
        v = [projected_w2sq(t, MU1, S1, MU2, S2) for t in th]
        ax.plot(np.rad2deg(th), v, color=c, label=f"{name}: 평균 {sw2sq_exact(MU1, S1, MU2, S2):.2f}")
    ax.axhline(27 / 2, color="k", ls="--", label="W₂²/2 = 13.5")
    ax.set(xlabel="θ (도)", ylabel="1D W₂²", title="방향별 1D W₂² (μ₂ = (3, 4))", xticks=range(0, 181, 30))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_sw_relation.png", dpi=150)
    plt.close(fig)
    return df


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    part_bures(rng)
    part_projection(rng)
    part_1d(rng)
    part_relation(rng)
