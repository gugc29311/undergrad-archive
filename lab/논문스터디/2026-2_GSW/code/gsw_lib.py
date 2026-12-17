"""
GSW / max-GSW 구현과 5.1절 flow 실험 공통 함수.

- GSW 클래스: 논문 3장(GRT, GSW, max-GSW)과 4장(Algorithm 1, 2)
- load_target: 5.1절 목표분포 5종
- w2_exact: 평가용 정확한 2-Wasserstein 거리 (선형계획법, POT)
- flow_independent / flow_cumulative: min_mu GSW(mu, nu) 그래디언트 흐름
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import torch
from torch import optim
import ot
from sklearn.datasets import make_swiss_roll, make_moons, make_circles

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = ROOT / ".cache"


def load_checkpoint(name):
    """끝난 실행 결과를 한 줄씩 저장한 파일을 읽는다. 중단 후 다시 실행하면 이어서 돈다."""
    import json
    path = CACHE_DIR / f"{name}.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[tuple(rec["task"])] = rec["value"]
    return done, path


def append_checkpoint(path, task, value):
    import json
    CACHE_DIR.mkdir(exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"task": list(task), "value": value}) + "\n")

DATASETS = [
    ("25gaussians", "25-Gaussians"),
    ("8gaussians", "8-Gaussians"),
    ("swiss_roll", "Swiss Roll"),
    ("half_moons", "Half Moons"),
    ("circle", "Circle"),
]


# ============================================================================
# GSW 클래스
# ============================================================================
class GSW:
    """
    ftype
        'linear'   : g(x, θ) = <x, θ>                (표준 Radon 변환 = SW)
        'poly'     : g(x, θ) = Σ_{|α|=m} θ_α x^α     (홀수 차수 동차다항식)
        'circular' : g(x, θ) = ||x - rθ||_2           (원형)
    nofprojections
        GSW에서 몬테카를로로 뽑는 방향 수 L (Algorithm 1)
    distance_mode
        'mean' : 논문 Eq.(8)  (1/N Σ |x̂ - ŷ|^p)^(1/p), L개 방향 평균
        'sum'  : 공식 코드 gsw.py  sqrt(Σ (x̂ - ŷ)²), 표본·방향 전부 합
    """

    def __init__(self, ftype="linear", nofprojections=10, degree=3,
                 radius=2.0, distance_mode="mean"):
        self.ftype = ftype
        self.nofprojections = nofprojections
        self.degree = degree
        self.radius = radius
        self.distance_mode = distance_mode
        self.theta = None

    # ---- defining function g(x, θ) -------------------------------------
    def defining_function(self, X, theta):
        if self.ftype == "linear":
            return X @ theta.t()
        if self.ftype == "poly":
            return self._monomials(X) @ theta.t()
        if self.ftype == "circular":
            return torch.stack([torch.sqrt(((X - th) ** 2).sum(dim=1)) for th in theta], dim=1)
        raise ValueError(self.ftype)

    def _powers(self, dim, degree):
        """|α| = degree인 다중지수 α 전부."""
        if dim == 1:
            yield (degree,)
            return
        for v in range(degree + 1):
            for rest in self._powers(dim - 1, degree - v):
                yield (v,) + rest

    def _monomials(self, X):
        """x ↦ (x^α)_{|α|=m}. autograd를 위해 in-place 연산 없이 구성."""
        cols = []
        for power in self._powers(X.shape[1], self.degree):
            col = torch.ones(X.shape[0], dtype=X.dtype)
            for i, p in enumerate(power):
                if p:
                    col = col * X[:, i] ** p
            cols.append(col)
        return torch.stack(cols, dim=1)

    def theta_dim(self, d):
        if self.ftype == "poly":
            return len(list(self._powers(d, self.degree)))
        return d

    def _project_to_omega(self, th):
        """θ를 Ω_θ 위로: 단위구(circular는 반지름 r 구)."""
        th = th / torch.sqrt((th ** 2).sum(dim=1, keepdim=True))
        return th * self.radius if self.ftype == "circular" else th

    def sample_theta(self, d, n):
        return self._project_to_omega(torch.randn(n, self.theta_dim(d)))

    # ---- Algorithm 1: GSW ----------------------------------------------
    def gsw(self, X, Y, theta=None, p=2):
        if theta is None:
            theta = self.sample_theta(X.shape[1], self.nofprojections)
        Xs, _ = torch.sort(self.defining_function(X, theta), dim=0)
        Ys, _ = torch.sort(self.defining_function(Y, theta), dim=0)
        diff = Xs - Ys
        if self.distance_mode == "mean":
            return torch.mean(torch.abs(diff) ** p) ** (1.0 / p)
        if self.distance_mode == "sum":
            return torch.sqrt(torch.sum(diff ** 2))
        raise ValueError(self.distance_mode)

    # ---- Algorithm 2: max-GSW ------------------------------------------
    def max_gsw(self, X, Y, iterations=50, lr=1e-3, p=2):
        theta = self.sample_theta(X.shape[1], 1).requires_grad_(True)
        optimizer = optim.Adam([theta], lr=lr)
        for _ in range(iterations):
            optimizer.zero_grad()
            (-self.gsw(X, Y, theta, p=p)).backward()   # gradient ascent
            optimizer.step()
            with torch.no_grad():
                theta.data = self._project_to_omega(theta.data)
        self.theta = theta.detach()
        return self.gsw(X, Y, self.theta, p=p)


# ============================================================================
# 데이터와 평가
# ============================================================================
def load_target(name, n_samples, seed):
    rng = np.random.RandomState(seed)
    if name == "swiss_roll":
        temp = make_swiss_roll(n_samples=n_samples, random_state=seed)[0][:, (0, 2)]
        temp /= np.abs(temp).max()
    elif name == "half_moons":
        temp = make_moons(n_samples=n_samples, random_state=seed)[0]
        temp /= np.abs(temp).max()
    elif name == "8gaussians":
        s = 1 / np.sqrt(2)
        centers = 2.0 * np.array([(1, 0), (-1, 0), (0, 1), (0, -1),
                                  (s, s), (s, -s), (-s, s), (-s, -s)])
        idx = rng.choice(len(centers), size=n_samples)
        temp = (centers[idx] + rng.randn(n_samples, 2) * 0.02) / 1.414
    elif name == "25gaussians":
        grid = np.array([(2 * x, 2 * y) for x in range(-2, 3) for y in range(-2, 3)])
        temp = np.repeat(grid, n_samples // 25, axis=0)
        temp = temp + rng.randn(*temp.shape) * 0.05
        rng.shuffle(temp)
        temp /= 2.828
    elif name == "circle":
        temp, y = make_circles(n_samples=2 * n_samples, random_state=seed)
        temp = temp[y == 0]
    else:
        raise ValueError(name)
    return torch.tensor(np.asarray(temp), dtype=torch.float32)


def w2_exact(X, Y):
    """정확한 W2. ot.dist 기본 비용이 제곱 유클리드라 emd2는 W2²를 준다 → sqrt."""
    Xn, Yn = X.detach().numpy().astype(np.float64), Y.detach().numpy().astype(np.float64)
    a = np.full(len(Xn), 1 / len(Xn))
    b = np.full(len(Yn), 1 / len(Yn))
    return float(np.sqrt(max(ot.emd2(a, b, ot.dist(Xn, Yn)), 0.0)))


# ============================================================================
# 그래디언트 흐름: Y ← Y - Adam(∇_Y GSW(X, Y))
# ============================================================================
def _loss(model, X, Y, is_max, inner_iters, inner_lr):
    if is_max:
        model.max_gsw(X, Y.detach(), iterations=inner_iters, lr=inner_lr)
        return model.gsw(X, Y, model.theta)        # θ* 고정, Y로만 미분
    return model.gsw(X, Y)


def flow_independent(X, Y0, model, is_max, n_iters, outer_lr=1e-2,
                     inner_iters=50, inner_lr=1e-3, eval_every=None):
    """defining function 하나로 흐름 실행. eval_every를 주면 W2 곡선도 반환."""
    Y = Y0.clone().requires_grad_(True)
    optimizer = optim.Adam([Y], lr=outer_lr)
    curve = []
    for it in range(n_iters):
        optimizer.zero_grad()
        _loss(model, X, Y, is_max, inner_iters, inner_lr).backward()
        optimizer.step()
        if eval_every and (it % eval_every == 0 or it == n_iters - 1):
            curve.append(w2_exact(X, Y))
    return Y.detach(), curve


def flow_cumulative(X, Y0, models_per_column, is_max, n_iters, outer_lr=1e-2,
                    inner_iters=250, inner_lr=1e-2):
    """공식 노트북(GSW_flows_comparison.ipynb) 구조:
    k번째 열은 0..k번째 defining function의 손실을 더해서 최적화한다.
    (Linear 열 = Linear, Poly3 열 = Linear + Poly3, Poly5 열 = Linear + Poly3 + Poly5)"""
    K = len(models_per_column)
    Ys = [Y0.clone().requires_grad_(True) for _ in range(K)]
    optimizers = [optim.Adam([Y], lr=outer_lr) for Y in Ys]
    for _ in range(n_iters):
        for k in range(K):
            loss = sum(_loss(g, X, Ys[k], is_max, inner_iters, inner_lr)
                       for g in models_per_column[k])
            optimizers[k].zero_grad()
            loss.backward()
            optimizers[k].step()
    return [Y.detach() for Y in Ys]
