"""경로, 데이터 로드, 논문 5단계 파이프라인 구성 요소(EM, SMOTE, Modified MeanDiff), 평가 함수.

EM, SMOTE, Modified MeanDiff는 논문 수식과 코드가 1:1로 대응하도록 직접 구현했고,
scikit-learn은 Step 5의 분류 모델(DT, LR, k-NN, SVM)에만 쓴다.
"""
import os
import sys
import warnings

os.environ.setdefault('LOKY_MAX_CPU_COUNT', '4')   # Windows에서 joblib 코어 수 탐지 경고 방지
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
for f in ['Malgun Gothic', 'AppleGothic', 'NanumGothic']:
    if f in {x.name for x in matplotlib.font_manager.fontManager.ttflist}:
        plt.rcParams['font.family'] = f
        break
plt.rcParams['axes.unicode_minus'] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(ROOT, 'data', 'uci-secom.csv')
FIG_DIR = os.path.join(ROOT, 'results', 'figures')
TAB_DIR = os.path.join(ROOT, 'results', 'tables')
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

RANDOM_STATE = 42
MODELS = ['Decision Tree', 'Logistic Regression', 'k-NN', 'SVM']
METRICS = ['Accuracy', 'TP Rate', 'FP Rate', 'Precision', 'F-measure']


def header(title):
    print('\n' + '=' * 72 + f'\n{title}\n' + '=' * 72)


def save_fig(name, dpi=150):
    plt.savefig(os.path.join(FIG_DIR, name), dpi=dpi, bbox_inches='tight')
    plt.close()


def save_table(df, name, index=True):
    df.to_csv(os.path.join(TAB_DIR, name), index=index, encoding='utf-8-sig')


def load_secom():
    """X: 590개 센서(열 이름 '0'~'589'), y: 1 = Fail(불량, 관심 클래스), 0 = Pass.
    원 CSV는 -1 = Pass, 1 = Fail이고, 논문은 y=1을 Pass로 쓴다(부호 반대)."""
    df = pd.read_csv(DATA_FILE)
    y = (df['Pass/Fail'] == 1).astype(int).rename('Fail')
    X = df.drop(columns=['Time', 'Pass/Fail'])
    return X, y, df['Pass/Fail']


# ── 토이 예제 ──────────────────────────────────────────────
STRONG = ['59', '103', '28', '129']   # 590개 전체 Welch t-통계량 상위 (Fail/Pass 구분력 강함)
WEAK = ['2', '108', '105', '132']     # t-통계량 최하위 (사실상 노이즈)


def build_toy(X, y, n_pass=180, n_fail=20, random_state=RANDOM_STATE):
    """강한 신호 4개 + 약한 신호 4개 feature, Pass 180 + Fail 20 (9:1)."""
    rng = np.random.RandomState(random_state)
    sel_pass = rng.choice(y[y == 0].index.to_numpy(), size=n_pass, replace=False)
    sel_fail = rng.choice(y[y == 1].index.to_numpy(), size=n_fail, replace=False)
    idx = np.concatenate([sel_pass, sel_fail])
    Xs = X.loc[idx, STRONG + WEAK].copy()
    Xs.columns = ['X' + c for c in STRONG + WEAK]
    ys = y.loc[idx].copy()
    order = rng.permutation(len(idx))
    return Xs.iloc[order].reset_index(drop=True), ys.iloc[order].reset_index(drop=True)


# ── Step 1. Data cleaning ─────────────────────────────────
def remove_constant_features(X):
    nunique = X.nunique(dropna=True)
    const = nunique[nunique <= 1].index.tolist()
    return X.drop(columns=const), const


def outliers_to_nan(X):
    """평균 ± 3σ를 벗어난 셀을 NaN으로 바꾼다 (셀 단위, 다음 단계 EM이 채움)."""
    Xc = X.copy()
    counts = {}
    for c in X.columns:
        m, s = X[c].mean(), X[c].std()
        f = ((X[c] - m).abs() > 3 * s).fillna(False) if s > 0 else pd.Series(False, index=X.index)
        Xc.loc[f, c] = np.nan
        counts[c] = int(f.sum())
    return Xc, counts


def inject_missing(X, rate, random_state=RANDOM_STATE):
    """feature별로 rate 비율만큼 무작위 삭제 (논문 Section 4: "randomly delete 80% of the data for each feature")."""
    rng = np.random.RandomState(random_state)
    Xm = X.copy()
    for c in Xm.columns:
        idx = rng.choice(len(Xm), size=int(round(len(Xm) * rate)), replace=False)
        Xm.iloc[idx, Xm.columns.get_loc(c)] = np.nan
    return Xm


# ── Step 2. EM imputation ─────────────────────────────────
def _fill_conditional(data, mu, Sigma):
    """다변량정규분포 조건부 평균 E[x_miss | x_obs]로 결측을 채운다 (= X_obs에 대한 선형회귀)."""
    miss_mask = np.isnan(data)
    completed = data.copy()
    patterns = {}
    for i in range(len(data)):
        patterns.setdefault(tuple(miss_mask[i]), []).append(i)
    for pattern, rows in patterns.items():
        miss = np.array(pattern)
        if not miss.any():
            continue
        obs, rows = ~miss, np.array(rows)
        if obs.any():
            Soo_inv = np.linalg.pinv(Sigma[np.ix_(obs, obs)])
            Smo = Sigma[np.ix_(miss, obs)]
            completed[np.ix_(rows, miss)] = mu[miss] + (data[np.ix_(rows, obs)] - mu[obs]) @ Soo_inv.T @ Smo.T
        else:
            completed[np.ix_(rows, miss)] = mu[miss]
    return completed


def em_impute(X, max_iter=200, tol=1e-5, return_params=False):
    """E-step: 현재 (μ, Σ)로 결측을 조건부 평균으로 채움 / M-step: 채운 데이터로 (μ, Σ) 재추정.
    수치 안정을 위해 표준화한 공간에서 반복하고 원래 단위로 되돌린다."""
    raw = X.to_numpy(dtype=float)
    col_mean, col_std = np.nanmean(raw, axis=0), np.nanstd(raw, axis=0)
    col_std[col_std == 0] = 1.0
    data = (raw - col_mean) / col_std
    n, p = data.shape
    miss_mask = np.isnan(data)
    mu = np.nanmean(data, axis=0)
    Sigma = np.cov(np.where(miss_mask, np.tile(mu, (n, 1)), data), rowvar=False) + np.eye(p) * 1e-6
    history = []
    for it in range(max_iter):
        mu_old, Sigma_old = mu.copy(), Sigma.copy()
        completed = _fill_conditional(data, mu, Sigma)
        mu = completed.mean(axis=0)
        Sigma = np.cov(completed, rowvar=False) + np.eye(p) * 1e-6
        delta = max(np.max(np.abs(mu - mu_old)), np.max(np.abs(Sigma - Sigma_old)))
        history.append(delta)
        if delta < tol:
            break
    out = pd.DataFrame(completed * col_std + col_mean, columns=X.columns, index=X.index)
    info = {'iterations': it + 1, 'converged': delta < tol, 'history': history}
    if return_params:
        info['params'] = (mu, Sigma, col_mean, col_std)
    return out, info


def em_transform(X, params):
    """학습 데이터에서 추정한 (μ, Σ)로 새 데이터의 결측을 채운다 (test에는 fit하지 않음)."""
    mu, Sigma, col_mean, col_std = params
    data = (X.to_numpy(dtype=float) - col_mean) / col_std
    return pd.DataFrame(_fill_conditional(data, mu, Sigma) * col_std + col_mean,
                        columns=X.columns, index=X.index)


# ── Step 3. SMOTE ─────────────────────────────────────────
def smote(X, y, k=5, random_state=RANDOM_STATE):
    """소수(Fail) 표본 x_start와 k=5 이웃 중 하나 x_nn 사이에 x_start + u·(x_nn − x_start), u~U(0,1)을
    만들어 Fail 수가 Pass 수와 같아질 때까지 반복 (논문 Fig. 2)."""
    rng = np.random.RandomState(random_state)
    Xv, yv = X.to_numpy(dtype=float), y.to_numpy()
    min_idx = np.where(yv == 1)[0]
    n_needed = (yv == 0).sum() - len(min_idx)
    if n_needed <= 0:
        return X.copy(), y.copy()
    Xmin = Xv[min_idx]
    dist = np.sqrt(((Xmin[:, None, :] - Xmin[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(dist, np.inf)
    k_eff = min(k, len(min_idx) - 1)
    nn_idx = np.argsort(dist, axis=1)[:, :k_eff]
    synth = []
    for _ in range(n_needed):
        s = rng.randint(0, len(min_idx))
        nn = nn_idx[s, rng.randint(0, k_eff)]
        synth.append(Xmin[s] + rng.uniform(0, 1, size=Xv.shape[1]) * (Xmin[nn] - Xmin[s]))
    X_new = np.vstack([Xv, np.array(synth)])
    y_new = np.concatenate([yv, np.ones(len(synth), dtype=int)])
    return pd.DataFrame(X_new, columns=X.columns), pd.Series(y_new, name=y.name)


# ── Step 4. Modified MeanDiff ─────────────────────────────
def modified_meandiff(X, y):
    """T_j = |Fail 평균 − Pass 평균| / √(Fail 분산/n_fail + Pass 분산/n_pass)  (논문 Eqs. 1–5, Welch t).
    결측이 남아 있으면(Step 2를 건너뛰는 비교 실험) 있는 값만으로 계산한다."""
    rows = []
    for c in X.columns:
        xf, xp = X.loc[y == 1, c].dropna(), X.loc[y != 1, c].dropna()
        denom = np.sqrt(xf.var(ddof=1) / max(len(xf), 1) + xp.var(ddof=1) / max(len(xp), 1))
        rows.append({'Feature': c, 'Fail 평균': xf.mean(), 'Pass 평균': xp.mean(),
                     'T_j': abs(xf.mean() - xp.mean()) / denom if denom > 0 else np.nan})
    out = pd.DataFrame(rows).sort_values('T_j', ascending=False).reset_index(drop=True)
    out.insert(0, '순위', np.arange(1, len(out) + 1))
    return out


def original_meandiff(X, y):
    """Kerdprasop & Kerdprasop(2011)의 원래 MeanDiff: 분산을 고려하지 않은 |평균 차이|."""
    rows = [{'Feature': c, 'MeanDiff': abs(X.loc[y == 1, c].mean() - X.loc[y != 1, c].mean())}
            for c in X.columns]
    out = pd.DataFrame(rows).sort_values('MeanDiff', ascending=False).reset_index(drop=True)
    out.insert(0, '순위', np.arange(1, len(out) + 1))
    return out


def select_top(rank, top_frac=0.10, min_features=1):
    """논문 기준 상위 10%. feature가 8개뿐인 토이 예제에서는 최소 3개로 둔다."""
    k = max(int(np.ceil(len(rank) * top_frac)), min_features)
    return rank.head(k)['Feature'].tolist()


# ── Step 5. Evaluation ────────────────────────────────────
def paper_metrics(y_true, y_pred):
    """논문 Fig. 4의 5개 지표, positive class = Fail."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    TP = int(((y_true == 1) & (y_pred == 1)).sum()); FN = int(((y_true == 1) & (y_pred != 1)).sum())
    FP = int(((y_true != 1) & (y_pred == 1)).sum()); TN = int(((y_true != 1) & (y_pred != 1)).sum())
    P, N = TP + FN, FP + TN
    return {'Accuracy': (TP + TN) / (P + N), 'TP Rate': TP / P if P else np.nan,
            'FP Rate': FP / N if N else np.nan,
            'Precision': TP / (TP + FP) if TP + FP else np.nan,
            'F-measure': 2 * TP / (2 * TP + FP + FN) if 2 * TP + FP + FN else np.nan,
            'TP': TP, 'FN': FN, 'FP': FP, 'TN': TN}


class PartialDistanceKNN:
    """결측이 남아 있어도 두 wafer가 함께 관측한 feature만으로 거리를 재는 k-NN (논문 Sec 4.1)."""
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_, self.y_ = np.asarray(X, dtype=float), np.asarray(y)
        return self

    def predict(self, X):
        preds = []
        for q in np.asarray(X, dtype=float):
            d = []
            for r in self.X_:
                obs = ~np.isnan(q) & ~np.isnan(r)
                d.append(np.sqrt(np.mean((q[obs] - r[obs]) ** 2)) if obs.any() else np.inf)
            vals, cnt = np.unique(self.y_[np.argsort(d)[:self.k]], return_counts=True)
            preds.append(vals[np.argmax(cnt)])
        return np.array(preds)


def evaluate_models(Xtr, Xte, ytr, yte, random_state=RANDOM_STATE):
    """DT/LR/k-NN/SVM (scikit-learn 기본값). 결측이 남아 있으면 LR·SVM은 계수를 추정할 수 없어 None."""
    has_missing = Xtr.isna().any().any() or Xte.isna().any().any()
    res = {'Decision Tree': paper_metrics(yte, DecisionTreeClassifier(random_state=random_state)
                                          .fit(Xtr, ytr).predict(Xte))}
    if has_missing:
        res['Logistic Regression'] = res['SVM'] = None
        res['k-NN'] = paper_metrics(yte, PartialDistanceKNN(5).fit(Xtr, ytr).predict(Xte))
    else:
        res['Logistic Regression'] = paper_metrics(yte, LogisticRegression(max_iter=1000).fit(Xtr, ytr).predict(Xte))
        res['k-NN'] = paper_metrics(yte, KNeighborsClassifier(5).fit(Xtr, ytr).predict(Xte))
        res['SVM'] = paper_metrics(yte, SVC().fit(Xtr, ytr).predict(Xte))
    return res


def results_table(res):
    return pd.DataFrame({m: (res[m] or {k: np.nan for k in METRICS}) for m in MODELS}).T[METRICS].astype(float)
