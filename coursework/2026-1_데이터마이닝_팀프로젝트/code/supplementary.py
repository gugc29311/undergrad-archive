"""노이즈 필터·불균형 처리 방식을 정할 때 비교한 추가 실험.

실행: python supplementary.py [LSWMD.pkl 경로]

  S1. class_weight='balanced' 베이스라인과 Custom SMOTE 비교
  S2. 'none' 웨이퍼의 불량 밀도 조사 (density_threshold 근거)
  S3. 노이즈 제거 방식 비교: 필터 없음 / 3x3 중앙값 / 방향1 크기 기반 / 방향2 밀도 적응형 / 방향3 고립도 기반
  S4. density_threshold 0.20~0.50 탐색
  S5. Random Forest MDI vs XGBoost Permutation 중요도 비교

S3·S4는 설정마다 2.5만 장의 피처를 다시 뽑으므로 시간이 오래 걸린다.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.ndimage import label as nd_label, median_filter, distance_transform_edt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.inspection import permutation_importance
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

from features import load_wm811k, remove_wafer_noise, build_feature_frame, FEATURES_15

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
_installed = {f.name for f in font_manager.fontManager.ttflist}
for _font in ['Malgun Gothic', 'AppleGothic', 'NanumGothic', 'Noto Sans CJK KR']:
    if _font in _installed:
        plt.rcParams['font.family'] = _font
        break
plt.rcParams['axes.unicode_minus'] = False

HERE    = os.path.dirname(os.path.abspath(__file__))
DATA    = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'data', 'LSWMD.pkl')
FIG_DIR = os.path.join(HERE, '..', 'results', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

XGB_PARAMS = dict(n_estimators=100, max_depth=8, learning_rate=0.08,
                  subsample=0.8, colsample_bytree=0.8,
                  random_state=42, eval_metric='mlogloss', n_jobs=-1)


# ============================================================
# 노이즈 제거 대안들
# ============================================================
def no_filter(wafer_map):
    return wafer_map


def median_3x3(wafer_map):
    """초기 방식: 3x3 중앙값 필터에서 살아남지 못한 불량 픽셀을 정상(1)으로 바꿈"""
    defect = (wafer_map == 2).astype(np.uint8)
    kept = median_filter(defect, size=3)
    clean = wafer_map.copy()
    clean[(defect == 1) & (kept == 0)] = 1
    return clean


def size_filter(wafer_map, min_cluster_size=3):
    """방향 1: 모든 웨이퍼에 같은 최소 클러스터 크기 적용"""
    clean = wafer_map.copy()
    labeled, n = nd_label(wafer_map == 2)
    if n == 0:
        return clean
    sizes = np.bincount(labeled.ravel())
    small = np.isin(labeled, np.where(sizes < min_cluster_size)[0]) & (labeled > 0)
    clean[small] = 1
    return clean


def isolation_filter(wafer_map, max_size=3, isolation_threshold=3.0):
    """방향 3: 작은 클러스터 중 다른 불량과 isolation_threshold 칸보다 멀리 떨어진 것만 제거"""
    defect = (wafer_map == 2)
    labeled, n = nd_label(defect)
    clean = wafer_map.copy()
    sizes = np.bincount(labeled.ravel()) if n else []
    for i in range(1, n + 1):
        if sizes[i] >= max_size:
            continue
        cluster = (labeled == i)
        others = defect & ~cluster
        if not others.any():
            clean[cluster] = 1
            continue
        # 다른 불량 픽셀까지의 거리
        dist = distance_transform_edt(~others)
        if dist[cluster].min() > isolation_threshold:
            clean[cluster] = 1
    return clean


# ============================================================
# 공통 평가: 15개 피처 + Custom SMOTE + RF/XGB Macro F1
# ============================================================
df, df_filtered = load_wm811k(DATA)
y_all = df_filtered['failureLabel']
train_idx, test_idx = train_test_split(df_filtered.index, test_size=0.2,
                                       random_state=42, stratify=y_all)
le = LabelEncoder().fit(y_all)
y_train = le.transform(y_all.loc[train_idx])
y_test  = le.transform(y_all.loc[test_idx])

_, cnt = np.unique(y_train, return_counts=True)
max_samples = cnt.max()
CUSTOM = {c: int(max_samples * 1.2) if le.classes_[c] == 'Scratch' else max_samples
          for c in np.unique(y_train)}


def evaluate(F, use_smote=True, class_weight=None):
    X_tr, X_te = F.loc[train_idx, FEATURES_15], F.loc[test_idx, FEATURES_15]
    y_tr = y_train
    if use_smote:
        X_tr, y_tr = SMOTE(sampling_strategy=CUSTOM, random_state=42).fit_resample(X_tr, y_tr)
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1,
                                class_weight=class_weight).fit(X_tr, y_tr)
    xgb = XGBClassifier(**XGB_PARAMS).fit(X_tr, y_tr)
    return (f1_score(y_test, rf.predict(X_te), average='macro'),
            f1_score(y_test, xgb.predict(X_te), average='macro'), rf, xgb)


print("기본 피처(적응형 필터) 추출 중...")
F_adaptive = build_feature_frame(df_filtered['waferMap'].apply(remove_wafer_noise))


# ── S1. class_weight='balanced' 베이스라인 ─────────────────────
print("\n" + "=" * 60)
print("[S1] 클래스 불균형 처리 방식 비교 (15개 피처, 적응형 필터)")
print("=" * 60)
rf_none, xgb_none, _, _ = evaluate(F_adaptive, use_smote=False)
rf_bal, _, _, _         = evaluate(F_adaptive, use_smote=False, class_weight='balanced')
rf_sm, xgb_sm, rf_final, xgb_final = evaluate(F_adaptive, use_smote=True)
print(f"  처리 없음                    RF {rf_none:.4f}  XGB {xgb_none:.4f}")
print(f"  class_weight='balanced'      RF {rf_bal:.4f}")
print(f"  Custom SMOTE (최종)          RF {rf_sm:.4f}  XGB {xgb_sm:.4f}")


# ── S2. 'none' 웨이퍼의 불량 밀도 ───────────────────────────────
print("\n" + "=" * 60)
print("[S2] 'none' 웨이퍼(정상 레이블)의 불량 밀도 분포")
print("=" * 60)
none_maps = df[df['failureType'].apply(lambda x: len(x) > 0 and x[0][0] == 'none')]['waferMap']
if len(none_maps) > 20000:
    none_maps = none_maps.sample(20000, random_state=42)


def density(m):
    valid = np.sum(m != 0)
    return np.sum(m == 2) / valid if valid else 0


none_density = none_maps.apply(density)
random_density = df_filtered.loc[y_all == 'Random', 'waferMap'].apply(density)
print(none_density.describe(percentiles=[.05, .25, .5, .75, .95, .99]).round(4))
print(f"  0.2 초과 비율: {(none_density > 0.2).mean() * 100:.2f}%")
print(f"  Random 패턴 평균 밀도: {random_density.mean():.3f}")

plt.figure(figsize=(8, 4.5))
plt.hist(none_density, bins=60, alpha=0.7, label="'none' 웨이퍼", density=True)
plt.hist(random_density, bins=60, alpha=0.6, label='Random 패턴', density=True)
plt.axvline(0.35, color='red', ls='--', label='density_threshold = 0.35')
plt.xlabel('불량 밀도 (불량 다이 / 유효 다이)')
plt.ylabel('밀도')
plt.title("'none' 웨이퍼와 Random 패턴의 불량 밀도 분포")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'none_vs_random_density.png'), dpi=150)
plt.close()


# ── S3. 노이즈 제거 방식 비교 ───────────────────────────────────
print("\n" + "=" * 60)
print("[S3] 노이즈 제거 방식별 Macro F1 (15개 피처, Custom SMOTE)")
print("=" * 60)
filters = {
    '필터 없음':           no_filter,
    '3x3 중앙값 필터':     median_3x3,
    '방향1 크기 기반(3)':  size_filter,
    '방향2 밀도 적응형':   None,  # 이미 계산한 F_adaptive 사용
    '방향3 고립도 기반':   isolation_filter,
}
s3_rows = []
for name, fn in filters.items():
    F = F_adaptive if fn is None else build_feature_frame(df_filtered['waferMap'].apply(fn))
    rf_f1, xgb_f1, _, _ = evaluate(F)
    s3_rows.append((name, rf_f1, xgb_f1))
    print(f"  {name:<16} RF {rf_f1:.4f}  XGB {xgb_f1:.4f}")


# ── S4. density_threshold 탐색 ─────────────────────────────────
print("\n" + "=" * 60)
print("[S4] density_threshold 탐색 (SIZE_CONSERVATIVE=3, SIZE_AGGRESSIVE=4)")
print("=" * 60)
s4_rows = []
for th in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
    F = F_adaptive if th == 0.35 else build_feature_frame(
        df_filtered['waferMap'].apply(lambda m: remove_wafer_noise(m, density_threshold=th)))
    rf_f1, xgb_f1, _, _ = evaluate(F)
    s4_rows.append((th, rf_f1, xgb_f1))
    print(f"  threshold {th:.2f}  RF {rf_f1:.4f}  XGB {xgb_f1:.4f}")

ths, rfs, xgbs = zip(*s4_rows)
plt.figure(figsize=(7, 4))
plt.plot(ths, rfs, 'o-', label='Random Forest')
plt.plot(ths, xgbs, 's-', label='XGBoost')
plt.axvline(0.35, color='gray', ls=':')
plt.xlabel('density_threshold')
plt.ylabel('Macro F1')
plt.title('density_threshold에 따른 Macro F1')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'density_threshold_sweep.png'), dpi=150)
plt.close()


# ── S5. RF MDI vs XGB Permutation ──────────────────────────────
print("\n" + "=" * 60)
print("[S5] Random Forest MDI vs XGBoost Permutation Importance")
print("=" * 60)
X_te = F_adaptive.loc[test_idx, FEATURES_15]
perm = permutation_importance(xgb_final, X_te, y_test, n_repeats=5,
                              random_state=42, n_jobs=-1, scoring='f1_macro')
imp = pd.DataFrame({
    'RF MDI': rf_final.feature_importances_,
    'XGB Permutation': perm.importances_mean,
}, index=FEATURES_15)
imp['MDI 순위'] = imp['RF MDI'].rank(ascending=False).astype(int)
imp['Permutation 순위'] = imp['XGB Permutation'].rank(ascending=False).astype(int)
print(imp.sort_values('MDI 순위').round(4).to_string())
top5 = set(imp.nsmallest(5, 'MDI 순위').index) & set(imp.nsmallest(5, 'Permutation 순위').index)
print(f"\n  두 방법 모두 Top 5인 피처: {sorted(top5)}")

fig, axes = plt.subplots(1, 2, figsize=(13, 6))
for ax, col, color in zip(axes, ['RF MDI', 'XGB Permutation'], ['#4472C4', '#C0504D']):
    s = imp[col].sort_values()
    ax.barh(s.index, s.values, color=color)
    ax.set_title(col)
    ax.grid(axis='x', alpha=0.3)
plt.suptitle('피처 중요도 비교: RF MDI vs XGBoost Permutation (Macro F1)', fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'mdi_vs_permutation.png'), dpi=150)
plt.close()

print(f"\n그림 저장 위치: {os.path.abspath(FIG_DIR)}")
