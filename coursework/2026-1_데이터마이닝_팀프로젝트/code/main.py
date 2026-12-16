"""웨이퍼맵 불량 패턴 분류 — 3조 최종 파이프라인

실행: python main.py [LSWMD.pkl 경로]
  경로를 주지 않으면 ../data/LSWMD.pkl 을 읽는다.
  그림은 ../results/figures/ 에 저장된다.

흐름
  1. EDA
  2. 적응형 노이즈 제거 → 15차원 피처 추출
  3. 층화 분할(8:2) → Custom SMOTE (Scratch만 1.2배 과증식)
  4. Random Forest / XGBoost 학습·평가 (Macro F1, Confusion Matrix)
  5. Permutation Importance, 클래스별 중요도 Heatmap
  6. 대조 실험: 노이즈 필터 전후, 14 vs 15 피처 × SMOTE 4대 대조군, 단계별 Scratch 개선 추적
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, confusion_matrix
from sklearn.inspection import permutation_importance
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

from features import (load_wm811k, remove_wafer_noise, build_feature_frame,
                      FEATURES_14, FEATURES_15)

# ── 출력·폰트 설정 ─────────────────────────────────────────────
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


def save_fig(name, **kw):
    plt.savefig(os.path.join(FIG_DIR, name), dpi=150, bbox_inches='tight', **kw)
    plt.close()


# ============================================================
# 데이터 로드
# ============================================================
df, df_filtered = load_wm811k(DATA)
print("Success: Raw Data Loaded.")


# ============================================================
# EDA
# ============================================================
print("=" * 70)
print("[EDA 1] 원본 데이터셋 기본 구조")
print("=" * 70)
print(f"Shape: {df.shape}")
print("Columns:", list(df.columns))
print("Dtypes:\n", df.dtypes)

print("\n" + "=" * 70)
print("[EDA 2] waferMap 첫 번째 요소 타입 검증")
print("=" * 70)
first_element = df['waferMap'].iloc[0]
print(f"type: {type(first_element)}")
print(f"numpy array: {isinstance(first_element, np.ndarray)}")

print("\n" + "=" * 70)
print("[EDA 3] 불량 패턴별 샘플 수 분포")
print("=" * 70)
class_counts_all = df_filtered['failureLabel'].value_counts()
print(class_counts_all)
print(f"총 유효 불량 수량: {len(df_filtered)}")

print("\n" + "=" * 70)
print("[EDA 4] waferMap 해상도(Shape)별 빈도 Top 10")
print("=" * 70)
print(df_filtered['waferMap'].apply(lambda x: x.shape).value_counts().head(10))

# 클래스 분포 막대그래프 (데이터에서 직접 계산)
MINORITY = ('Near-full', 'Near-Full', 'Scratch', 'Random', 'Donut')
classes_dist = class_counts_all.index.tolist()
counts_dist  = class_counts_all.values.tolist()
colors_dist  = ['#C0504D' if c in MINORITY else '#4472C4' for c in classes_dist]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(classes_dist, counts_dist, color=colors_dist, edgecolor='white', linewidth=0.5)
for bar, cnt in zip(bars, counts_dist):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(counts_dist) * 0.01,
            f'{cnt:,}', ha='center', va='bottom', fontsize=10.5, fontweight='bold')
ax.set_ylabel('Sample Count', fontsize=12)
ax.set_title(f'Class Distribution of Defect Wafers (WM-811K, N = {len(df_filtered):,})',
             fontsize=12, fontweight='bold', pad=12)
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
ax.set_ylim(0, max(counts_dist) * 1.19)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.legend(handles=[mpatches.Patch(facecolor='#4472C4', label='다수 클래스'),
                   mpatches.Patch(facecolor='#C0504D', label='소수 클래스 (Near-Full, Scratch, Random, Donut)')],
          fontsize=10)
plt.tight_layout()
save_fig('class_distribution.png')

# 100매 무작위 샘플 그리드
sample_df = df_filtered.sample(min(100, len(df_filtered)), random_state=42)
fig, axes = plt.subplots(10, 10, figsize=(15, 15))
for i, ax in enumerate(axes.flat):
    if i < len(sample_df):
        wafer = sample_df.iloc[i]
        ax.imshow(wafer['waferMap'])
        ax.set_title(wafer['failureLabel'], fontsize=7, fontweight='bold')
    ax.axis('off')
plt.suptitle("WM811K Raw Wafer Map 100-Sample Grid (EDA)", fontsize=16, fontweight='bold', y=0.98)
plt.tight_layout()
save_fig('eda_100sample_grid.png')

# 클래스별 대표 웨이퍼맵
cmap_wafer = ListedColormap(['#3a1f5d', '#048A81', '#FFD166'])  # 미검사=보라, 정상=청록, 불량=노랑
classes_sorted = sorted(df_filtered['failureLabel'].unique())
fig, axes = plt.subplots(2, 4, figsize=(14, 7), facecolor='white')
for i, cls in enumerate(classes_sorted):
    sample = df_filtered[df_filtered['failureLabel'] == cls].iloc[0]['waferMap']
    axes.flatten()[i].imshow(sample, cmap=cmap_wafer, vmin=0, vmax=2, interpolation='nearest')
    axes.flatten()[i].set_title(cls, fontsize=13, fontweight='bold', color='#1a1a2e', pad=8)
    axes.flatten()[i].axis('off')
plt.tight_layout(pad=1.5)
save_fig('class_samples.png', facecolor='white')


# ============================================================
# 전처리: 적응형 노이즈 제거
# ============================================================
print("\n노이즈 제거 중...")
clean_maps = df_filtered['waferMap'].apply(remove_wafer_noise)

# 전처리 전후 비교
fig, axes = plt.subplots(len(classes_sorted), 2, figsize=(6, len(classes_sorted) * 2.2))
fig.suptitle('전처리 전후 웨이퍼맵 비교 (클래스별)', fontsize=13, fontweight='bold')
for i, cls in enumerate(classes_sorted):
    idx = df_filtered[df_filtered['failureLabel'] == cls].index[0]
    axes[i, 0].imshow(df_filtered.loc[idx, 'waferMap'], cmap='viridis')
    axes[i, 0].set_title(f'{cls}  전처리 전', fontsize=8, fontweight='bold')
    axes[i, 0].axis('off')
    axes[i, 1].imshow(clean_maps.loc[idx], cmap='viridis')
    axes[i, 1].set_title(f'{cls}  전처리 후', fontsize=8, fontweight='bold')
    axes[i, 1].axis('off')
plt.tight_layout()
save_fig('wafermap_preprocessing_comparison.png')


# ============================================================
# 피처 추출 (노이즈 제거 후 / 제거 전 모두 계산해 두고 실험마다 골라 씀)
# ============================================================
print("피처 추출 중 (노이즈 제거 후)...")
F_clean = build_feature_frame(clean_maps)
print("피처 추출 중 (노이즈 제거 전, 대조 실험용)...")
F_raw = build_feature_frame(df_filtered['waferMap'])

X = F_clean[FEATURES_15]
y = df_filtered['failureLabel']

null_counts = X.isnull().sum()
print("피처 결측치 없음 — 검증 완료" if null_counts.sum() == 0 else null_counts[null_counts > 0])


# ============================================================
# 데이터 분할 및 클래스 불균형 처리
# ============================================================
X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
train_idx, test_idx = X_train_raw.index, X_test_raw.index

le = LabelEncoder()
y_train = le.fit_transform(y_train_raw)
y_test  = le.transform(y_test_raw)

print(f"\n데이터 분할 완료 — Train: {len(X_train_raw):,}개 (80%), Test: {len(X_test_raw):,}개 (20%)")
print("\nTrain 세트 클래스 비율 (%):")
print((y_train_raw.value_counts(normalize=True) * 100).round(2))
print("\nTest 세트 클래스 비율 (%):")
print((y_test_raw.value_counts(normalize=True) * 100).round(2))

unique, counts = np.unique(y_train, return_counts=True)
class_counts = dict(zip(unique, counts))
max_samples  = max(class_counts.values())

# Custom SMOTE: Scratch만 최다 클래스의 1.2배, 나머지는 최다 클래스 수준으로 증식
custom_strategy = {
    cls: int(max_samples * 1.2) if le.classes_[cls] == 'Scratch' else max_samples
    for cls in class_counts
}
# 표준 SMOTE: 모든 클래스를 최다 클래스 수준으로
standard_strategy = {cls: max_samples for cls in class_counts}


def smote(X_tr, strategy):
    return SMOTE(sampling_strategy=strategy, random_state=42).fit_resample(X_tr, y_train)


X_train_smote, y_train_smote = smote(X_train_raw, custom_strategy)


# ============================================================
# 모델 학습 (Random Forest, XGBoost)
# ============================================================
XGB_PARAMS = dict(n_estimators=100, max_depth=8, learning_rate=0.08,
                  subsample=0.8, colsample_bytree=0.8,
                  random_state=42, eval_metric='mlogloss', n_jobs=-1)


def make_rf():
    return RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)


rf_model = make_rf().fit(X_train_smote, y_train_smote)
y_pred_rf = rf_model.predict(X_test_raw)

xgb_model = XGBClassifier(**XGB_PARAMS).fit(X_train_smote, y_train_smote)
y_pred_xgb = xgb_model.predict(X_test_raw)


def macro_f1(pred):
    return f1_score(y_test, pred, average='macro')


print("\n" + "=" * 60)
print("[결과] Random Forest — Custom SMOTE 적용")
print("=" * 60)
print(classification_report(y_test, y_pred_rf, target_names=le.classes_))

print("\n" + "=" * 60)
print("[결과] XGBoost — Custom SMOTE 적용")
print("=" * 60)
print(classification_report(y_test, y_pred_xgb, target_names=le.classes_))

print("\n" + "=" * 60)
print("최종 Macro F1-Score 요약")
print(f"  Random Forest : {macro_f1(y_pred_rf):.4f}")
print(f"  XGBoost       : {macro_f1(y_pred_xgb):.4f}")
print("=" * 60)


# ============================================================
# 시각화 1: XGBoost Confusion Matrix
# ============================================================
plt.figure(figsize=(9, 7))
sns.heatmap(confusion_matrix(y_test, y_pred_xgb), annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title('XGBoost 최종 분류 모델 Confusion Matrix (Test Set)', fontsize=13, fontweight='bold')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()
save_fig('confusion_matrix_xgb.png')


# ============================================================
# 시각화 2: Permutation Importance
# ============================================================
perm_importance = permutation_importance(
    xgb_model, X_test_raw, y_test, n_repeats=5, random_state=42, n_jobs=-1,
    scoring='f1_macro',
)
sorted_idx = perm_importance.importances_mean.argsort()

plt.figure(figsize=(10, 8))
plt.barh(np.array(FEATURES_15)[sorted_idx],
         perm_importance.importances_mean[sorted_idx], color='#1f77b4')
plt.xlabel("Decrease in Macro F1 Score")
plt.title("XGBoost Permutation Importance (Test Set)", fontsize=13, fontweight='bold')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
save_fig('permutation_importance_xgb.png')


# ============================================================
# 시각화 3: 클래스별 Permutation Importance Heatmap
# ============================================================
print("클래스별 피처 중요도 계산 중...")
rng      = np.random.default_rng(42)
X_arr    = X_test_raw.values.copy()
n_rep    = 5
class_fi = np.zeros((len(le.classes_), len(FEATURES_15)))
base_f1  = [f1_score(y_test == ci, y_pred_xgb == ci, zero_division=0)
            for ci in range(len(le.classes_))]

for fi in range(len(FEATURES_15)):
    for _ in range(n_rep):
        X_p = X_arr.copy()
        X_p[:, fi] = X_p[rng.permutation(len(X_p)), fi]
        y_p = xgb_model.predict(pd.DataFrame(X_p, columns=FEATURES_15))
        for ci in range(len(le.classes_)):
            perm = f1_score(y_test == ci, y_p == ci, zero_division=0)
            class_fi[ci, fi] += max(0, base_f1[ci] - perm)

class_fi /= n_rep
row_s = class_fi.sum(axis=1, keepdims=True)
class_fi_norm = np.divide(class_fi, row_s, out=class_fi.copy(), where=row_s > 0)

df_heatmap = pd.DataFrame(class_fi_norm, index=le.classes_, columns=FEATURES_15)
print(df_heatmap.round(3).to_string())

if 'Scratch' in le.classes_:
    s_idx = list(le.classes_).index('Scratch')
    print(f"\nScratch × hough_peak_score : {class_fi_norm[s_idx, FEATURES_15.index('hough_peak_score')]:.3f}")
    print(f"Scratch × LCI              : {class_fi_norm[s_idx, FEATURES_15.index('LCI')]:.3f}")
max_pos = np.unravel_index(class_fi_norm.argmax(), class_fi_norm.shape)
print(f"전체 최고값: {class_fi_norm.max():.3f} → {le.classes_[max_pos[0]]} × {FEATURES_15[max_pos[1]]}")

plt.figure(figsize=(12, 7))
sns.heatmap(df_heatmap, annot=True, fmt='.3f', cmap='Blues',
            xticklabels=FEATURES_15, yticklabels=le.classes_)
plt.title('XGBoost Per-Class Feature Importance Heatmap (15 Dimensions)',
          fontsize=13, fontweight='bold')
plt.xlabel('Features')
plt.ylabel('Failure Patterns')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
save_fig('feature_heatmap_xgb.png')


# ============================================================
# 모델 성능 비교 (발표자료용)
# ============================================================
fig, ax = plt.subplots(figsize=(7, 4), facecolor='white')
scores = [macro_f1(y_pred_rf), macro_f1(y_pred_xgb)]
bars = ax.barh(['Random Forest\n(Baseline)', 'XGBoost\n(최종 채택)'], scores,
               color=['#90B4D0', '#1565C0'], height=0.45, zorder=3)
for bar, score in zip(bars, scores):
    ax.text(score + 0.001, bar.get_y() + bar.get_height() / 2, f'{score:.4f}',
            va='center', ha='left', fontsize=13, fontweight='bold', color='#1a1a2e')
ax.set_xlim(min(scores) - 0.04, max(scores) + 0.02)
ax.set_xlabel('Macro Avg F1-Score', fontsize=11)
ax.set_title('두 모델의 최종 성능 비교 (Test Set)', fontsize=13, fontweight='bold', pad=12)
ax.grid(axis='x', alpha=0.3, zorder=1)
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
save_fig('f1_comparison.png', facecolor='white')


# ============================================================
# 대조 실험 1: 적응형 노이즈 필터 전후 성능 비교
# ============================================================
X_train_A, X_test_A = F_raw.loc[train_idx, FEATURES_15], F_raw.loc[test_idx, FEATURES_15]
X_train_A_sm, y_train_A_sm = smote(X_train_A, custom_strategy)
f1_rf_no  = macro_f1(make_rf().fit(X_train_A_sm, y_train_A_sm).predict(X_test_A))
f1_xgb_no = macro_f1(XGBClassifier(**XGB_PARAMS).fit(X_train_A_sm, y_train_A_sm).predict(X_test_A))

print("\n" + "=" * 60)
print("[대조 실험 1] 적응형 노이즈 필터 전후 Macro F1 비교")
print("=" * 60)
print(f"  RF  : 필터 미적용 {f1_rf_no:.4f} → 필터 적용 {macro_f1(y_pred_rf):.4f}"
      f"  ({macro_f1(y_pred_rf) - f1_rf_no:+.4f})")
print(f"  XGB : 필터 미적용 {f1_xgb_no:.4f} → 필터 적용 {macro_f1(y_pred_xgb):.4f}"
      f"  ({macro_f1(y_pred_xgb) - f1_xgb_no:+.4f})")


# ============================================================
# 대조 실험 2: 가이드라인 14개 vs 최종 15개 피처 × SMOTE 유무 (4대 대조군)
# ============================================================
def plot_cm(pred, title, filename):
    df_cm = pd.DataFrame(confusion_matrix(y_test, pred), index=le.classes_, columns=le.classes_)
    print("\n" + "=" * 75)
    print(f" {title}")
    print("=" * 75)
    print(df_cm.to_string())
    plt.figure(figsize=(8, 6))
    sns.heatmap(df_cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title(title, fontsize=10, fontweight='bold')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    save_fig(filename)
    return df_cm


X_train_14, X_test_14 = F_clean.loc[train_idx, FEATURES_14], F_clean.loc[test_idx, FEATURES_14]
X_train_14_sm, y_train_14_sm = smote(X_train_14, custom_strategy)

pred_1 = XGBClassifier(**XGB_PARAMS).fit(X_train_14, y_train).predict(X_test_14)
pred_2 = XGBClassifier(**XGB_PARAMS).fit(X_train_raw, y_train).predict(X_test_raw)
pred_3 = XGBClassifier(**XGB_PARAMS).fit(X_train_14_sm, y_train_14_sm).predict(X_test_14)
pred_4 = y_pred_xgb  # 위에서 학습한 최종 모델

plot_cm(pred_1, "Matrix 1 | 14개 기존 피처 + SMOTE 없음", "matrix1_14feat_no_smote.png")
plot_cm(pred_2, "Matrix 2 | 15개 고도화 피처 + SMOTE 없음", "matrix2_15feat_no_smote.png")
plot_cm(pred_3, "Matrix 3 | 14개 기존 피처 + Custom SMOTE", "matrix3_14feat_custom_smote.png")
plot_cm(pred_4, "Matrix 4 | 15개 고도화 피처 + Custom SMOTE (최종)", "matrix4_15feat_custom_smote.png")


# ============================================================
# 대조 실험 3: 단계별 Scratch 개선 추적
# ============================================================
scratch_idx = list(le.classes_).index('Scratch')
loc_idx     = list(le.classes_).index('Loc')
edgeloc_idx = list(le.classes_).index('Edge-Loc')


def scratch_recall(cm):
    return cm[scratch_idx, scratch_idx] / cm[scratch_idx].sum()


X_train_r14, X_test_r14 = F_raw.loc[train_idx, FEATURES_14], F_raw.loc[test_idx, FEATURES_14]

# A: 14개 피처, 노이즈 필터 없음, SMOTE 없음
pred_A = make_rf().fit(X_train_r14, y_train).predict(X_test_r14)
cm_A   = confusion_matrix(y_test, pred_A)

# B: 14개 피처, 노이즈 필터 없음, 표준 SMOTE
X_tr_B, y_tr_B = smote(X_train_r14, standard_strategy)
pred_B = make_rf().fit(X_tr_B, y_tr_B).predict(X_test_r14)
cm_B   = confusion_matrix(y_test, pred_B)

# C: 14개 피처, 노이즈 필터 적용, 표준 SMOTE
X_tr_C, y_tr_C = smote(X_train_14, standard_strategy)
pred_rf_C  = make_rf().fit(X_tr_C, y_tr_C).predict(X_test_14)
pred_xgb_C = XGBClassifier(**XGB_PARAMS).fit(X_tr_C, y_tr_C).predict(X_test_14)
cm_C       = confusion_matrix(y_test, pred_rf_C)

# D: 14개 피처, 노이즈 필터 적용, Custom SMOTE
pred_rf_D = make_rf().fit(X_train_14_sm, y_train_14_sm).predict(X_test_14)

print("\n" + "=" * 60)
print("[대조 실험 3] 단계별 Scratch 개선 추적")
print("=" * 60)
print(f"  A (노이즈 없음, SMOTE 없음)   Scratch Recall {scratch_recall(cm_A):.2f}"
      f"  RF F1 {macro_f1(pred_A):.4f}")
print(f"  B (노이즈 없음, 표준 SMOTE)   Scratch Recall {scratch_recall(cm_B):.2f}"
      f"  TP {cm_B[scratch_idx, scratch_idx]}  →Loc {cm_B[scratch_idx, loc_idx]}"
      f"  →Edge-Loc {cm_B[scratch_idx, edgeloc_idx]}  RF F1 {macro_f1(pred_B):.4f}")
print(f"  C (노이즈 필터, 표준 SMOTE)   Scratch Recall {scratch_recall(cm_C):.2f}"
      f"  TP {cm_C[scratch_idx, scratch_idx]}"
      f"  RF F1 {macro_f1(pred_rf_C):.4f}  XGB F1 {macro_f1(pred_xgb_C):.4f}")
print(f"  D (노이즈 필터, Custom SMOTE)  RF F1 {macro_f1(pred_rf_D):.4f}"
      f"  XGB F1 {macro_f1(pred_3):.4f}")
print("=" * 60)
print(f"\n그림 저장 위치: {os.path.abspath(FIG_DIR)}")
