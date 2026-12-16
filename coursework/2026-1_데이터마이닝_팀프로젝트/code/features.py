"""웨이퍼맵 전처리(노이즈 제거)와 15차원 hand-craft 피처 추출 함수 모음.

웨이퍼맵 셀 값: 0 = 미검사, 1 = 정상, 2 = 불량
모든 위치 계산은 웨이퍼 중심을 원점, 반경을 1로 정규화한 상대 좌표로 한다.
"""
import os
import sys
import pickle

import numpy as np
import pandas as pd
from scipy.ndimage import label as nd_label
from skimage.transform import hough_line, hough_line_peaks


# ============================================================
# 데이터 로드
# ============================================================
def load_wm811k(file_path):
    """LSWMD.pkl을 읽어 DataFrame과 'none'/'unknown'을 뺀 불량 웨이퍼 DataFrame을 돌려준다."""
    # pandas 구버전으로 저장된 pickle을 읽기 위한 호환성 패치
    import pandas.core.indexes
    import pandas.core.indexes.base
    import pandas.core.indexes.range
    sys.modules['pandas.indexes'] = pandas.core.indexes
    sys.modules['pandas.indexes.base'] = pandas.core.indexes.base
    sys.modules['pandas.indexes.range'] = pandas.core.indexes.range

    if not os.path.exists(file_path):
        sys.exit(f"Error: {file_path} 를 찾을 수 없습니다. "
                 "Kaggle 'WM811K wafer map'에서 LSWMD.pkl을 받아 data/ 폴더에 두세요.")

    with open(file_path, 'rb') as f:
        data = pickle.load(f, encoding='latin1')
    df = pd.DataFrame(data)

    # [['Center']] 형태의 레이블을 'Center' 문자열로 변환
    df['failureLabel'] = df['failureType'].apply(
        lambda x: x[0][0] if len(x) > 0 else 'unknown'
    )
    df_filtered = df[
        (df['failureLabel'] != 'none') &
        (df['failureLabel'] != 'unknown')
    ].copy()
    return df, df_filtered


# ============================================================
# 전처리: 밀도 기반 적응형 노이즈 제거 (최종 채택, 방향 2)
# ============================================================
DENSITY_THRESHOLD = 0.35  # 불량 밀도가 높은 웨이퍼(Random 의심군)는 보수적으로 제거
SIZE_CONSERVATIVE = 3
SIZE_AGGRESSIVE   = 4


def remove_wafer_noise(wafer_map, density_threshold=DENSITY_THRESHOLD,
                       size_conservative=SIZE_CONSERVATIVE,
                       size_aggressive=SIZE_AGGRESSIVE):
    """
    결함 밀도에 따라 최소 클러스터 크기를 바꿔서 작은 클러스터를 정상(1)으로 바꾼다.
    밀도가 낮을수록 고립된 작은 클러스터가 노이즈일 가능성이 높으므로 더 엄격하게 제거한다.
    """
    defect_mask = (wafer_map == 2)
    valid_count = np.sum(wafer_map != 0)
    if valid_count == 0:
        return wafer_map
    defect_density = np.sum(defect_mask) / valid_count
    min_cluster_size = size_conservative if defect_density > density_threshold else size_aggressive
    clean = wafer_map.copy()
    labeled, n = nd_label(defect_mask)
    for i in range(1, n + 1):
        if np.sum(labeled == i) < min_cluster_size:
            clean[labeled == i] = 1
    return clean


# ============================================================
# 피처 추출
# ============================================================
def _center_and_radius(wafer_map):
    rows, cols = wafer_map.shape
    return rows / 2, cols / 2, min(rows, cols) / 2


def extract_defect_ratio(clean_map):
    valid_count  = np.sum(clean_map != 0)
    defect_count = np.sum(clean_map == 2)
    return defect_count / valid_count if valid_count > 0 else 0


def extract_regional_density(clean_map):
    """웨이퍼를 반경 기준 inner/mid/outer 3개 영역으로 나눠 각 구역의 결함 밀도 산출"""
    rows, cols = clean_map.shape
    center_y, center_x, radius = _center_and_radius(clean_map)

    y_idx, x_idx = np.indices((rows, cols))
    valid_mask  = (clean_map != 0)
    defect_mask = (clean_map == 2)
    dist = np.sqrt(((x_idx - center_x) / radius) ** 2 + ((y_idx - center_y) / radius) ** 2)

    densities = []
    for r_min, r_max in [(0, 0.33), (0.33, 0.66), (0.66, 1.0)]:
        mask = valid_mask & (dist >= r_min) & (dist < r_max if r_max < 1.0 else dist <= 1.0)
        total = np.sum(mask)
        densities.append(np.sum(mask & defect_mask) / total if total > 0 else 0)
    return densities


def extract_centroid_features(clean_map):
    defect_coords = np.argwhere(clean_map == 2)
    if len(defect_coords) == 0:
        return [0, 0]
    center_y, center_x, radius = _center_and_radius(clean_map)
    xs_norm = (defect_coords[:, 1] - center_x) / radius
    ys_norm = (defect_coords[:, 0] - center_y) / radius
    return [np.mean(xs_norm), np.mean(ys_norm)]


def extract_radial_features(clean_map):
    """결함 위치의 반경 분포를 5개 구간 히스토그램으로 표현 (가변 크기 정규화)"""
    defect_coords = np.argwhere(clean_map == 2)
    if len(defect_coords) == 0:
        return [0] * 5
    center_y, center_x, radius = _center_and_radius(clean_map)
    xn = (defect_coords[:, 1] - center_x) / radius
    yn = (defect_coords[:, 0] - center_y) / radius
    distances = np.sqrt(xn ** 2 + yn ** 2)
    hist, _ = np.histogram(distances, bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
    return (hist / len(distances)).tolist()


def extract_cluster_feature(clean_map):
    """largest_cluster_ratio: 가장 큰 클러스터가 전체 불량에서 차지하는 비율"""
    defect_map    = (clean_map == 2)
    total_defects = np.sum(defect_map)
    if total_defects == 0:
        return 0
    _, counts = np.unique(nd_label(defect_map)[0], return_counts=True)
    counts = counts[1:]  # 배경(0) 제외
    return np.max(counts) / total_defects if len(counts) > 0 else 0


def extract_symmetry_feature(clean_map):
    """상하·좌우를 뒤집어 겹치는 정도(Dice)로 대칭성을 측정"""
    defect_map = (clean_map == 2).astype(int)
    rows, cols = defect_map.shape

    def dice_overlap(a, b):
        total = np.sum(a == 1) + np.sum(b == 1)
        return 2 * np.sum((a == 1) & (b == 1)) / total if total > 0 else 0

    top    = defect_map[:rows // 2, :]
    bottom = np.flipud(defect_map[rows - rows // 2:, :])
    min_r  = min(top.shape[0], bottom.shape[0])
    h_sym  = dice_overlap(top[:min_r], bottom[:min_r])

    left  = defect_map[:, :cols // 2]
    right = np.fliplr(defect_map[:, cols - cols // 2:])
    min_c = min(left.shape[1], right.shape[1])
    v_sym = dice_overlap(left[:, :min_c], right[:, :min_c])

    return [h_sym, v_sym]


def extract_advanced_shape_features(clean_map):
    """
    num_clusters: 독립 결함 클러스터 수
    CAR (Cluster Aspect Ratio): 가장 큰 클러스터의 단축/장축 비율 — Scratch처럼 선형이면 값이 작음
    hough_peak_score: 허프 변환 피크 강도 — 직선성 측정
    LCI (Linear Continuity Index): 허프 피크 주변 누적 강도 / 피크값 — 선의 연속성 측정
    """
    defect_mask   = (clean_map == 2)
    total_defects = np.sum(defect_mask)
    if total_defects == 0:
        return [0, 0.0, 0.0, 0.0]

    labeled_array, num_clusters = nd_label(defect_mask)

    if num_clusters > 0:
        labels, counts = np.unique(labeled_array[labeled_array > 0], return_counts=True)
        largest_coords = np.argwhere(labeled_array == labels[np.argmax(counts)])
        ys_c, xs_c = largest_coords[:, 0], largest_coords[:, 1]
        y_len = np.max(ys_c) - np.min(ys_c) + 1
        x_len = np.max(xs_c) - np.min(xs_c) + 1
        cluster_aspect_ratio = min(x_len, y_len) / max(x_len, y_len)
    else:
        cluster_aspect_ratio = 0.0

    try:
        tested_angles = np.linspace(-np.pi / 2, np.pi / 2, 90, endpoint=False)
        h, theta, d = hough_line(defect_mask, theta=tested_angles)
        accum, angles, dists = hough_line_peaks(h, theta, d, num_peaks=1)
        hough_peak_score = accum[0] if len(accum) > 0 else 0.0
        if len(accum) > 0:
            peak_theta_idx = np.argmin(np.abs(tested_angles - angles[0]))
            peak_d_idx     = np.argmin(np.abs(d - dists[0]))
            d_start, d_end = max(0, peak_d_idx - 2), min(h.shape[0], peak_d_idx + 3)
            lci = np.sum(h[d_start:d_end, peak_theta_idx]) / hough_peak_score
        else:
            lci = 0.0
    except Exception:
        hough_peak_score, lci = 0.0, 0.0

    return [num_clusters, cluster_aspect_ratio, hough_peak_score, lci]


# ============================================================
# 피처 묶음
# ============================================================
# 최종 15차원 피처 (centroid_x/y, defect_ratio는 오분류 분석 후 제거)
FEATURES_15 = [
    'density_inner', 'density_mid', 'density_outer',
    'radial_0', 'radial_1', 'radial_2', 'radial_3', 'radial_4',
    'largest_cluster_ratio', 'sym_horizontal', 'sym_vertical', 'num_clusters',
    'cluster_aspect_ratio', 'hough_peak_score', 'LCI',
]

# 가이드라인 기본 14차원 피처
FEATURES_14 = [
    'density_inner', 'density_mid', 'density_outer',
    'radial_0', 'radial_1', 'radial_2', 'radial_3', 'radial_4',
    'sym_horizontal', 'sym_vertical', 'num_clusters',
    'defect_ratio', 'centroid_x', 'centroid_y',
]

ALL_FEATURES = FEATURES_15 + ['defect_ratio', 'centroid_x', 'centroid_y']


def extract_all_features(wafer_map):
    """한 웨이퍼맵에서 ALL_FEATURES 순서대로 18개 값을 계산한다."""
    regional = extract_regional_density(wafer_map)
    radial   = extract_radial_features(wafer_map)
    cluster  = extract_cluster_feature(wafer_map)
    sym      = extract_symmetry_feature(wafer_map)
    adv      = extract_advanced_shape_features(wafer_map)
    ratio    = extract_defect_ratio(wafer_map)
    centroid = extract_centroid_features(wafer_map)
    return regional + radial + [cluster] + sym + adv + [ratio] + centroid


def build_feature_frame(wafer_maps):
    """웨이퍼맵 Series를 받아 ALL_FEATURES 열을 가진 DataFrame을 만든다."""
    rows = wafer_maps.apply(extract_all_features).tolist()
    return pd.DataFrame(rows, index=wafer_maps.index, columns=ALL_FEATURES)
