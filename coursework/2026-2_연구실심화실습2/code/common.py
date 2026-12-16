"""공통 설정: 출력 인코딩, 한글 폰트, 결과 폴더, SECOM 데이터 로드."""
import io
import os
import sys
import zipfile
import urllib.request

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

_installed = {f.name for f in font_manager.fontManager.ttflist}
for _font in ['Malgun Gothic', 'AppleGothic', 'NanumGothic', 'Noto Sans CJK KR']:
    if _font in _installed:
        plt.rcParams['font.family'] = _font
        break
plt.rcParams['axes.unicode_minus'] = False

HERE    = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, '..', 'results', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

DATA_DIR  = os.path.join(HERE, '..', 'data')
SECOM_URL = 'https://archive.ics.uci.edu/static/public/179/secom.zip'


def save_fig(name):
    plt.savefig(os.path.join(FIG_DIR, name), dpi=200, bbox_inches='tight')
    plt.close()


def header(title):
    print('\n' + '=' * 64)
    print(title)
    print('=' * 64)


def load_secom_raw():
    """SECOM 원본 (1,567 x 590, 결측 포함)과 레이블(-1 = 정상, 1 = 불량)."""
    data_path  = os.path.join(DATA_DIR, 'secom.data')
    label_path = os.path.join(DATA_DIR, 'secom_labels.data')
    if not os.path.exists(data_path):   # data/ 에 파일이 없으면 UCI에서 내려받음
        z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(SECOM_URL).read()))
        data_path, label_path = z.open('secom.data'), z.open('secom_labels.data')
    X = np.genfromtxt(data_path)                              # 'NaN' 문자열 → nan
    y = np.loadtxt(label_path, usecols=0, dtype=str).astype(int)
    return X, y


def preprocess_secom(X):
    """평균 대치 → 값이 하나뿐인 변수 제거 → 표준화."""
    X = SimpleImputer(strategy='mean').fit_transform(X)
    X = X[:, X.std(0) > 0]
    return StandardScaler().fit_transform(X)
