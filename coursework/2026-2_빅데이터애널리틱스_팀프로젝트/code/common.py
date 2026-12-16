"""공통 설정: 출력 인코딩, 한글 폰트, 경로, 데이터 로드, 세 그룹 라벨링, TF-IDF."""
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sklearn.feature_extraction.text import TfidfVectorizer

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
os.environ.setdefault('LOKY_MAX_CPU_COUNT', '4')

_installed = {f.name for f in font_manager.fontManager.ttflist}
for _font in ['Malgun Gothic', 'AppleGothic', 'NanumGothic', 'Noto Sans CJK KR']:
    if _font in _installed:
        plt.rcParams['font.family'] = _font
        break
plt.rcParams['axes.unicode_minus'] = False
pd.set_option('display.width', 220)
pd.set_option('display.max_columns', 30)

HERE      = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(HERE, '..', 'data')
FIG_DIR   = os.path.join(HERE, '..', 'results', 'figures')
TAB_DIR   = os.path.join(HERE, '..', 'results', 'tables')
DATA_FILE = os.path.join(DATA_DIR, 'patents_preprocessed.csv')
for _d in (FIG_DIR, TAB_DIR):
    os.makedirs(_d, exist_ok=True)

G1, G2, G3 = '① 인수 확보', '② Facebook 시기', '③ Meta 시기'
GROUPS = [G1, G2, G3]
GROUP_COLORS = {G1: '#eb6834', G2: '#2a78d6', G3: '#1baf7a'}
RENAME_DATE = pd.Timestamp('2021-10-28')      # Facebook → Meta 사명 변경

# 인수 기업과 인수일 (인수 완료 또는 공식 발표·보도일).
# 위에서부터 검사하므로 OCULUS는 맨 끝에 둔다: 다른 인수 기업 특허의 권리 이력에도 Oculus VR LLC가 있다.
ACQUISITIONS = {
    'SURREAL VISION': ('Surreal Vision',     '2015-05-26'),
    'PEBBLES':        ('Pebbles Interfaces', '2015-07-16'),
    'INFINILED':      ('InfiniLED',          '2016-10-13'),
    'ZURICH EYE':     ('Zurich Eye',         '2016-11-11'),
    r'EYE TRIBE':     ('The Eye Tribe',      '2016-12-15'),
    r'CTRL.?LABS':    ('CTRL-labs',          '2019-09-23'),
    'SCAPE TECH':     ('Scape Technologies', '2020-02-08'),
    'IMAGINEOPTIX':   ('ImagineOptix',       '2021-12-17'),
    'LOFELT':         ('Lofelt',             '2022-06-30'),
    'AUDIO ANALYTIC': ('Audio Analytic',     '2022-11-06'),
    'LUXEXCEL':       ('Luxexcel',           '2022-12-28'),
    'WITHIN':         ('Within Unlimited',   '2023-02-08'),
    'OCULUS':         ('Oculus VR',          '2014-07-21'),
}
FRIENDLY = (r'META PLATFORM|FACEBOOK|OCULUS|' + '|'.join(ACQUISITIONS)
            + r'|UNIV|COLLEGE|ITU BUSINESS DEVELOPMENT')

# TF-IDF 단계에서 추가로 뺀 특허 문장 형식어 (어간 형태)
EXTRA_STOP = ['second', 'portion', 'coupl', 'bodi']


def save_fig(name, dpi=200):
    plt.savefig(os.path.join(FIG_DIR, name), dpi=dpi, bbox_inches='tight')
    plt.close()


def save_table(df, name, index=True):
    df.to_csv(os.path.join(TAB_DIR, name), index=index, encoding='utf-8-sig')


def header(title):
    print('\n' + '=' * 72)
    print(title)
    print('=' * 72)


def load_preprocessed():
    """전처리가 끝난 특허 4,133건 (단순 패밀리 단위, 초록 중복 제거 후)."""
    return pd.read_csv(DATA_FILE, low_memory=False)


# ── 세 그룹 라벨링 ──────────────────────────────────────────────
def first_owner(s):
    """권리 이력(Owners)에서 가장 이른 권리자."""
    if pd.isna(s):
        return None
    recs = []
    for o in s.split(';;'):
        m = re.match(r'(.*?)\s*\((\d{4}-\d{2}-\d{2})\)', o.strip())
        if m:
            recs.append((m.group(2), m.group(1)))
    return sorted(recs)[0][1] if recs else None


def acquired_from(row):
    """인수 기업 이름이 출원인 또는 권리 이력에 있으면 (회사명, 인수일)."""
    owners = row['Owners'] if pd.notna(row['Owners']) else ''
    text = f"{row['Applicants']};;{owners}".upper()
    for key, (label, date) in ACQUISITIONS.items():
        if re.search(key, text):
            return label, pd.Timestamp(date)
    return None, None


def label_groups(df):
    """매입 특허 제거 → ① 인수 확보 / ② Facebook 시기 / ③ Meta 시기 라벨.

    ① 인수 기업 특허 중 최초 우선일이 인수일보다 앞선 것 (기술이 언제 생겼나 → 우선일)
    ② 나머지 중 출원일 < 2021-10-28,  ③ 출원일 ≥ 2021-10-28
    매입 특허: 가장 이른 권리자가 메타 계열·인수 기업·대학이 아닌 특허
    """
    df = df.copy()
    prio = pd.to_datetime(df['Earliest Priority Date'])
    appl = pd.to_datetime(df['Application Date'])
    df['first_owner'] = df['Owners'].apply(first_owner)
    purchased = (df['first_owner'].notna()
                 & ~df['first_owner'].fillna('').str.upper().str.contains(FRIENDLY))
    removed = df[purchased].copy()

    groups, comps = [], []
    for i, row in df.iterrows():
        comp, acq_date = acquired_from(row)
        if comp and prio[i] < acq_date:
            groups.append(G1)
        else:
            groups.append(G2 if appl[i] < RENAME_DATE else G3)
        comps.append(comp)
    df['group'] = groups
    df['acquired_company'] = comps
    df['appl_year'] = appl.dt.year
    df = df[~purchased].reset_index(drop=True)
    return df, removed


def load_labeled():
    """분석 대상 4,090건 (매입 특허 43건 제거, 세 그룹 라벨 포함)."""
    df, _ = label_groups(load_preprocessed())
    df['abstract_final'] = df['abstract_final'].fillna('')
    return df


def build_tfidf(texts):
    """min_df=10, max_df=0.5, 형식어 4개 제외 → 4,090 × 1,242."""
    tfidf = TfidfVectorizer(min_df=10, max_df=0.5, stop_words=EXTRA_STOP,
                            token_pattern=r'(?u)\b\w+\b')
    X = tfidf.fit_transform(texts)
    return X, np.array(tfidf.get_feature_names_out())
