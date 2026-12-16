"""1단계: 특허 초록 전처리 → DTM → 상위 20개 단어.

Lens에서 내려받은 9개 CSV(5,293행)를 단순 패밀리로 합친 파일(4,214건)을 입력으로,
초록 결측·중복 제거 → 영어만 유지 → 정제 → 불용어 제거 → Porter 어간 추출을 한다.

    python 01_preprocess.py data/raw/lens_merged.csv   # 병합 파일에서 다시 만들기
    python 01_preprocess.py                            # data/patents_preprocessed.csv의 Abstract로 다시 만들기
"""
import re
import sys

import numpy as np
import pandas as pd
from langdetect import DetectorFactory, LangDetectException, detect
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

from common import header, load_preprocessed, save_fig, save_table, plt

DetectorFactory.seed = 0

# 특허 상투어: 거의 모든 초록에 나오지만 기술을 구분하지 못하는 말 (57개)
PATENT_STOPWORDS = {
    'method', 'methods', 'system', 'systems', 'apparatus', 'device', 'devices',
    'include', 'includes', 'including', 'comprise', 'comprises', 'comprising',
    'embodiment', 'embodiments', 'invention', 'disclosed', 'disclosure', 'provide',
    'provided', 'provides', 'providing', 'configured', 'based', 'according',
    'wherein', 'thereof', 'plurality', 'associated', 'using', 'used', 'use',
    'example', 'examples', 'various', 'described', 'herein', 'having', 'least',
    'set', 'determine', 'determined', 'determining', 'generate', 'generated',
    'generating', 'receive', 'received', 'receiving', 'present', 'particular',
    'aspect', 'aspects', 'implementation', 'implementations', 'techniques', 'technique',
}
# 검색 키워드: 검색식에 쓴 단어라 거의 모든 문서에 나와 기술을 구분하지 못함 (11개)
QUERY_STOPWORDS = {
    'augmented', 'virtual', 'mixed', 'extended', 'artificial', 'reality',
    'head', 'mounted', 'hmd', 'headset', 'immersive',
}
STOPWORDS = set(ENGLISH_STOP_WORDS) | PATENT_STOPWORDS | QUERY_STOPWORDS
stemmer = PorterStemmer()


def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\.\S+', ' ', text)   # URL
    text = re.sub(r'\d+', ' ', text)                 # 숫자
    text = re.sub(r'[^\w\s]', ' ', text)             # 구두점
    text = re.sub(r'_', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


def to_final(text):
    tokens = [t for t in clean_text(text).split() if t not in STOPWORDS and len(t) > 2]
    return ' '.join(stemmer.stem(t) for t in tokens)


def safe_detect(text):
    try:
        return detect(text)
    except LangDetectException:
        return 'unknown'


def preprocess_merged(df):
    header('[1] 결측 · 중복 · 언어')
    print(f'병합 후 특허 가족 수: {len(df)}')
    before = len(df)
    df = df.dropna(subset=['Abstract']).drop_duplicates(subset=['Abstract']).reset_index(drop=True)
    print(f'초록 결측·완전 중복 제거: {before - len(df)}건 → {len(df)}건')
    lang = df['Abstract'].apply(safe_detect)
    print(f'영어가 아닌 초록: {(lang != "en").sum()}건')
    df = df[lang == 'en'].reset_index(drop=True)
    df['abstract_final'] = df['Abstract'].apply(to_final)
    return df


def main():
    if len(sys.argv) > 1:
        df = preprocess_merged(pd.read_csv(sys.argv[1], low_memory=False))
    else:
        df = load_preprocessed()
        rebuilt = df['Abstract'].apply(to_final)
        header('[1] 초록 → abstract_final 다시 만들기')
        print(f'{len(df)}건 중 저장된 abstract_final과 같은 문서: {(rebuilt == df["abstract_final"]).sum()}건')
        df['abstract_final'] = rebuilt

    header('[2] 불용어와 예시')
    print(f'불용어: 기본 {len(ENGLISH_STOP_WORDS)} + 특허 상투어 {len(PATENT_STOPWORDS)}'
          f' + 검색 키워드 {len(QUERY_STOPWORDS)}')
    print('원문:', df.loc[0, 'Abstract'][:150], '...')
    print('결과:', df.loc[0, 'abstract_final'][:150], '...')

    header('[3] DTM 설정 비교')
    for mn in (5, 10, 20):
        for mx in (0.5, 0.8):
            v = CountVectorizer(min_df=mn, max_df=mx).fit(df['abstract_final'])
            print(f'min_df={mn:<3} max_df={mx}: 단어 {len(v.vocabulary_)}개')
    vec = CountVectorizer(min_df=10, max_df=0.5)
    dtm = vec.fit_transform(df['abstract_final'])
    print(f'→ 선택 min_df=10, max_df=0.5: DTM {dtm.shape[0]}문서 × {dtm.shape[1]}단어')

    header('[4] 상위 20개 단어')
    vocab = vec.get_feature_names_out()
    freq = np.asarray(dtm.sum(axis=0)).ravel()
    docs = np.asarray((dtm > 0).sum(axis=0)).ravel()
    top = (pd.DataFrame({'word': vocab, 'frequency': freq, 'doc_count': docs})
           .sort_values('frequency', ascending=False).head(20).reset_index(drop=True))
    top['doc_share_%'] = (top['doc_count'] / len(df) * 100).round(1)
    print(top.to_string(index=False))
    save_table(top, 'top20_words.csv', index=False)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top['word'][::-1], top['frequency'][::-1], color='#4C78A8')
    ax.set_title(f'초록 상위 20개 단어 빈도 (Meta XR 특허 {len(df):,}건)')
    ax.set_xlabel('빈도 (전체 등장 횟수)')
    save_fig('01_top20_words.png')


if __name__ == '__main__':
    main()
