# 데이터

## `san_francisco_redfin.csv`

[Redfin](https://www.redfin.com)의 샌프란시스코 매물 검색 결과를 CSV로 내려받은 파일이다 (2025년 11월경, 판매 중 매물 350건). Redfin 이용약관상 재배포가 제한되어 레포에는 포함하지 않는다.

**받는 방법**

1. Redfin에서 San Francisco, CA를 검색한다.
2. 판매 중(For sale) 매물 목록 하단의 **Download All**로 CSV를 받는다.
3. 파일 이름을 `san_francisco_redfin.csv`로 바꿔 이 폴더에 둔다.

**형식**

- 1행은 열 이름, 2행은 Redfin 안내 문구("In accordance with local MLS rules, ...")라서 노트북에서는 `skiprows=[1]`로 읽는다.
- 주요 열: `PRICE`, `BEDS`, `BATHS`, `SQUARE FEET`, `LOT SIZE`, `YEAR BUILT`, `PROPERTY TYPE`, `LOCATION`, `ZIP OR POSTAL CODE`, `$/SQUARE FEET`, `LATITUDE`, `LONGITUDE`

매물은 계속 바뀌므로 새로 받은 파일로 실행하면 수치가 노트북에 저장된 결과와 다르게 나온다.
