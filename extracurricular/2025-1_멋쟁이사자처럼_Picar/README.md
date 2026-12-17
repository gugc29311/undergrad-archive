# Picar: 라이프스타일 설문 기반 중고차 추천·딜러 매칭 서비스

멋쟁이사자처럼 한양대 ERICA 13기 '우리끼리 해커톤' 팀 프로젝트 (2025.05.31 – 06.23)

**코드:** [gugc29311/picar](https://github.com/gugc29311/picar) (fork) · 원본 [tjsdn1204/picar](https://github.com/tjsdn1204/picar) (`back/` Spring Boot, `front/` React)

**사용 기술:** Java 17, Spring Boot 3.5, Spring Data JPA, MySQL, OpenAI API, React, TypeScript

## 1. 서비스 개요

자동차를 잘 모르는 사람도 중고차를 고를 수 있도록, 가족 형태·주행 목적·예산 같은 라이프스타일 설문에 답하면 AI가 매물 중 차량 3대를 추천하고, 그 차량을 보유한 딜러와 연결해 준다.

| 화면 | 내용 |
|---|---|
| 홈 | 검증된 딜러 목록, 차량 검색, AI 추천 진입 |
| AI 설문 → 추천 결과 | 라이프스타일 질문에 답하면 추천 차량 3대와 요약 정보 |
| 차량 보유 딜러 | 같은 모델을 가진 딜러별 가격과 매물 정보 |
| 차량 상세 | 사진, 제원, 가격·유지비 범위, 사고·교체 이력 |
| 딜러 상세 | 소속, 직급, 보유 차량 목록 |

## 2. 백엔드 구조

```
React ──REST──▶ Controller ──▶ Service ──▶ JPA Repository ──▶ MySQL
                                  └──▶ OpenAI Chat Completions (설문 → 추천 모델 3개)
           정적 리소스 /images/** ◀── 차량·딜러 사진
```

### 데이터 모델

| 엔티티 | 주요 필드 | 관계 |
|---|---|---|
| `Dealer` | 이름, 소속사, 직급, 사진 경로 | 1 : N `Car` (cascade, orphanRemoval) |
| `Car` | 제조사, 모델, 연식, 출시일, 국산/수입, 연료, 배기량, 주행거리, 차급, 좌석 수, 가격 범위, 최종가, 유지비 범위, 특이사항 | N : 1 `Dealer`, 사진 경로 목록 |

- 차량 사진은 한 대에 여러 장이라 `@ElementCollection`으로 별도 테이블 `car_images(car_id, image_path)`에 저장했다.
- 가격·유지비 상한처럼 비어 있을 수 있는 값은 `Integer`(nullable), 반드시 있는 값은 `int`로 구분했다.

### 초기 데이터와 이미지 매핑

- `ApplicationRunner`로 앱 기동 시 DB가 비어 있을 때만 딜러 5명과 차량 매물 60건을 넣어, 재시작해도 데이터가 중복되지 않는다. 문자열·숫자·`"null"`이 섞인 원본 값은 안전하게 정수로 변환한다.
- 차량 사진은 `{모델명}_1~3.jpg` 이름 규칙으로 `static/images/cars/`에 두고 매물마다 세 장의 경로를 연결해, 같은 모델의 매물은 같은 사진 세트를 공유한다.
- 응답 DTO로 바꿀 때 저장 경로의 `/static` 접두어를 떼어 프론트가 `/images/...`로 바로 요청하게 했다.
- 사진 교체용 `POST /api/upload`는 파일과 메타데이터 JSON(파일명, 대상 종류 car/dealer, 대상 ID)을 함께 받아, 파일명으로 메타데이터를 찾고 `car_{id}_파일명` 형태로 저장한 뒤 해당 엔티티의 경로를 갱신한다.

### API

| 메서드 | 경로 | 설명 |
|---|---|---|
| GET | `/api/cars/model/{modelName}` | 모델별 매물 목록 (딜러 정보 포함) |
| GET | `/api/cars/{carId}` | 차량 상세 |
| GET | `/api/dealers`, `/api/dealers/{dealerId}` | 딜러 목록, 상세 |
| GET | `/api/dealers/{dealerId}/cars` | 딜러 보유 차량 |
| POST | `/api/survey` | 설문 → AI 추천 모델 3개 |
| POST | `/api/upload` | 차량·딜러 사진 업로드와 경로 반영 |

## 3. AI 추천

설문 항목은 가족 형태, 주 이용 목적(복수), 연료(복수), 성능과 연비 중 우선순위, 국산/수입, 구입 예산, 유지비 예산, 차급(복수)이다.

추천이 실제 매물 밖으로 벗어나지 않도록, DB에 있는 모델명 목록을 프롬프트에 함께 넣고 "이 목록 중 3개만 JSON 배열로, 다른 말 없이" 반환하게 했다. 프론트는 받은 모델명으로 `/api/cars/model/{modelName}`을 호출해 해당 모델을 보유한 딜러와 가격을 보여준다. API 키는 `.env`에서 읽고 저장소에는 넣지 않았다.
