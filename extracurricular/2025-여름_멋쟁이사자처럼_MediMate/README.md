# MediMate: 외국인 환자를 위한 AI 의료 통역 서비스 (백엔드)

멋쟁이사자처럼 한양대 ERICA 팀 프로젝트 (2025.08.08 – 08.25)

**코드:** [gugc29311/medimate-be](https://github.com/gugc29311/medimate-be) (백엔드 fork) · 원본 [erica-likelion/team1-be](https://github.com/erica-likelion/team1-be) · [erica-likelion/team1-fe](https://github.com/erica-likelion/team1-fe) (프론트엔드)

**사용 기술:** Java 17, Spring Boot 3.5, Spring Data JPA, MySQL 8, WebSocket(STOMP), WebClient, OpenAI API, Upstage Information Extract, AWS S3, Docker Compose

## 1. 서비스 개요

한국 병원을 찾는 외국인 환자는 증상을 정확히 전하기도, 받은 처방전을 이해하기도 어렵다. MediMate는 진료 전·진료 중·진료 후의 언어 장벽을 AI 번역으로 줄인다.

| 단계 | 기능 | 하는 일 |
|---|---|---|
| 진료 전 | 사전문진 | 환자가 모국어로 적은 증상을 임상 문진 형식의 문단으로 정리하고, 환자 언어본과 의사용 한국어본을 함께 생성 |
| 진료 중 | 실시간 통역 채팅 | 의사와 환자가 각자 언어로 입력하면 번역해 같은 채팅방에 실시간 전달 |
| 진료 후 | 처방전 해설 | 처방전 사진에서 약품명을 추출해 효능·사용법·주의사항·상호작용·부작용·보관법을 환자 언어와 한국어로 설명 |

사전문진이나 처방전 결과에서 바로 채팅방을 열 수 있고, 이때 해당 문진·처방 내용이 첫 메시지로 들어가 의사가 내용을 보며 대화를 시작한다.

## 2. 구조

```
Client ──REST──▶ Controller ──▶ Service ──▶ JPA Repository ──▶ MySQL
   │                              │
   └──STOMP /ws──▶ ChatController ├──▶ OpenAI (gpt-4o, gpt-4o-mini)   문진 정리, 번역, 약품 설명
       구독 /sub/chat/rooms/{id}   ├──▶ Upstage information-extract   처방전 이미지 → 약품명
                                  └──▶ AWS S3                          처방전 이미지 저장
```

- 패키지: `controller / service / domain / dto / repository / config`의 계층 구조
- 외부 API 호출은 WebClient 하나로 묶고(`OpenAiClientConfig`), 모델명·temperature 같은 설정은 `application.yml`의 `precheck.ai.*`로 분리해 `@ConfigurationProperties`로 주입
- API 키, DB 계정, AWS 키는 모두 `.env` → 환경변수로 주입하고 저장소에는 넣지 않음
- 배포: 멀티 스테이지 Dockerfile(Gradle 빌드 → JRE 런타임)과 docker-compose(MySQL 헬스체크 후 앱 기동)

### 주요 엔티티

| 엔티티 | 핵심 필드 |
|---|---|
| `Precheck` | 이름·나이·성별·국적·증상 원문, AI 생성 제목, 환자 언어본 `content`, 한국어본 `koreanContent` |
| `Prescription` | 제목, 환자 언어본·한국어본 설명(일반 텍스트, 마크다운 각각) |
| `ChatRoom` / `ChatMessage` | 방 코드, 마지막 메시지 / 발신자, 원문, 한국어 번역문, 시각 |

모든 결과를 환자 언어와 한국어 두 벌로 저장해, 같은 레코드를 환자 화면과 의사 화면에서 각자 언어로 보여준다.

## 3. API

| 메서드 | 경로 | 설명 |
|---|---|---|
| POST | `/api/precheck` | 문진 입력 → AI 정리 후 저장, 결과 반환 |
| GET | `/api/precheck` | 문진 목록 (최신순) |
| GET | `/api/precheck/{id}` | 문진 상세 |
| POST | `/api/prescription` | 처방전 이미지(multipart) 업로드 → 약품 설명 생성 |
| GET | `/api/prescription`, `/api/prescription/{id}` | 처방전 목록, 상세 |
| POST | `/api/chat/rooms` | 채팅방 생성 (문진·처방전 연결 가능) |
| GET | `/api/chat/rooms`, `/api/chat/rooms/{id}` | 채팅방 목록, 방의 메시지 목록 |
| STOMP | `/pub/chat/message` → `/sub/chat/rooms/{id}` | 메시지 발신 → 번역 → 방 구독자에게 브로드캐스트 |

## 4. 사전문진: 자유 서술을 임상 문진 문단으로

환자는 이름·나이·성별·국적과 함께 증상을 모국어로 자유롭게 적는다. 서버는 이를 의사가 바로 읽을 수 있는 문진 기록으로 바꾼다.

**한 번의 호출로 필요한 값을 모두 받기.** gpt-4o에 `response_format: json_object`를 지정하고, 시스템 프롬프트에서 키 7개만 담은 JSON을 요구한다.

| 키 | 내용 |
|---|---|
| `title` | 증상 한 줄 요약 (12단어 이내) |
| `symptomParagraph` / `koreanSymptomParagraph` | 증상 문단 (환자 언어 / 한국어) |
| `detectedLanguage` | 증상 원문의 언어 (ISO 639-1) |
| `nationality` / `translatedNationality` | 국적 (환자 언어 / 한국어) |
| `translatedVisitPurpose` | 방문 목적을 환자 언어로 |

언어 감지와 번역을 모델에 맡기므로 사용자가 언어를 따로 고르지 않아도 된다. 응답이 비었거나 JSON이 아니거나 API 호출이 실패하면 `502 Bad Gateway`로 구분해 돌려준다.

**문진 문단의 구성 순서를 고정.** 증상 문단은 임상 문진 순서를 따르도록 지시했다: 발병 시점·기간 → 부위 → 양상 → 강도(언급된 경우만) → 동반 증상 → 악화·완화 요인(복용한 약과 반응) → 경과 → 일상 기능 영향. 진단이나 권고는 쓰지 않고, 입력에 없는 정보를 만들지 않으며, 줄바꿈 없는 한 문단으로 쓰게 했다.

**양식은 서버가 조립.** 모델은 문단만 만들고, "이름 / 나이 / 성별 / 국적 / 증상 상담 / 증상" 항목 틀은 서버에서 감지된 언어(한국어·영어·중국어)의 라벨로 채운다. 성별 같은 고정값은 모델을 거치지 않고 코드로 번역해 출력 형식이 매번 같다.

**지연 생성.** 상세 조회 때 제목이나 번역본이 비어 있는 레코드는 그 자리에서 AI를 다시 호출해 채우고 저장한다.

## 5. 처방전 해설과 통역 채팅

**처방전.** 이미지를 S3에 저장한 뒤 두 단계로 처리한다.
1. Upstage `information-extract`에 이미지를 base64로 보내고, JSON 스키마(`medicine: string[]`)로 약품명 목록만 추출
2. gpt-4o-mini에 약품명 목록과 환자 언어를 주고, 약품별 6개 항목(효능, 사용법, 주의사항, 약물 상호작용, 부작용, 보관법)을 한국어·환자 언어 × 일반 텍스트·마크다운 4벌과 요약 제목으로 생성. `<<<BEGIN_KO>>>` 같은 구분자로 블록을 나눠 받아 서버에서 파싱

추출(OCR)과 설명 생성을 나눠, 목록에 있는 약만 주어진 순서대로 설명하게 했다.

**통역 채팅.** STOMP로 받은 메시지를 의료 통역 역할 프롬프트로 상대 언어로 번역하고, 원문과 한국어본을 함께 저장한 뒤 방 구독자에게 브로드캐스트한다.
