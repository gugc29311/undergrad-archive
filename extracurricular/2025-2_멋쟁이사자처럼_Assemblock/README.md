# Assemblock: 작업물 '블록'으로 팀원을 찾는 프로젝트 팀 빌딩 서비스 (백엔드)

멋쟁이사자처럼 한양대 ERICA 팀 프로젝트 (2025.10.31 – 12.20)

**코드:** [gugc29311/assemblock-be](https://github.com/gugc29311/assemblock-be) (백엔드 fork) · 원본 [erica-likelion/assemblock-be](https://github.com/erica-likelion/assemblock-be) · [erica-likelion/assemblock-fe](https://github.com/erica-likelion/assemblock-fe) (프론트엔드)

**사용 기술:** Java 17, Spring Boot, Spring Data JPA, Spring Security, JWT, 카카오 OAuth, MySQL, AWS S3, Swagger, Docker, Nginx, Let's Encrypt, AWS EC2

## 1. 서비스 개요

사이드 프로젝트 팀원을 구할 때 자기소개 글보다 실제 작업물이 더 믿을 만하다는 데서 출발했다. 사용자는 자신이 한 작업을 '블록' 단위로 올리고, 팀을 꾸리려는 사람은 마음에 드는 블록을 보드에 모아 그 블록의 주인들에게 한 번에 프로젝트를 제안한다.

```
블록 등록 ─▶ 블록 탐색·보드에 담기 ─▶ 보드로 제안 ─▶ 대상자 수락/거절 ─▶ 프로젝트 진행 ─▶ 완료 후 상호 후기
```

| 개념 | 설명 |
|---|---|
| 블록 | 작업물 하나. 기술 블록(프론트엔드·백엔드·디자인)과 아이디어 블록으로 나뉘고, 카테고리, 사용 도구, 한 줄 요약, 개선점, 결과물 링크·파일, 기여도(0–100)를 담는다 |
| 보드 | 다른 사람의 블록을 모아 두는 개인 스크랩 공간. 팀 구성을 미리 조합해 보는 용도 |
| 제안 | 보드의 블록 주인들에게 보내는 프로젝트 합류 요청. 모집 기간, 프로젝트명, 메모, 연락용 디스코드 ID를 포함 |
| 프로젝트 | 제안과 함께 생성되어 `모집 중 → 진행 중 → 완료` 상태를 거친다 |
| 후기 | 완료된 프로젝트의 팀원끼리 남기는 평가(좋음 / 보통 / 아쉬움) |

## 2. 구조

```
Client ──HTTPS──▶ Nginx(443, Let's Encrypt) ──▶ Spring Boot(9090) ──▶ MySQL
                                                    ├──▶ 카카오 OAuth (인가 코드 → 사용자 ID)
                                                    └──▶ AWS S3 (블록 결과물, 포트폴리오 PDF)
```

- 계층: `Controller / Service / Repository / Entity / Dto`, 인증은 `Security/`(JWT 발급·검증 필터), 공통 설정은 `Config/`(CORS, Security, S3, Swagger, 전역 예외 처리)
- springdoc Swagger UI로 API 명세를 확인하고 바로 호출해 볼 수 있게 했다.

### 데이터 모델

| 엔티티 | 핵심 필드 | 관계 |
|---|---|---|
| `User` | 카카오 ID, 닉네임, 소개, 역할(복수), 프로필 유형, 포트폴리오 링크·PDF, 보낸·받은 후기 수 | 1:N 블록, 보드, 제안 |
| `Block` | 유형, 파트, 카테고리, 제목, 기여도, 도구, 요약, 개선점, 결과물 | N:1 사용자 |
| `Board` / `BoardBlock` | 보드 이름·메모 / 보드-블록 연결 | 보드 N:M 블록 (연결 테이블) |
| `Proposal` / `ProposalTarget` | 모집 기간, 프로젝트명, 메모, 디스코드 ID / 대상자, 대상 블록, 응답 상태 | 제안 1:N 대상 |
| `Project` / `ProjectMember` | 상태 / 멤버, 역할, 제안자 여부 | 제안 1:1 프로젝트, 프로젝트 1:N 멤버 |
| `Review` | 작성자, 대상자, 프로젝트, 평가 | N:1 프로젝트 |

- 보드와 블록은 다대다라서 `Board_Block` 연결 엔티티로 풀고, 같은 블록을 한 보드에 두 번 담지 못하도록 `(board, block)` 유니크 제약을 걸었다. 프로젝트 멤버도 `(project, user)` 유니크로 중복 합류를 막는다.
- 기여도는 Bean Validation(`@Min(0) @Max(100)`)과 DB `CHECK` 제약 두 곳에서 범위를 보장한다.
- 상태·카테고리·역할 같은 고정 값은 모두 `enum` + `@Enumerated(EnumType.STRING)`으로 저장해 순서가 바뀌어도 데이터가 깨지지 않게 했다.
- 연관관계는 기본적으로 `LAZY` 로딩으로 두고, 블록·사용자의 생성·수정 시각은 `BaseTime`으로 공통화했다.

## 3. 주요 흐름

**로그인.** 프론트가 받은 카카오 인가 코드를 `POST /api/auth/kakao`로 넘기면, 서버가 카카오에서 액세스 토큰과 사용자 ID를 받아 처음이면 가입시키고 자체 JWT(액세스 30분 + 리프레시)를 발급한다. 첫 로그인 후 `PUT /api/auth/signup`으로 닉네임·역할·프로필을 채워야 프로필이 완성된다. 세션은 쓰지 않고(STATELESS) 매 요청을 JWT 필터로 인증하며, 인증·Swagger 경로만 공개한다.

**제안 → 프로젝트.**
1. 보드를 골라 제안을 만들면, 보드에 담긴 블록마다 블록 주인을 대상(`PENDING`)으로 등록한다. 자기 블록은 건너뛴다.
2. 제안과 동시에 프로젝트(`recruiting`)를 만들고 제안자를 PM으로 자동 등록한다.
3. 대상자가 수락하면 프로젝트 멤버로 추가된다. 모든 대상자의 응답이 끝나면 프로젝트가 `ongoing`으로 바뀐다.
4. 매일 자정 `@Scheduled` 작업이 모집 마감일이 지났는데 아직 `PENDING`인 대상을 자동 거절 처리하고, 같은 규칙으로 프로젝트 시작 여부를 다시 확인한다.

**알림.** 나에게 온 제안 중 아직 응답하지 않은 것을 알림 목록으로 보여준다.

**파일.** 블록 결과물과 포트폴리오 PDF는 S3에 올리고 URL만 DB에 저장한다. 블록을 수정·삭제하면 이전 파일도 S3에서 지운다.

### API

| 영역 | 엔드포인트 |
|---|---|
| 인증 | `POST /api/auth/kakao`, `PUT /api/auth/signup`, `POST /api/auth/refresh` |
| 블록 | `POST /api/blocks`, `GET/PUT/DELETE /api/blocks/{id}`, `GET /api/blocks?blockType&category&techPart&keyword` |
| 보드 | `GET/POST /api/boards`, `GET/PUT/DELETE /api/boards/{id}`, `POST /api/boards/{id}/blocks`, `DELETE /api/boards/{id}/blocks/{blockId}` |
| 제안 | `POST /api/proposals`, `GET /api/proposals/me`, `GET/DELETE /api/proposals/{id}`, `PATCH /api/proposals/{id}/response` |
| 프로젝트 | `GET /api/projects/{id}`, `GET /api/projects/ongoing`, `PATCH /api/projects/{id}/complete`, `GET /api/projects/complete` |
| 후기 | `POST /api/reviews`, `GET /api/reviews/written`, `GET /api/reviews/received`, `GET /api/reviews/project/{id}` 등 |
| 마이페이지·프로필 | `PUT /api/mypage/profile`, `GET /api/mypage/blocks`, `GET /api/mypage/reviews`, `POST /api/mypage/upload`, `GET /api/profiles/{userId}`(+ `/blocks`, `/reviews`) |
| 기타 | `GET /api/notifications`, `GET /api/users/me` |

## 4. 배포

```
로컬: Gradle 빌드 → Docker 이미지(linux/amd64) → Docker Hub push
EC2:  docker-compose pull → [Spring Boot] + [Nginx] + [Certbot]
```

- `deploy.ps1` 한 번으로 JAR 빌드, 이미지 빌드·푸시, EC2에 compose 파일 전송, 원격 `pull & up`까지 자동화했다.
- Nginx가 80 → 443 리다이렉트와 리버스 프록시를 맡고, `X-Forwarded-*` 헤더로 원래 요청 정보를 앱에 넘긴다.
- Certbot 컨테이너가 12시간마다 인증서 갱신을 시도하고, ACME 챌린지는 Nginx가 웹루트로 응답한다.
- DB 비밀번호, AWS 키, 카카오 키, JWT 비밀키는 모두 환경변수로 주입한다.
