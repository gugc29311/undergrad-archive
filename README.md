# undergrad-archive

학부 과제, 팀프로젝트, 연구실, 비교과 활동 기록.

## 과제 · 팀프로젝트 (`coursework/`)

| 시기 | 과목 | 프로젝트 | 한 줄 설명 | 사용 기술 |
|---|---|---|---|---|
| 2026-2 | 캡스톤디자인 | [VPP 3D 프린팅 공정 디지털 트윈](coursework/2026-2_캡스톤디자인_팀프로젝트) | SLA 3D 프린팅 공정을 SimPy로 시뮬레이션해 병목(프린터)과 납기 개선 규칙(긴급 먼저 출력, 판 확정 대기 없음)을 찾고 3D MES 콘솔로 시각화 | Python, SimPy, Streamlit, three.js |
| 2026-2 | 빅데이터애널리틱스 | [Meta XR 특허 포트폴리오 변화 분석](coursework/2026-2_빅데이터애널리틱스_팀프로젝트) | 미국 XR 특허 4,090건에 NMF 토픽 모델링을 적용해 광학 → 무선 통신·상호작용으로의 이동과 그 시점(2018–19) 분석 | Python, scikit-learn, pandas |
| 2026-2 | 연구실심화실습II | [PCA와 Kernel PCA를 이용한 차원 축소](coursework/2026-2_연구실심화실습2) | 직접 만든 Numerical Example로 PCA·KPCA 원리를 계산하고 SECOM 센서 데이터에 적용 | Python, NumPy, scikit-learn |
| 2026-1 | 데이터마이닝 | [웨이퍼맵 불량 패턴 분류](coursework/2026-1_데이터마이닝_팀프로젝트) | WM-811K 8종 불량 패턴을 hand-craft 피처와 RF·XGBoost로 분류하고 중요도 해석 (Macro F1 0.869) | Python, scikit-learn, XGBoost |
| 2026-1 | 연구실심화실습I | [강화학습 기반 예방 정비 최적화](coursework/2026-1_연구실심화실습1) | 군용 트럭 예방 정비 논문(MCRL)을 직접 구현해 결과 검증, Tᵢ 민감도 분석 | Python, NumPy |
| 2025-2 | 데이터사이언스의기초 | [샌프란시스코 주택 가격 요인 분석](coursework/2025-2_데이터사이언스의기초_팀프로젝트) | Redfin 매물 데이터로 가격 결정 요인과 ZIP 코드별 가격 구조 분석 | Python, pandas, statsmodels |
| 2025-2 | 프로그래밍언어 | [스마트 팹 기획 최적화](coursework/2025-2_프로그래밍언어_팀프로젝트) | 파운드리 팹 이산사건 시뮬레이션으로 운영 정책·설비 투자안 최적화 | Python |

## 연구실 (`lab/`)

| 시기 | 구분 | 주제 | 한 줄 설명 | 사용 기술 |
|---|---|---|---|---|
| 2026-2 | 논문 스터디 | [Generalized Sliced-Wasserstein 거리](lab/논문스터디/2026-2_GSW) | 비선형 사영으로 SW 거리를 일반화한 GSW·max-GSW(Kolouri et al., 2019)를 구현해 재현하고, 논문 텍스트와 저자 코드의 차이에서 결과가 뒤집히는 원인 추적 | Python, PyTorch, POT |
| 2026 여름 | 논문 스터디 | [결측·불균형 반도체 공정 데이터에서 핵심 공정 선정](lab/논문스터디/2026-여름_핵심공정선정) | Lee et al.(2019)의 EM·SMOTE·Modified MeanDiff 파이프라인을 SECOM으로 재현하고, 분할 전 SMOTE·선택에 의한 데이터 누수 확인 | Python, NumPy, scikit-learn |

## 비교과 활동 (`extracurricular/`)

| 시기 | 구분 | 활동 | 프로젝트 | 한 줄 설명 | 사용 기술 |
|---|---|---|---|---|---|
| 2026 여름 | 공모전 | 물류데이터·AI 활용 및 분석 아이디어 공모전 | [트램 공사·아파트 입주 물류 리스크 조기경보 캘린더](extracurricular/2026-여름_물류데이터AI공모전_대전물류혼잡예측) | 트램 차선 통제(S)와 신규 입주 택배 물량(D)을 결합한 물류혼잡지수로 공구·분기별 위험 시점을 찾고 단계적 배송 대응 캘린더 제안 | Python, pandas, matplotlib |
| 2025-2 | 동아리 | 멋쟁이사자처럼 | [Assemblock: 작업물 블록 기반 팀 빌딩](extracurricular/2025-2_멋쟁이사자처럼_Assemblock) | 작업물 '블록'을 보드에 모아 주인들에게 프로젝트를 제안하는 서비스의 백엔드와 HTTPS 배포 | Java, Spring Boot, Spring Security, JWT, MySQL, AWS, Docker |
| 2025 여름 | 동아리 | 멋쟁이사자처럼 | [MediMate: 외국인 환자 AI 의료 통역](extracurricular/2025-여름_멋쟁이사자처럼_MediMate) | 사전문진 정리·번역, 처방전 이미지 해설, 실시간 통역 채팅을 제공하는 백엔드 | Java, Spring Boot, MySQL, OpenAI API |
| 2025-1 | 동아리 | 멋쟁이사자처럼 | [Picar: 설문 기반 중고차 추천·딜러 매칭](extracurricular/2025-1_멋쟁이사자처럼_Picar) | 라이프스타일 설문을 실제 매물 목록 안에서 AI로 추천하고 보유 딜러와 연결하는 서비스의 백엔드 | Java, Spring Boot, JPA, MySQL, OpenAI API |
