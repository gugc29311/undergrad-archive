# 데이터

## `patents_preprocessed.csv` (4,133건)

The Lens(lens.org)에서 아래 검색식으로 2026-11-16에 내려받은 미국 특허를 단순 패밀리 단위로 합치고(4,214건),
초록 중복 81건을 뺀 뒤 초록을 전처리한 결과다. 매입 특허 43건은 `code/common.py`의 `label_groups()`가 분석할 때 뺀다(→ 4,090건).

| 열 | 내용 |
|---|---|
| `#`, `Display Key`, `Lens ID`, `Kind`, `URL` | 특허 식별 정보 |
| `Application Date`, `Earliest Priority Date` | 출원일(시기 구분), 최초 우선일(인수 전 기술 판정) |
| `Title`, `Abstract` | 제목, 초록 원문 |
| `Applicants`, `Owners` | 출원인, 권리자 이력 (매입 특허·인수 기업 판정) |
| `CPC Classifications`, `Cited by Patent Count` | CPC 분류, 피인용 수 |
| `abstract_final` | 전처리한 초록 (`01_preprocess.py`의 `to_final()` 결과) |

## 검색식 (The Lens)

```
jurisdiction:US
AND application_reference.date:[2012-01-01 TO 2024-12-31]
AND (
  applicant.name:("Facebook Tech" OR "Facebook Technologies" OR "Meta Platforms Tech" OR "Meta Platforms Technologies" OR "Oculus VR")
  OR applicant.name:("Surreal Vision" OR "Pebbles" OR "Ctrl Labs" OR "CTRL-Labs" OR "Eye Tribe" OR "Zurich Eye" OR "Infiniled" OR "Scape Technologies" OR "Lofelt" OR "Imagineoptix" OR "Luxexcel")
  OR (
    applicant.name:("Meta Platforms" OR "Facebook")
    AND (
      title:("augmented reality" OR "virtual reality" OR "mixed reality" OR "extended reality" OR "artificial reality" OR "head-mounted display" OR "head mounted display" OR "head-mounted device" OR "head mounted device" OR "near-eye display" OR "near eye display" OR "smart glasses" OR "optical see-through" OR "video passthrough" OR "video pass-through" OR "waveguide display" OR "foveated rendering" OR "VR headset" OR "HMD" OR "headset" OR "immersive reality" OR "virtual object")
      OR abstract:(같은 키워드 22개)
      OR class_cpc.symbol:(G02B27\/017* OR G02B27\/0093* OR G06T19\/006* OR H04N13\/344* OR G06F3\/011* OR G06F3\/012* OR G06F3\/013* OR G06F3\/014* OR G06F3\/015*)
    )
  )
)
```

필터: Jurisdiction = United States, Group by Simple Family, Document Type = Granted Patent + Patent Application.
내보내기 한도(1회 1,000건) 때문에 출원일을 9개 구간으로 나눠 받았다(5,293행). DB가 갱신되면 같은 검색식이라도 건수가 달라질 수 있다.

병합 파일에서 다시 만들려면 `python 01_preprocess.py <병합 파일 경로>`.
