# Generalized Sliced-Wasserstein 거리

> 2026년 2학기 논문 스터디 (2026.09.03 – 10.29)

**논문:** Kolouri, S., Nadjahi, K., Şimşekli, U., Badeau, R., & Rohde, G. K. (2019). Generalized Sliced Wasserstein Distances. *Advances in Neural Information Processing Systems 32*. https://arxiv.org/abs/1902.00434

**저자 코드:** https://github.com/kimiandj/gsw

**정리**
- GSW는 Radon 변환을 일반화 Radon 변환(GRT)으로 바꿔, 1차원 사영을 비선형 정의함수(원형, 다항식)로 확장한 거리다. GRT가 단사이면 거리(metric)가 된다.
- 논문 텍스트에 적힌 설정대로 5.1절을 재현하면 논문 주장과 반대로 나온다. max-GSW보다 GSW가 20개 조합 모두에서 낫고, 3차 다항식은 25-Gaussians에서만 상위 2위 안에 든다.
- 저자 코드와 논문 텍스트가 다른 네 요인 중 GSW 사영 수(L = 1 → 10)만 승패를 뒤집는다. 논문의 max-GSW 우위는 GSW도 사영 1개로 돌린 비교에서 나온 결과다.

## 1. 논문이 푸는 문제

**Wasserstein 거리**는 한 분포를 다른 분포로 옮기는 최소 수송 비용으로 두 확률분포의 차이를 잰다.

$$W_p(\mu,\nu) = \Big(\inf_{\gamma\in\Gamma(\mu,\nu)} \int d^p(x,y)\,d\gamma(x,y)\Big)^{1/p}$$

γ는 "어디서 어디로 얼마를 보낼지"를 정한 수송 계획(결합분포)이고, 두 주변분포가 μ, ν와 같아야 한다는 것만 제약이다. 2차원 이상에서는 이 최적화를 선형계획법으로 풀어야 해서 표본 수 N에 대해 최악 O(N³ log N)이 든다. Sinkhorn(엔트로피 정규화), 선형 OT, 다중스케일 근사 등이 이를 줄이려는 시도다.

**1차원은 예외다.** 두 표본을 각각 정렬해 같은 순번끼리 짝지으면 그것이 최적 수송이다. 교차하는 짝(a→d, b→c)은 맞바꾸면 비용이 줄거나 같으므로, 교차가 없는 정렬 매칭이 항상 최적이다. 계산은 정렬 비용 O(N log N)뿐이다.

$$W_p(\mu,\nu) = \Big(\int_0^1 |F_\mu^{-1}(z) - F_\nu^{-1}(z)|^p dz\Big)^{1/p}$$

**Sliced-Wasserstein(SW)** 는 이 성질을 이용한다. 고차원 분포를 방향 θ로 사영(Radon 변환)해 1차원 분포로 만들고, 1차원 Wasserstein 거리를 여러 방향에 대해 평균 낸다.

$$SW_p(\mu,\nu) = \Big(\int_{S^{d-1}} W_p^p(\mathcal{R}I_\mu(\cdot,\theta), \mathcal{R}I_\nu(\cdot,\theta))\,d\theta\Big)^{1/p}$$

실제로는 단위구에서 θ를 L개 뽑아 평균 낸다(몬테카를로).

**SW의 한계: 고차원에서 무작위 방향 대부분이 쓸모없다.** N(0, I)와 N(x₀, I)를 θ로 사영하면 N(0, 1)과 N(⟨θ, x₀⟩, 1)이 되어, 두 분포를 구별하는 방향은 x₀ 방향뿐이다. 그런데 고차원 단위구의 넓이는 거의 다 "적도" 근처에 몰려 있어, 무작위 θ와 x₀의 내적은 분산 1/d로 0 근처에 쏠린다. 차원이 커질수록 대부분의 사영에서 거리가 0에 가깝게 나오고, 정보 있는 방향을 잡으려면 필요한 사영 수가 급격히 늘어난다.

| 문제 | 대응 | 방법 |
|---|---|---|
| ① 무작위 평균이 정보 있는 방향의 신호를 희석한다 | 평균 대신 거리를 **최대화**하는 방향 하나만 쓴다 | max-SW |
| ② 사영이 직선 방향으로만 제한되어 곡선 구조(Swiss Roll 등)를 못 담는다 | 사영 자체를 **비선형**으로 바꾼다 | GSW |
| ①+② | 비선형 사영 중 거리를 최대화하는 하나 | max-GSW |

## 2. 방법

### 2.1 일반화된 Radon 변환(GRT)

표준 Radon 변환은 초평면 {x : ⟨x, θ⟩ = t} 위에서 적분한다. GRT는 이를 **초곡면** {x : g(x, θ) = t} 위의 적분으로 일반화한다. 표준 Radon 변환은 g(x, θ) = ⟨x, θ⟩인 특수한 경우다.

$$\mathcal{G}I(t,\theta) = \int_{\mathbb{R}^d} I(x)\,\delta(t - g(x,\theta))\,dx$$

g가 정의함수(defining function)가 되려면 네 조건을 만족해야 한다.

| 조건 | 내용 | 의미 |
|---|---|---|
| H1 | g는 C∞ | 단사성을 증명하는 적분기하학 이론이 요구하는 매끄러움 (최적화에는 C¹이면 충분) |
| H2 | g(x, λθ) = λ g(x, θ) | θ의 크기는 정보가 없고 방향만 의미가 있다 → θ를 단위구 같은 컴팩트 집합 Ω_θ에서만 찾아도 된다 |
| H3 | ∂g/∂x ≠ 0 | level set이 특이점 없는 매끄러운 곡면이 된다 (예: g = x₁² + x₂²는 원점에서 원이 점으로 쪼그라든다) |
| H4 | det(∂²g/∂xᵢ∂θⱼ) > 0 | θ를 바꾸면 각 x에서 사영 방향도 실제로 바뀐다 (θ를 바꿔도 안 변하는 사각지대가 없다) |

### 2.2 GSW와 max-GSW

SW의 사영 ⟨x, θ⟩를 g(x, θ)로 바꾸면 GSW, 그중 거리를 최대화하는 θ 하나만 쓰면 max-GSW다.

$$GSW_p(\mu,\nu) = \Big(\int_{\Omega_\theta} W_p^p(\mathcal{G}I_\mu(\cdot,\theta), \mathcal{G}I_\nu(\cdot,\theta))\,d\theta\Big)^{1/p}, \qquad \max\text{-}GSW_p(\mu,\nu) = \max_{\theta\in\Omega_\theta} W_p(\mathcal{G}I_\mu(\cdot,\theta), \mathcal{G}I_\nu(\cdot,\theta))$$

Ω_θ가 컴팩트해야 최댓값이 실제로 존재한다(극값 정리).

**Proposition 1.** GSW와 max-GSW는 GRT가 **단사**일 때, 그리고 그때만 거리(metric)다.
- 비음성·대칭성: 각 θ에서의 1차원 W_p가 이미 metric이므로 적분하거나 최댓값을 취해도 유지된다.
- 삼각부등식: GSW는 θ별 삼각부등식에 Lᵖ(Ω_θ)의 Minkowski 부등식을 적용한다. max-GSW는 μ₁, μ₃의 최적 방향 θ\*를 다른 두 쌍에도 대입하면, 그 값이 각 쌍의 최댓값 이하이므로 성립한다.
- GSW(μ, ν) = 0은 "거의 모든 θ에서 사영이 같다"는 뜻이다. 이것이 μ = ν를 함의하는 것이 곧 단사성이다. 단사가 아니면 서로 다른 분포가 모든 방향에서 같은 그림자를 드리울 수 있어 pseudo-metric에 그친다.

**단사성이 증명된 정의함수**
- 원형 g(x, θ) = ‖x − rθ‖₂ (Kuchment, 2006): level set이 rθ를 중심으로 한 구
- 홀수 차수 m의 동차다항식 g(x, θ) = Σ_{|α|=m} θ_α x^α (Rouvière, 2015): d = 2, m = 3이면 항이 x₁³, x₁²x₂, x₁x₂², x₂³ 네 개라 θ는 4차원. 짝수 차수는 g(x, −θ) = g(x, θ)라 θ와 −θ가 같은 정보를 준다. m = 1이면 ⟨x, θ⟩로 돌아가 SW가 GSW의 특수한 경우임을 확인할 수 있다.

### 2.3 계산 (Algorithm 1, 2)

표본만 있으면 사영값 g(xᵢ, θ)를 정렬해 1차원 W_p를 바로 계산한다. 원래 분포를 d차원에서 밀도추정하지 않아도 된다.

```
Algorithm 1 (GSW)       θ를 L개 무작위 추출 → 두 표본을 g(·, θ_l)로 사영 → 정렬 → 순번끼리 |차이|^p 평균 → L개 평균의 1/p 제곱근
Algorithm 2 (max-GSW)   θ 초기화 → [사영 → 정렬 → W_p에 대한 Adam 상승 → θ를 Ω_θ로 재투영] 반복 → 최종 θ*로 W_p
```

- 매 스텝 θ를 Ω_θ(단위구)로 되돌리는 이유: H2 때문에 θ의 크기만 키워도 거리가 커지므로, 되돌리지 않으면 최적화가 방향 대신 크기를 키우는 쪽으로 샌다.
- 정의함수가 비선형이면 θ에 대한 목적함수가 볼록하지 않아, Algorithm 2는 지역 최댓값에 머물 수 있다. max-GSW 값도 근사치다.

## 3. 논문의 실험

**5.1 GSW flow.** 초기분포 μ₀ = N(0, 1)의 점들을 목표분포 ν로 옮기는 min_μ GSW(μ, ν) 문제를 그래디언트 흐름으로 푼다. 목표분포 5종(25-Gaussians, 8-Gaussians, Swiss Roll, Half Moons, Circle), 정의함수 4종(선형 = SW, 원형, 3차·5차 다항식), L = 10, 100회 반복, 매 반복 정확한 W₂(선형계획법)로 평가한다.
- 논문 주장 ①: 3차 다항식이 다섯 데이터셋 모두에서 상위 2위 안에 든다 (Figure 2).
- 논문 주장 ②: max-GSW(사영 1개)가 대부분 GSW(사영 10개)보다 낫다 (보충 Figure 6).

**5.2 오토인코더 생성모델.** SWAE의 잠재공간 정규화 항 SW를 GSW, max-GSW로 바꿔(GSWAE) MNIST를 2차원 잠재공간(Swiss Roll 사전분포)에 맞춘다. 다항식 GSWAE가 비선형 구조를 더 잘 잡고, max-GSWAE가 WAE-GAN과 비슷한 수준이라고 보고한다.

## 4. 재현

### 4.1 논문 텍스트대로 재현 (`01_paper_text_reproduction.py`)

5.1절과 11절에 적힌 설정만 사용했다: GSW는 L = 10, max-GSW는 내부 최적화 50회 · Adam lr 0.001, 바깥 흐름은 Adam lr 0.01로 300회, 표본 300개, 20회 반복.

최종(300회) W₂ 평균, 작을수록 좋다. 굵은 글씨는 각 조합에서 더 나은 쪽이다.

| 목표분포 | Linear<br>GSW / max-GSW | Circular<br>GSW / max-GSW | Poly3<br>GSW / max-GSW | Poly5<br>GSW / max-GSW |
|---|---|---|---|---|
| 25-Gaussians | **0.0998** / 0.1522 | **0.0417** / 0.1048 | **0.0251** / 0.1073 | **0.0710** / 0.1272 |
| 8-Gaussians | **0.0076** / 0.1230 | **0.0041** / 0.0691 | **0.0439** / 0.1540 | **0.1608** / 0.2474 |
| Swiss Roll | **0.0044** / 0.0253 | **0.0022** / 0.0233 | **0.0089** / 0.0398 | **0.0297** / 0.0619 |
| Half Moons | **0.0037** / 0.0199 | **0.0033** / 0.0198 | **0.0164** / 0.0386 | **0.0504** / 0.0713 |
| Circle | **0.0016** / 0.0192 | **0.0016** / 0.0222 | **0.0111** / 0.0461 | **0.0587** / 0.0842 |

![GSW flow 재현](results/figures/01_paper_text_flows.png)

- 주장 ① (Poly3가 상위 2위): GSW 안에서 Poly3 순위는 25-Gaussians 1위, 나머지 네 분포는 모두 3위다. 대부분 Circular와 Linear가 가장 빨리 수렴하고 Poly5가 가장 느리다.
- 주장 ② (max-GSW 우위): 20개 조합 모두 GSW가 낫고, 그중 18개는 20회 반복의 ±1σ 구간이 겹치지 않는다.
- 곡선을 보면 max-GSW는 초반부터 GSW보다 느리게 내려가고 일찍 평평해진다. 사영 하나로는 한 스텝에 한 방향의 차이만 줄이기 때문이다.

### 4.2 원인 추적 (`02_ablation.py`)

저자 코드는 논문 텍스트와 네 군데가 다르다. 저자 코드 설정을 기준으로 두고 한 요인만 논문 쪽으로 바꿔, GSW와 max-GSW의 승패가 뒤집히는지 봤다. Swiss Roll, 표본 1000개, 바깥 흐름 250회, Linear·Poly3·Poly5.

| 요인 | 저자 코드 | 논문 텍스트 |
|---|---|---|
| A. 거리 계산식 | sqrt(Σ(x̂ − ŷ)²), 표본·방향 전부 합 | Eq.(8), 평균의 1/p 제곱근 |
| B. GSW 사영 수 L | 1 (max-GSW와 같음) | 10 |
| C. 손실 처리 | Poly3 열은 Linear + Poly3, Poly5 열은 Linear + Poly3 + Poly5 손실의 합으로 학습 | 정의함수별 독립 |
| D. max-GSW 내부 최적화 | 250회 · lr 0.01 | 50회 · lr 0.001 |

seed 3개, 최종 W₂ 평균 (GSW / max-GSW)과 max-GSW가 이긴 seed 수.

| 설정 | Linear | Poly3 | Poly5 |
|---|---|---|---|
| 저자 코드 그대로 | 0.0239 / 0.0217 (3/3) | 0.0231 / 0.0191 (3/3) | 0.0185 / 0.0186 (2/3) |
| A. 거리식 → Eq.(8) | 0.0230 / 0.0231 (1/3) | 0.0193 / 0.0197 (1/3) | 0.0179 / 0.0164 (3/3) |
| **B. L 1 → 10** | **0.0056** / 0.0217 (0/3) | **0.0038** / 0.0191 (0/3) | **0.0036** / 0.0186 (0/3) |
| C. 손실 누적 제거 | 0.0244 / 0.0229 (2/3) | 0.0626 / 0.0536 (3/3) | 0.0878 / 0.0939 (0/3) |
| D. 내부 50회 · lr 0.001 | 0.0239 / 0.0241 (1/3) | 0.0231 / 0.0191 (3/3) | 0.0185 / 0.0190 (2/3) |

- 저자 코드 그대로면 max-GSW가 대체로 이기지만 차이는 0.002–0.004로 작다.
- A, C, D는 차이가 작은 채로 seed에 따라 승패가 갈린다. 결과를 한쪽으로 뒤집지 못한다.
- B만 세 함수, 세 seed 모두에서 GSW 승으로 뒤집고, W₂도 4–5배 작아진다. 같은 사영 1개끼리 비교하면 θ를 최적화하는 max-GSW가 조금 낫지만, GSW에 사영 10개를 주면 그 이점이 사라진다.
- C에서 Poly3·Poly5 W₂가 크게 오른다. 저자 코드의 Poly 열은 Linear 손실이 함께 더해진 상태로 학습되어, 다항식 정의함수 단독 성능보다 좋게 나온다.

## 5. 정리와 한계

- 이론 부분(GRT, 단사성과 거리 조건, max-GSW의 정의)은 성립한다. 문제는 5.1절 실험 비교다.
- 논문 주장 ②는 GSW와 max-GSW를 같은 사영 1개로 비교한 저자 코드에서만 나온다. 논문이 적은 L = 10을 쓰면 GSW가 모든 조합에서 낫다. max-GSW의 장점은 "사영 수가 같을 때 더 효율적"으로 한정해서 읽어야 한다.
- 주장 ①도 저자 코드의 손실 누적 때문에 다항식 정의함수가 유리하게 나온 것으로 보이며, 독립적으로 학습하면 2차원 예제에서는 Circular와 Linear가 대체로 더 낫다.
- 한계: 반복은 20회, ablation은 Swiss Roll 하나에 seed 3개다. 비선형 정의함수의 이점은 고차원 데이터에서 커질 수 있는데, 여기서는 2차원 예제만 봤다.

## 6. 폴더 구조와 실행

```
2026-2_GSW/
├── README.md
├── requirements.txt
├── code/
│   ├── gsw_lib.py                      # GSW/max-GSW(Algorithm 1·2), 목표분포, 정확한 W2, flow
│   ├── 01_paper_text_reproduction.py   # 논문 텍스트 설정으로 5.1절 재현 (5분포 × 4함수 × 20회)
│   └── 02_ablation.py                  # 저자 코드 기준, 요인 A~D를 하나씩 논문 쪽으로
└── results/
    ├── figures/
    └── tables/
```

```bash
pip install -r requirements.txt
cd code
python 01_paper_text_reproduction.py 20   # 반복 수
python 02_ablation.py 3                   # seed 3개
```

## 참고

- Kolouri, S. et al. (2019). 위 논문. https://arxiv.org/abs/1902.00434
- Kolouri, S., Pope, P. E., Martin, C. E., & Rohde, G. K. (2019). Sliced Wasserstein auto-encoders. *ICLR 2019*.
- Deshpande, I., Zhang, Z., & Schwing, A. G. (2018). Generative modeling using the sliced Wasserstein distance. *CVPR 2018*.
- Kuchment, P. (2006). Generalized transforms of Radon type and their applications. *Proceedings of Symposia in Applied Mathematics*, 63.
- Rouvière, F. (2015). Nonlinear Radon and Fourier transforms. (Preprint)
- Villani, C. (2008). *Optimal Transport: Old and New*. Springer.
