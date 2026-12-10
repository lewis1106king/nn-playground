# 신경망 놀이터

라이브러리 없이 직접 만든 2차원 신경망 놀이터입니다. 점을 두 클래스로 나누는 경계를 눈으로 보고, 한 점에서는 순전파와 역전파가 어떻게 흐르는지도 따라갈 수 있습니다.

[데모 열기](https://lewis1106king.github.io/nn-playground/)

![원이 갈라진 결정 경계와 손실 곡선](docs/hero.png)

## English summary

`nn-playground` is a small neural-network lab built without an ML library. A TypeScript engine implements matrices, dense layers, ReLU / tanh / sigmoid, softmax with cross-entropy, mean squared error, L2, and SGD, momentum, and Adam. Training runs in a web worker. The Korean UI lets you pick a 2D dataset (or draw points), edit the architecture, and watch the decision boundary, per-neuron heatmaps, weight edges, and the loss curve. A step mode pauses on one sample and shows the forward values and the backward gradients. Unit tests include central-difference gradient checks.

## 데모

학습을 켜고, 한 점의 역전파를 넘긴 뒤, 나선 데이터로 바꾸는 장면입니다.

![학습, 역전파 설명, 나선 데이터](docs/demo.gif)

역전파 모드에서는 오른쪽 패널이 그 점의 값과 짧은 설명을 보여 줍니다.

![은닉 2층의 순전파 값](docs/backprop.png)

## 역전파는 이렇게 계산됩니다

은닉층과 출력층의 순전파는 같습니다. 입력 행렬의 각 행이 샘플 하나입니다.

$$
z^{(l)} = a^{(l-1)} W^{(l)} + b^{(l)}, \qquad a^{(l)} = f\!\left(z^{(l)}\right)
$$

$f$는 ReLU, tanh, 시그모이드 중 하나입니다. 교차 엔트로피를 쓸 때 출력층은 활성화 없이 로짓만 내고, 평균제곱오차를 쓸 때는 시그모이드를 통과합니다.

소프트맥스는 로짓에서 행마다 최댓값을 빼서 계산합니다.

$$
p_{ik} = \frac{\exp(z_{ik} - \max_j z_{ij})}{\sum_j \exp(z_{ij} - \max_j z_{ij})}
$$

평균 교차 엔트로피와 로짓 기울기는 다음과 같습니다. $y$는 원-핫 정답입니다.

$$
\mathcal{L}_{\mathrm{data}} = -\frac{1}{N}\sum_{i=1}^{N}\sum_k y_{ik}\log p_{ik}, \qquad
\frac{\partial \mathcal{L}_{\mathrm{data}}}{\partial z_{ik}} = \frac{p_{ik} - y_{ik}}{N}
$$

평균제곱오차는 출력의 모든 원소에 대해 평균을 냅니다.

$$
\mathcal{L}_{\mathrm{MSE}} = \frac{1}{NC}\sum_{i,k}(a_{ik} - y_{ik})^{2}
$$

층마다 기울기는 연쇄 법칙을 행렬로 적으면 이렇게 됩니다.

$$
\frac{\partial\mathcal{L}}{\partial z^{(l)}}
  = \frac{\partial\mathcal{L}}{\partial a^{(l)}} \odot f'\!\left(z^{(l)}\right)
$$

$$
\frac{\partial\mathcal{L}}{\partial W^{(l)}}
  = \left(a^{(l-1)}\right)^{\!\top}
    \frac{\partial\mathcal{L}}{\partial z^{(l)}},
\quad
\frac{\partial\mathcal{L}}{\partial b^{(l)}}
  = \sum_{i} \frac{\partial\mathcal{L}}{\partial z^{(l)}_{i}},
\quad
\frac{\partial\mathcal{L}}{\partial a^{(l-1)}}
  = \frac{\partial\mathcal{L}}{\partial z^{(l)}}
    \left(W^{(l)}\right)^{\!\top}
$$

L2는 데이터 손실에 가중치 제곱합을 더합니다. Adam을 써도 규제 항은 기울기에 먼저 더한 뒤 모멘트를 갱신합니다. 디커플드 AdamW는 쓰지 않았습니다.

$$
\mathcal{L}
  = \mathcal{L}_{\mathrm{data}} + \frac{\lambda}{2}\sum_k w_k^{2},
\qquad
\frac{\partial\mathcal{L}}{\partial w_k}
  \mathrel{+}= \lambda w_k
$$

옵티마이저는 세 가지입니다.

$$
\begin{aligned}
\mathrm{SGD}&: & \theta &\leftarrow \theta - \eta g \\
\mathrm{Momentum}&: & v &\leftarrow 0.9\,v + g, & \theta &\leftarrow \theta - \eta v \\
\mathrm{Adam}&: & m &\leftarrow \beta_1 m + (1-\beta_1)g, &
v &\leftarrow \beta_2 v + (1-\beta_2)g^{2} \\
&& \hat m &= m / (1-\beta_1^{t}), &
\hat v &= v / (1-\beta_2^{t}) \\
&& \theta &\leftarrow \theta - \eta\, \hat m / (\sqrt{\hat v}+\epsilon)
\end{aligned}
$$

$\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$ 입니다. 한 단계는 전체 배치입니다.

## 엔진 구조

브라우저는 그림을 그리고, 계산은 워커가 합니다. UI가 멈추지 않게 하려는 것입니다.

```mermaid
flowchart LR
  UI[React UI] -->|설정, 점, 학습 요청| Worker[Web Worker]
  Worker --> Train[전체 배치 학습]
  Train --> Net[Network]
  Net --> Dense[Dense layer]
  Dense --> Act[ReLU / tanh / sigmoid]
  Net --> Loss[softmax CE 또는 MSE]
  Train --> Opt[SGD / Momentum / Adam]
  Worker -->|경계, 뉴런 맵, 가중치, 손실| UI
```

좌표는 $-1$에서 $1$입니다. 입력은 $x, y$ 두 개이고 출력은 클래스 A, B 두 개입니다.

## 기울기 검사

해석적 기울기를 중앙 차분 $(L(\theta+\epsilon)-L(\theta-\epsilon))/(2\epsilon)$, $\epsilon = 10^{-5}$ 과 비교했습니다. 상대오차는 $|a-n| / \max(|a|, |n|, 10^{-8})$ 입니다. 망은 입력 2, 은닉 4-4, 출력 2이고 샘플은 4개입니다. ReLU는 전활성화가 0 근처에 있으면 미분이 점프하므로, 그 값이 꺾인 자리에서 떨어진 시드만 검사했습니다.

| 활성화 | 손실 | L2 | 매개변수 | 최대 상대오차 | 평균 상대오차 |
| --- | --- | ---: | ---: | ---: | ---: |
| tanh | 교차 엔트로피 | 0 | 42 | 1.26e-8 | 5.44e-10 |
| tanh | 평균제곱오차 | 0 | 42 | 5.04e-8 | 1.65e-9 |
| sigmoid | 교차 엔트로피 | 0 | 42 | 2.68e-7 | 1.36e-8 |
| sigmoid | 평균제곱오차 | 0.01 | 42 | 4.85e-8 | 2.47e-9 |
| relu | 교차 엔트로피 | 0 | 42 | 3.39e-9 | 3.48e-10 |
| relu | 평균제곱오차 | 0.01 | 42 | 1.12e-8 | 5.35e-10 |

같은 표는 `npm run gradcheck`로 다시 뽑을 수 있습니다. 단위 테스트는 이 검사와 함께, 분리되는 가우시안과 원을 실제로 학습하는지도 확인합니다.

## 배운 점

- 소프트맥스와 교차 엔트로피를 따로 미분하면 식이 길지만, 합치면 로짓 기울기는 확률에서 정답을 뺀 값이 됩니다. 로짓이 `[0, 0]`이고 정답이 `[1, 0]`일 때 기울기가 `[-0.5, 0.5]`인 것을 손으로 맞춘 뒤에야 일반 코드가 믿어졌습니다.
- 형상만 검사하면 부호가 뒤집혀도 테스트를 통과합니다. 중앙 차분은 그 실수를 바로 잡아 줍니다.
- ReLU는 0에서 미분이 끊깁니다. 코드가 맞아도 전활성화가 0에 걸치면 수치 기울기와 어긋나서, 검사 시드를 고를 때 그 근처를 피했습니다.
- Adam은 1차, 2차 모멘트가 0에서 시작하므로, $1-\beta^t$로 나누지 않으면 첫 걸음이 비정상적으로 작습니다. 첫 스텝을 공식에 그대로 대입해 확인했습니다.
- 손실을 배치 평균으로 두면 데이터 기울기는 평균이 되고, L2 기울기는 $\lambda w$입니다. 배치 크기가 바뀌면 규제 강도가 달라지므로, 이 놀이터는 전체 배치만 씁니다.
- 학습을 메인 스레드에서 돌리면 슬라이더가 멈춥니다. 스텝과 격자 추론을 워커로 보내고, 화면은 스냅샷만 그립니다.
- `Number(null)`은 0입니다. 주소에 없는 학습률을 0으로 읽었다가 최솟값으로 잘라, 화면에서는 손실이 거의 안 줄었습니다. 없는 값은 기본값을 유지하게 고쳤습니다.

## 실행 방법

```bash
npm install
npm test
npm run test:e2e
npm run dev
```

개발 서버 주소는 [http://127.0.0.1:5173/nn-playground/](http://127.0.0.1:5173/nn-playground/) 입니다. 배포와 같은 base path를 씁니다.

```bash
npm run build
npm run gradcheck
```

`npm run build`는 `dist/`를 만듭니다. GitHub Pages 주소는 [https://lewis1106king.github.io/nn-playground/](https://lewis1106king.github.io/nn-playground/) 입니다. 실험 설정은 쿼리스트링에 들어가서 주소만 복사해도 같은 화면이 열립니다.

## 기술

Vite, React, TypeScript strict, Tailwind CSS v4, Canvas, SVG. 테스트는 Vitest와 Playwright입니다. 신경망 계산에는 외부 ML 라이브러리를 쓰지 않았습니다.

## 크레딧

- 화면의 발상은 [TensorFlow Playground](https://playground.tensorflow.org)를 참고했습니다. 코드는 가져오지 않았습니다.
- 한 점을 따라가며 설명하는 방식은 [Distill](https://distill.pub)의 글에서 배웠습니다.
- 글꼴은 [Pretendard](https://github.com/orioncactus/pretendard), 길형진, SIL Open Font License 1.1.
- UI를 다듬을 때 Linear, Vercel, 토스의 여백과 타이포그래피를 참고했습니다.
