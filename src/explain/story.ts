import type { ActivationName } from '../engine/activations';
import type { ExplainLayer, ExplainTrace } from '../engine/types';
import { formatFixed, formatVector } from './format';

export type StoryPhase = 'data' | 'forward' | 'loss' | 'backward';
export type EdgeMode = 'weight' | 'grad';

export interface StoryTable {
  headers: string[];
  rows: string[][];
}

export interface StoryStep {
  id: string;
  title: string;
  body: string;
  phase: StoryPhase;
  highlightLayer: number | null;
  edgeMode: EdgeMode;
  table?: StoryTable;
}

const ACTIVATION_FORWARD: Record<ActivationName, string> = {
  relu: 'ReLU는 z가 0보다 크면 z를, 아니면 0을 출력합니다.',
  tanh: 'tanh는 z를 -1과 1 사이로 바꿉니다.',
  sigmoid: '시그모이드는 z를 0과 1 사이로 바꿉니다.',
  linear: '이 층은 활성화 없이 z를 점수로 그대로 씁니다.',
};

function layerTitle(index: number, total: number): string {
  if (index === total - 1) return '출력층';
  return `은닉 ${index + 1}층`;
}

function workedForward(layer: ExplainLayer): string {
  let best = 0;
  let bestAbs = -1;
  for (let j = 0; j < layer.z.length; j++) {
    const abs = Math.abs(layer.z[j]);
    if (abs > bestAbs) {
      bestAbs = abs;
      best = j;
    }
  }
  return `값이 가장 크게 움직인 뉴런은 ${best + 1}번입니다. z는 ${formatFixed(layer.z[best], 4)}, 활성화 출력은 ${formatFixed(layer.a[best], 4)}입니다.`;
}

function dominantGrad(layer: ExplainLayer): string {
  let bestI = 0;
  let bestJ = 0;
  let bestAbs = -1;
  let best = 0;
  for (let i = 0; i < layer.gradW.length; i++) {
    for (let j = 0; j < layer.gradW[i].length; j++) {
      const value = layer.gradW[i][j];
      if (Math.abs(value) > bestAbs) {
        bestAbs = Math.abs(value);
        best = value;
        bestI = i;
        bestJ = j;
      }
    }
  }
  return `절댓값이 가장 큰 가중치 기울기는 앞 층 ${bestI + 1}번째 값에서 이 층 ${bestJ + 1}번째 뉴런으로 가는 연결이고, 값은 ${formatFixed(best, 4)}입니다.`;
}

function forwardTable(layer: ExplainLayer): StoryTable {
  return {
    headers: ['뉴런', 'z', '출력'],
    rows: layer.z.map((z, index) => [String(index + 1), formatFixed(z, 3), formatFixed(layer.a[index], 3)]),
  };
}

function backwardTable(layer: ExplainLayer): StoryTable {
  return {
    headers: ['뉴런', 'z 기울기', '편향 기울기'],
    rows: layer.gradZ.map((grad, index) => [
      String(index + 1),
      formatFixed(grad, 4),
      formatFixed(layer.gradB[index], 4),
    ]),
  };
}

export function buildStory(trace: ExplainTrace, lr: number): StoryStep[] {
  const steps: StoryStep[] = [];
  const className = trace.label === 0 ? 'A' : 'B';
  steps.push({
    id: 'input',
    title: '입력',
    phase: 'data',
    highlightLayer: null,
    edgeMode: 'weight',
    body: `이 점의 좌표가 신경망의 입력입니다. 정답은 클래스 ${className}이고, 학습용 정답 벡터는 ${formatVector(trace.target)}입니다. 여기서는 이 한 점의 기울기만 따라갑니다. 학습 버튼을 누르면 모든 점을 한 번에 넣어 평균 기울기로 가중치를 옮깁니다.`,
    table: {
      headers: ['항목', '값'],
      rows: [
        ['x', formatFixed(trace.input[0] ?? 0, 3)],
        ['y', formatFixed(trace.input[1] ?? 0, 3)],
        ['정답', formatVector(trace.target)],
      ],
    },
  });

  trace.layers.forEach((layer, index) => {
    const name = layerTitle(index, trace.layers.length);
    steps.push({
      id: `forward-${index}`,
      title: `순전파 · ${name}`,
      phase: 'forward',
      highlightLayer: index,
      edgeMode: 'weight',
      body: `${name}의 각 뉴런은 앞 층 출력과 가중치의 내적에 편향을 더해 z를 만듭니다. ${ACTIVATION_FORWARD[layer.activation]} ${workedForward(layer)}`,
      table: forwardTable(layer),
    });
  });

  const outputLabels =
    trace.lossName === 'cross_entropy'
      ? ['클래스 A 확률', '클래스 B 확률']
      : ['클래스 A 출력', '클래스 B 출력'];
  const lossRows: string[][] = [
    [outputLabels[0], formatFixed(trace.output[0] ?? 0, 4)],
    [outputLabels[1], formatFixed(trace.output[1] ?? 0, 4)],
    ['데이터 손실', formatFixed(trace.dataLoss, 4)],
  ];
  if (trace.l2 > 0) {
    lossRows.push(['L2', formatFixed(trace.l2Loss, 4)]);
    lossRows.push(['전체 손실', formatFixed(trace.loss, 4)]);
  }
  const lossBody =
    trace.lossName === 'cross_entropy'
      ? `소프트맥스는 출력 점수를, 더하면 1이 되는 확률로 바꿉니다. 교차 엔트로피는 정답 클래스 확률의 로그에 마이너스를 붙인 값입니다. 그 확률이 1에 가까울수록 손실은 0에 가까워집니다.${
          trace.l2 > 0 ? ` 여기에 가중치 제곱 합의 λ/2, 즉 L2 ${formatFixed(trace.l2Loss, 4)}가 더해집니다.` : ''
        }`
      : `평균제곱오차는 예측과 정답의 차이를 제곱해 평균 낸 값입니다. 출력은 시그모이드를 지난 0과 1 사이의 값이고, 정답은 원-핫 벡터입니다.${
          trace.l2 > 0 ? ` L2 ${formatFixed(trace.l2Loss, 4)}가 더해져 전체 손실이 됩니다.` : ''
        }`;
  steps.push({
    id: 'loss',
    title: '손실',
    phase: 'loss',
    highlightLayer: trace.layers.length - 1,
    edgeMode: 'weight',
    body: lossBody,
    table: { headers: ['항목', '값'], rows: lossRows },
  });

  for (let index = trace.layers.length - 1; index >= 0; index--) {
    const layer = trace.layers[index];
    const name = layerTitle(index, trace.layers.length);
    const isOutput = index === trace.layers.length - 1;
    let body: string;
    if (isOutput && trace.lossName === 'cross_entropy') {
      const gap = trace.output.map((prob, i) => formatFixed(prob - (trace.target[i] ?? 0), 4));
      body = `교차 엔트로피와 소프트맥스를 이으면, 점수에 대한 기울기는 예측 확률에서 정답을 뺀 값이 됩니다. 이 샘플에서는 [${gap.join(', ')}]입니다. 음수인 클래스는 점수를 올리는 방향이고, 양수인 클래스는 내리는 방향입니다. ${dominantGrad(layer)} 학습률 ${formatFixed(lr, 4)}이면 그 가중치는 기울기에 학습률을 곱한 만큼 반대로 이동합니다.`;
    } else if (isOutput) {
      body = `평균제곱오차의 기울기는 예측과 정답의 차에서 시작합니다. 시그모이드 미분 a(1-a)를 곱하면, 0이나 1에 붙어 있는 뉴런은 기울기가 작아집니다. 이 샘플의 z 기울기는 ${formatVector(layer.gradZ, 4)}입니다. ${dominantGrad(layer)}`;
    } else {
      const blocked = layer.activation === 'relu' && layer.z.some((value) => value <= 0);
      const reluNote = blocked
        ? ' z가 0 이하인 뉴런은 ReLU 미분이 0이라 그 뉴런으로는 학습 신호가 가지 않습니다.'
        : '';
      const deriv =
        layer.activation === 'relu'
          ? 'ReLU'
          : layer.activation === 'tanh'
            ? 'tanh'
            : '시그모이드';
      body = `뒤에서 도착한 기울기에 ${deriv} 미분을 곱해 z 기울기를 만듭니다.${reluNote} 가중치 기울기는 이 층으로 들어온 값과 z 기울기의 곱이고, 그 기울기를 가중치에 다시 곱해 앞 층으로 보냅니다. ${dominantGrad(layer)} 학습률 ${formatFixed(lr, 4)}이면 그 연결은 반대 방향으로 움직입니다.`;
    }
    steps.push({
      id: `backward-${index}`,
      title: `역전파 · ${name}`,
      phase: 'backward',
      highlightLayer: index,
      edgeMode: 'grad',
      body,
      table: backwardTable(layer),
    });
  }

  return steps;
}
