import { Mat } from '../src/engine/mat';
import { Network } from '../src/engine/network';
import { gradientCheck, reluPreactivationsClear } from '../src/engine/gradcheck';
import type { HiddenActivation, LossName, NetworkConfig } from '../src/engine/types';

const input = Mat.fromRows([
  [0.2, -0.4],
  [-0.7, 0.3],
  [0.55, 0.15],
  [-0.25, -0.65],
]);
const target = Mat.fromRows([
  [1, 0],
  [0, 1],
  [0, 1],
  [1, 0],
]);

function makeConfig(activation: HiddenActivation, loss: LossName, l2: number, seed: number): NetworkConfig {
  return {
    inputSize: 2,
    hiddenSizes: [4, 4],
    outputSize: 2,
    activation,
    loss,
    l2,
    seed,
  };
}

function safeSeed(activation: HiddenActivation, loss: LossName, l2: number): number {
  if (activation !== 'relu') return 2;
  for (let seed = 1; seed < 60; seed++) {
    const net = new Network(makeConfig(activation, loss, l2, seed));
    if (reluPreactivationsClear(net, input)) return seed;
  }
  return 2;
}

const cases: Array<{ activation: HiddenActivation; loss: LossName; l2: number }> = [
  { activation: 'tanh', loss: 'cross_entropy', l2: 0 },
  { activation: 'tanh', loss: 'mse', l2: 0 },
  { activation: 'sigmoid', loss: 'cross_entropy', l2: 0 },
  { activation: 'sigmoid', loss: 'mse', l2: 0.01 },
  { activation: 'relu', loss: 'cross_entropy', l2: 0 },
  { activation: 'relu', loss: 'mse', l2: 0.01 },
];

console.log('| 활성화 | 손실 | L2 | 매개변수 | 최대 상대오차 | 평균 상대오차 |');
console.log('| --- | --- | ---: | ---: | ---: | ---: |');
for (const item of cases) {
  const seed = safeSeed(item.activation, item.loss, item.l2);
  const report = gradientCheck(makeConfig(item.activation, item.loss, item.l2, seed), input, target);
  const lossLabel = item.loss === 'cross_entropy' ? '교차 엔트로피' : '평균제곱오차';
  console.log(
    `| ${item.activation} | ${lossLabel} | ${item.l2} | ${report.count} | ${report.maxRelative.toExponential(2)} | ${report.meanRelative.toExponential(2)} |`,
  );
}
