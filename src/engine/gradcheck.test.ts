import { describe, expect, it } from 'vitest';
import { generateDataset } from '../data/datasets';
import { gradientCheck, reluPreactivationsClear } from './gradcheck';
import { Mat } from './mat';
import { Network } from './network';
import { accuracyOf, createTrainer, lossOf, trainSteps } from './train';
import type { HiddenActivation, LossName, NetworkConfig } from './types';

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

function config(activation: HiddenActivation, loss: LossName, l2: number, seed: number): NetworkConfig {
  return {
    inputSize: 2,
    hiddenSizes: [3, 3],
    outputSize: 2,
    activation,
    loss,
    l2,
    seed,
  };
}

function safeSeed(activation: HiddenActivation, loss: LossName, l2: number): number {
  if (activation !== 'relu') return 2;
  for (let seed = 1; seed < 50; seed++) {
    const net = new Network(config(activation, loss, l2, seed));
    if (reluPreactivationsClear(net, input)) return seed;
  }
  throw new Error('no ReLU seed stayed off the kink');
}

describe('gradient check', () => {
  const cases: Array<{ activation: HiddenActivation; loss: LossName; l2: number; limit: number }> = [
    { activation: 'tanh', loss: 'cross_entropy', l2: 0, limit: 1e-5 },
    { activation: 'tanh', loss: 'mse', l2: 0, limit: 1e-5 },
    { activation: 'sigmoid', loss: 'cross_entropy', l2: 0, limit: 1e-5 },
    { activation: 'sigmoid', loss: 'mse', l2: 0.01, limit: 1e-5 },
    { activation: 'relu', loss: 'cross_entropy', l2: 0, limit: 1e-4 },
    { activation: 'relu', loss: 'mse', l2: 0.01, limit: 1e-4 },
  ];

  for (const item of cases) {
    it(`${item.activation} / ${item.loss} / l2=${item.l2}`, () => {
      const seed = safeSeed(item.activation, item.loss, item.l2);
      const report = gradientCheck(config(item.activation, item.loss, item.l2, seed), input, target);
      expect(report.count).toBeGreaterThan(10);
      expect(report.maxRelative, JSON.stringify(report.worst)).toBeLessThan(item.limit);
    });
  }

  it('adds lambda W to the weight gradient', () => {
    const base = config('tanh', 'mse', 0, 5);
    const plain = new Network(base);
    const regularized = new Network({ ...base, l2: 0.2 });
    for (const net of [plain, regularized]) {
      net.layers[0].W.data[0] = 0.75;
    }
    const g0 = plain.backward(input, target).layers[0].gradW.data[0];
    const g1 = regularized.backward(input, target).layers[0].gradW.data[0];
    expect(g1 - g0).toBeCloseTo(0.2 * 0.75, 10);
  });

  it('reproduces weights from the seed', () => {
    const a = new Network(config('relu', 'cross_entropy', 0, 9));
    const b = new Network(config('relu', 'cross_entropy', 0, 9));
    const c = new Network(config('relu', 'cross_entropy', 0, 10));
    expect(Array.from(a.layers[0].W.data)).toEqual(Array.from(b.layers[0].W.data));
    expect(Array.from(a.layers[0].W.data)).not.toEqual(Array.from(c.layers[0].W.data));
  });
});

describe('learning a separable set', () => {
  it('fits two Gaussians with a linear softmax model', () => {
    const points = generateDataset('gaussian', 80, 0.02, 3);
    const trainer = createTrainer(
      {
        inputSize: 2,
        hiddenSizes: [],
        outputSize: 2,
        activation: 'relu',
        loss: 'cross_entropy',
        l2: 0,
        seed: 1,
      },
      'adam',
    );
    const initial = lossOf(trainer.network, points);
    trainSteps(trainer, points, 0.15, 60);
    expect(trainer.lastLoss).toBeLessThan(initial * 0.55);
    expect(accuracyOf(trainer.network, points)).toBeGreaterThan(0.9);
  });

  it('fits a circle with a small ReLU network', () => {
    const points = generateDataset('circle', 100, 0.02, 2);
    const trainer = createTrainer(
      {
        inputSize: 2,
        hiddenSizes: [8, 8],
        outputSize: 2,
        activation: 'relu',
        loss: 'cross_entropy',
        l2: 0,
        seed: 2,
      },
      'adam',
    );
    const initial = lossOf(trainer.network, points);
    trainSteps(trainer, points, 0.08, 80);
    expect(trainer.lastLoss).toBeLessThan(initial);
    expect(accuracyOf(trainer.network, points)).toBeGreaterThan(0.85);
  });
});
