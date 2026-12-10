import { describe, expect, it } from 'vitest';
import { Mat } from './mat';
import { Network } from './network';
import { createOptimizer } from './optimizers';
import type { NetworkConfig } from './types';

const config: NetworkConfig = {
  inputSize: 2,
  hiddenSizes: [2],
  outputSize: 2,
  activation: 'tanh',
  loss: 'mse',
  l2: 0,
  seed: 4,
};

describe('optimizers', () => {
  it('applies SGD as parameter minus learning rate times gradient', () => {
    const net = new Network(config);
    const opt = createOptimizer('sgd', net.layers);
    const x = Mat.fromRows([[0.2, -0.5]]);
    const y = Mat.fromRows([[1, 0]]);
    const before = net.layers[0].W.data[0];
    const { layers } = net.backward(x, y);
    const grad = layers[0].gradW.data[0];
    opt.step(net.layers, layers, 0.1);
    expect(net.layers[0].W.data[0]).toBeCloseTo(before - 0.1 * grad, 12);
  });

  it('accumulates momentum velocity', () => {
    const net = new Network(config);
    const opt = createOptimizer('momentum', net.layers);
    const x = Mat.fromRows([[0.2, -0.5]]);
    const y = Mat.fromRows([[1, 0]]);
    const first = net.backward(x, y);
    const g1 = first.layers[0].gradW.data[0];
    const w0 = net.layers[0].W.data[0];
    opt.step(net.layers, first.layers, 0.2);
    const w1 = net.layers[0].W.data[0];
    expect(w1).toBeCloseTo(w0 - 0.2 * g1, 12);
    const second = net.backward(x, y);
    const g2 = second.layers[0].gradW.data[0];
    opt.step(net.layers, second.layers, 0.2);
    const velocity = 0.9 * g1 + g2;
    expect(net.layers[0].W.data[0]).toBeCloseTo(w1 - 0.2 * velocity, 12);
  });

  it('matches Adam bias correction on the first step of one weight', () => {
    const net = new Network({ ...config, hiddenSizes: [], seed: 1 });
    net.layers[0].W.data[0] = 1;
    const grad = net.layers[0].W.clone();
    grad.data.fill(0);
    grad.data[0] = 0.5;
    const biasGrad = net.layers[0].b.clone();
    const opt = createOptimizer('adam', net.layers);
    opt.step(net.layers, [{ gradW: grad, gradB: biasGrad }], 0.1);
    const m = 0.1 * 0.5;
    const v = 0.001 * 0.25;
    const mhat = m / 0.1;
    const vhat = v / 0.001;
    const expected = 1 - (0.1 * mhat) / (Math.sqrt(vhat) + 1e-8);
    expect(net.layers[0].W.data[0]).toBeCloseTo(expected, 12);
  });
});
