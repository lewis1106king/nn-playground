import type { Mat } from './mat';
import type { DenseLayer } from './network';
import type { OptimizerName } from './types';

interface Slot {
  m: Float64Array;
  v: Float64Array;
}

export interface ParameterGrad {
  gradW: Mat;
  gradB: Mat;
}

/**
 * SGD:          w := w - lr * g
 * Momentum:     v := beta v + g,  w := w - lr * v
 * Adam:         Kingma & Ba, bias-corrected moments, then
 *               w := w - lr * mhat / (sqrt(vhat) + eps)
 *
 * L2 is already folded into g by Network.backward (not decoupled AdamW).
 */
export class Optimizer {
  readonly beta = 0.9;
  readonly beta1 = 0.9;
  readonly beta2 = 0.999;
  readonly eps = 1e-8;

  name: OptimizerName;
  private slots: { W: Slot; b: Slot }[] = [];
  private t = 0;

  constructor(name: OptimizerName, layers: DenseLayer[]) {
    this.name = name;
    this.reset(layers);
  }

  reset(layers: DenseLayer[]): void {
    this.t = 0;
    this.slots = layers.map((layer) => ({
      W: zerosSlot(layer.W.data.length),
      b: zerosSlot(layer.b.data.length),
    }));
  }

  step(layers: DenseLayer[], grads: ParameterGrad[], lr: number): void {
    if (!Number.isFinite(lr) || lr < 0) throw new Error('learning rate must be finite and non-negative');
    if (grads.length !== layers.length || this.slots.length !== layers.length) {
      throw new Error('optimizer state does not match the network');
    }
    if (this.name === 'adam') this.t += 1;
    for (let i = 0; i < layers.length; i++) {
      const grad = grads[i];
      if (grad.gradW.data.length !== layers[i].W.data.length || grad.gradB.data.length !== layers[i].b.data.length) {
        throw new Error(`gradient shape mismatch at layer ${i}`);
      }
      this.apply(layers[i].W.data, grad.gradW.data, this.slots[i].W, lr);
      this.apply(layers[i].b.data, grad.gradB.data, this.slots[i].b, lr);
    }
  }

  private apply(param: Float64Array, grad: Float64Array, slot: Slot, lr: number): void {
    if (this.name === 'sgd') {
      for (let i = 0; i < param.length; i++) param[i] -= lr * grad[i];
      return;
    }
    if (this.name === 'momentum') {
      for (let i = 0; i < param.length; i++) {
        slot.m[i] = this.beta * slot.m[i] + grad[i];
        param[i] -= lr * slot.m[i];
      }
      return;
    }
    const correct1 = 1 - this.beta1 ** this.t;
    const correct2 = 1 - this.beta2 ** this.t;
    for (let i = 0; i < param.length; i++) {
      slot.m[i] = this.beta1 * slot.m[i] + (1 - this.beta1) * grad[i];
      slot.v[i] = this.beta2 * slot.v[i] + (1 - this.beta2) * grad[i] * grad[i];
      const mhat = slot.m[i] / correct1;
      const vhat = slot.v[i] / correct2;
      param[i] -= (lr * mhat) / (Math.sqrt(vhat) + this.eps);
    }
  }
}

function zerosSlot(length: number): Slot {
  return { m: new Float64Array(length), v: new Float64Array(length) };
}

export function createOptimizer(name: OptimizerName, layers: DenseLayer[]): Optimizer {
  return new Optimizer(name, layers);
}
