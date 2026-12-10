import { activate, activationBackward, type ActivationName } from './activations';
import { meanSquaredError, softmax, softmaxCrossEntropy } from './losses';
import { Mat } from './mat';
import { mulberry32, randn } from './rng';
import type { ExplainLayer, ExplainTrace, NetworkConfig } from './types';

export interface DenseLayer {
  inSize: number;
  outSize: number;
  activation: ActivationName;
  W: Mat;
  b: Mat;
}

export interface LayerPass {
  input: Mat;
  z: Mat;
  a: Mat;
  gradZ: Mat;
  gradW: Mat;
  gradB: Mat;
  gradInput: Mat;
}

export interface BackwardResult {
  loss: number;
  dataLoss: number;
  l2Loss: number;
  layers: LayerPass[];
  output: Mat;
  probs: Mat | null;
}

function copyConfig(config: NetworkConfig): NetworkConfig {
  return {
    ...config,
    hiddenSizes: [...config.hiddenSizes],
  };
}

/**
 * Fully connected network.
 *
 * Forward: z = X W + b, a = f(z)
 * Backward: dL/dW = X^T dL/dz, dL/db = sum(dL/dz), dL/dX = dL/dz W^T
 * Softmax + cross-entropy: dL/dlogits = (probability - target) / batch
 * L2: loss += (lambda/2) ||W||^2, and dL/dW += lambda W
 */
export class Network {
  readonly config: NetworkConfig;
  readonly layers: DenseLayer[];

  constructor(config: NetworkConfig) {
    validateConfig(config);
    this.config = copyConfig(config);
    const rng = mulberry32(config.seed);
    const sizes = [config.inputSize, ...config.hiddenSizes, config.outputSize];
    this.layers = [];
    for (let i = 0; i < sizes.length - 1; i++) {
      const isOutput = i === sizes.length - 2;
      const activation: ActivationName = isOutput
        ? config.loss === 'mse'
          ? 'sigmoid'
          : 'linear'
        : config.activation;
      const fanIn = sizes[i];
      const fanOut = sizes[i + 1];
      const scale = activation === 'relu' ? Math.sqrt(2 / fanIn) : Math.sqrt(1 / fanIn);
      const W = Mat.zeros(fanIn, fanOut);
      for (let k = 0; k < W.data.length; k++) W.data[k] = randn(rng) * scale;
      this.layers.push({
        inSize: fanIn,
        outSize: fanOut,
        activation,
        W,
        b: Mat.zeros(1, fanOut),
      });
    }
  }

  setL2(l2: number): void {
    if (!Number.isFinite(l2) || l2 < 0) throw new Error('l2 must be a non-negative finite number');
    this.config.l2 = l2;
  }

  forward(input: Mat): { passes: { input: Mat; z: Mat; a: Mat }[]; output: Mat } {
    if (input.cols !== this.config.inputSize) {
      throw new Error(`expected ${this.config.inputSize} features, got ${input.cols}`);
    }
    const passes: { input: Mat; z: Mat; a: Mat }[] = [];
    let current = input;
    for (const layer of this.layers) {
      const z = current.matmul(layer.W).addRow(layer.b);
      const a = activate(layer.activation, z);
      passes.push({ input: current, z, a });
      current = a;
    }
    return { passes, output: current };
  }

  private penalties(): { loss: number; count: number } {
    if (this.config.l2 === 0) return { loss: 0, count: 0 };
    let sum = 0;
    let count = 0;
    for (const layer of this.layers) {
      for (let i = 0; i < layer.W.data.length; i++) sum += layer.W.data[i] * layer.W.data[i];
      count += layer.W.data.length;
    }
    return { loss: 0.5 * this.config.l2 * sum, count };
  }

  computeLoss(input: Mat, target: Mat): number {
    return this.backward(input, target).loss;
  }

  backward(input: Mat, target: Mat): BackwardResult {
    const { passes, output } = this.forward(input);
    if (output.rows !== target.rows || output.cols !== target.cols) {
      throw new Error(
        `target shape ${target.rows}x${target.cols} does not match output ${output.rows}x${output.cols}`,
      );
    }

    let dataLoss: number;
    let gradA: Mat;
    let probs: Mat | null = null;
    if (this.config.loss === 'cross_entropy') {
      const result = softmaxCrossEntropy(output, target);
      dataLoss = result.loss;
      gradA = result.grad;
      probs = result.probs;
    } else {
      const result = meanSquaredError(output, target);
      dataLoss = result.loss;
      gradA = result.grad;
    }

    const l2 = this.penalties();
    const layers: LayerPass[] = new Array(this.layers.length);
    for (let i = this.layers.length - 1; i >= 0; i--) {
      const layer = this.layers[i];
      const pass = passes[i];
      const gradZ = activationBackward(layer.activation, pass.z, pass.a, gradA);
      const gradW = pass.input.transpose().matmul(gradZ);
      if (this.config.l2 !== 0) {
        for (let k = 0; k < gradW.data.length; k++) {
          gradW.data[k] += this.config.l2 * layer.W.data[k];
        }
      }
      const gradB = gradZ.sumRows();
      const gradInput = gradZ.matmul(layer.W.transpose());
      layers[i] = {
        input: pass.input,
        z: pass.z,
        a: pass.a,
        gradZ,
        gradW,
        gradB,
        gradInput,
      };
      gradA = gradInput;
    }

    return {
      loss: dataLoss + l2.loss,
      dataLoss,
      l2Loss: l2.loss,
      layers,
      output,
      probs,
    };
  }

  explain(input: Mat, target: Mat): ExplainTrace {
    if (input.rows !== 1 || target.rows !== 1) {
      throw new Error('explain expects a single sample');
    }
    const result = this.backward(input, target);
    const outputRow = result.probs ? result.probs : result.output;
    const label: 0 | 1 = target.at(0, 1) > target.at(0, 0) ? 1 : 0;
    const layers: ExplainLayer[] = result.layers.map((pass, index) => ({
      activation: this.layers[index].activation,
      input: pass.input.toRows()[0],
      z: pass.z.toRows()[0],
      a: pass.a.toRows()[0],
      gradZ: pass.gradZ.toRows()[0],
      gradInput: pass.gradInput.toRows()[0],
      bias: this.layers[index].b.toRows()[0],
      gradB: pass.gradB.toRows()[0],
      weights: this.layers[index].W.toRows(),
      gradW: pass.gradW.toRows(),
    }));
    return {
      input: input.toRows()[0],
      target: target.toRows()[0],
      label,
      output: outputRow.toRows()[0],
      logits: this.config.loss === 'cross_entropy' ? result.output.toRows()[0] : undefined,
      loss: result.loss,
      dataLoss: result.dataLoss,
      l2Loss: result.l2Loss,
      lossName: this.config.loss,
      l2: this.config.l2,
      layers,
    };
  }

  /** Class scores used for accuracy and the decision field. Column 1 is class B. */
  classScores(output: Mat): Mat {
    if (this.config.loss === 'cross_entropy') return softmax(output);
    return output;
  }
}

export function validateConfig(config: NetworkConfig): void {
  if (!Number.isInteger(config.inputSize) || config.inputSize < 1) {
    throw new Error('inputSize must be a positive integer');
  }
  if (!Number.isInteger(config.outputSize) || config.outputSize < 1) {
    throw new Error('outputSize must be a positive integer');
  }
  if (config.hiddenSizes.length > 8) throw new Error('too many hidden layers');
  for (const size of config.hiddenSizes) {
    if (!Number.isInteger(size) || size < 1 || size > 64) {
      throw new Error(`invalid hidden size ${size}`);
    }
  }
  if (!Number.isFinite(config.l2) || config.l2 < 0) throw new Error('invalid l2');
  if (!Number.isFinite(config.seed)) throw new Error('invalid seed');
}
