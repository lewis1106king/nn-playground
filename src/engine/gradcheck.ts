import { Mat } from './mat';
import { Network } from './network';
import type { NetworkConfig } from './types';

export interface GradWorst {
  where: string;
  analytical: number;
  numerical: number;
  relative: number;
}

export interface GradReport {
  maxRelative: number;
  meanRelative: number;
  count: number;
  loss: number;
  worst: GradWorst;
}

/**
 * Central-difference check of every weight and bias.
 * relative = |analytical - numerical| / max(|analytical|, |numerical|, 1e-8)
 */
export function gradientCheck(config: NetworkConfig, input: Mat, target: Mat, eps = 1e-5): GradReport {
  const net = new Network(config);
  const analytical = net.backward(input, target);
  let maxRelative = 0;
  let sumRelative = 0;
  let count = 0;
  let worst: GradWorst = {
    where: 'none',
    analytical: 0,
    numerical: 0,
    relative: 0,
  };

  const consider = (where: string, analyticalValue: number, numericalValue: number) => {
    const diff = Math.abs(analyticalValue - numericalValue);
    const relative = diff / Math.max(Math.abs(analyticalValue), Math.abs(numericalValue), 1e-8);
    sumRelative += relative;
    count += 1;
    if (relative > maxRelative) {
      maxRelative = relative;
      worst = { where, analytical: analyticalValue, numerical: numericalValue, relative };
    }
  };

  for (let layerIndex = 0; layerIndex < net.layers.length; layerIndex++) {
    const layer = net.layers[layerIndex];
    for (let k = 0; k < layer.W.data.length; k++) {
      const original = layer.W.data[k];
      layer.W.data[k] = original + eps;
      const plus = net.computeLoss(input, target);
      layer.W.data[k] = original - eps;
      const minus = net.computeLoss(input, target);
      layer.W.data[k] = original;
      const numerical = (plus - minus) / (2 * eps);
      const row = Math.floor(k / layer.W.cols);
      const col = k % layer.W.cols;
      consider(`W${layerIndex}[${row},${col}]`, analytical.layers[layerIndex].gradW.data[k], numerical);
    }
    for (let k = 0; k < layer.b.data.length; k++) {
      const original = layer.b.data[k];
      layer.b.data[k] = original + eps;
      const plus = net.computeLoss(input, target);
      layer.b.data[k] = original - eps;
      const minus = net.computeLoss(input, target);
      layer.b.data[k] = original;
      const numerical = (plus - minus) / (2 * eps);
      consider(`b${layerIndex}[${k}]`, analytical.layers[layerIndex].gradB.data[k], numerical);
    }
  }

  return {
    maxRelative,
    meanRelative: count === 0 ? 0 : sumRelative / count,
    count,
    loss: analytical.loss,
    worst,
  };
}

/** True when every ReLU pre-activation is far enough from 0 that the kink will not dominate a finite difference. */
export function reluPreactivationsClear(net: Network, input: Mat, margin = 0.05): boolean {
  const { passes } = net.forward(input);
  for (let i = 0; i < net.layers.length; i++) {
    if (net.layers[i].activation !== 'relu') continue;
    for (let k = 0; k < passes[i].z.data.length; k++) {
      if (Math.abs(passes[i].z.data[k]) < margin) return false;
    }
  }
  return true;
}
