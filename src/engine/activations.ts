import { Mat } from './mat';

export type ActivationName = 'relu' | 'tanh' | 'sigmoid' | 'linear';

export function reluScalar(z: number): number {
  return z > 0 ? z : 0;
}

export function sigmoidScalar(z: number): number {
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1 / (1 + e);
  }
  const e = Math.exp(z);
  return e / (1 + e);
}

export function tanhScalar(z: number): number {
  return Math.tanh(z);
}

export function applyScalar(name: ActivationName, z: number): number {
  switch (name) {
    case 'relu':
      return reluScalar(z);
    case 'tanh':
      return tanhScalar(z);
    case 'sigmoid':
      return sigmoidScalar(z);
    case 'linear':
      return z;
  }
}

/** Derivative of the activation at this pre-activation, using the activated value when that is stabler. */
export function activationDerivative(name: ActivationName, z: number, activated: number): number {
  switch (name) {
    case 'relu':
      return z > 0 ? 1 : 0;
    case 'tanh':
      return Math.max(0, 1 - activated * activated);
    case 'sigmoid':
      return activated * (1 - activated);
    case 'linear':
      return 1;
  }
}

export function activate(name: ActivationName, z: Mat): Mat {
  return z.map((value) => applyScalar(name, value));
}

export function activationBackward(name: ActivationName, z: Mat, activated: Mat, gradOut: Mat): Mat {
  z.assertSame(activated, 'activationBackward cache');
  z.assertSame(gradOut, 'activationBackward grad');
  const data = new Float64Array(z.data.length);
  for (let i = 0; i < data.length; i++) {
    data[i] = gradOut.data[i] * activationDerivative(name, z.data[i], activated.data[i]);
  }
  return new Mat(z.rows, z.cols, data);
}
