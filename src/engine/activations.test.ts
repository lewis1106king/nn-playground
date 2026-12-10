import { describe, expect, it } from 'vitest';
import {
  activationDerivative,
  applyScalar,
  sigmoidScalar,
  tanhScalar,
  type ActivationName,
} from './activations';

describe('activations', () => {
  it('matches known values', () => {
    expect(applyScalar('relu', -2)).toBe(0);
    expect(applyScalar('relu', 2)).toBe(2);
    expect(sigmoidScalar(0)).toBeCloseTo(0.5, 12);
    expect(tanhScalar(0)).toBeCloseTo(0, 12);
    expect(applyScalar('linear', 1.25)).toBe(1.25);
  });

  it('matches numerical derivatives away from the ReLU kink', () => {
    const names: ActivationName[] = ['relu', 'tanh', 'sigmoid', 'linear'];
    const samples = [-2, -0.4, 0.3, 1.5];
    const eps = 1e-6;
    for (const name of names) {
      for (const z of samples) {
        if (name === 'relu' && Math.abs(z) < 1e-3) continue;
        const numerical = (applyScalar(name, z + eps) - applyScalar(name, z - eps)) / (2 * eps);
        const activated = applyScalar(name, z);
        expect(activationDerivative(name, z, activated)).toBeCloseTo(numerical, 5);
      }
    }
  });

  it('gives ReLU a zero subgradient at zero', () => {
    expect(activationDerivative('relu', 0, 0)).toBe(0);
  });
});
