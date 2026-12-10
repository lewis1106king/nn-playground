import { describe, expect, it } from 'vitest';
import { generateDataset } from './datasets';

describe('datasets', () => {
  it('is deterministic and keeps both classes inside the square', () => {
    const a = generateDataset('spiral', 80, 0.05, 4);
    const b = generateDataset('spiral', 80, 0.05, 4);
    expect(a).toEqual(b);
    expect(a.some((point) => point.label === 0)).toBe(true);
    expect(a.some((point) => point.label === 1)).toBe(true);
    for (const point of a) {
      expect(point.x).toBeGreaterThanOrEqual(-1);
      expect(point.x).toBeLessThanOrEqual(1);
      expect(point.y).toBeGreaterThanOrEqual(-1);
      expect(point.y).toBeLessThanOrEqual(1);
    }
  });

  it('changes when the seed changes', () => {
    const a = generateDataset('circle', 40, 0, 1);
    const b = generateDataset('circle', 40, 0, 2);
    expect(a).not.toEqual(b);
  });
});
