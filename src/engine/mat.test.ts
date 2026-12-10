import { describe, expect, it } from 'vitest';
import { Mat } from './mat';

describe('Mat', () => {
  it('multiplies rectangular matrices', () => {
    const a = Mat.fromRows([
      [1, 2],
      [3, 4],
    ]);
    const b = Mat.fromRows([
      [5, 6],
      [7, 8],
    ]);
    expect(a.matmul(b).toRows()).toEqual([
      [19, 22],
      [43, 50],
    ]);
  });

  it('transposes and adds a bias row', () => {
    const m = Mat.fromRows([
      [1, 2, 3],
      [4, 5, 6],
    ]);
    expect(m.transpose().toRows()).toEqual([
      [1, 4],
      [2, 5],
      [3, 6],
    ]);
    expect(m.addRow(Mat.fromRows([[10, 20, 30]])).toRows()).toEqual([
      [11, 22, 33],
      [14, 25, 36],
    ]);
    expect(m.sumRows().toRows()).toEqual([[5, 7, 9]]);
  });

  it('rejects ragged rows and shape mismatches', () => {
    expect(() => Mat.fromRows([[1, 2], [3]])).toThrow(/ragged/);
    const a = Mat.zeros(2, 2);
    const b = Mat.zeros(3, 1);
    expect(() => a.matmul(b)).toThrow(/matmul/);
  });
});
