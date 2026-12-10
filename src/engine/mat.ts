/** Row-major dense matrix. Sizes in this project stay small on purpose. */
export class Mat {
  readonly rows: number;
  readonly cols: number;
  readonly data: Float64Array;

  constructor(rows: number, cols: number, data?: Float64Array) {
    if (!Number.isInteger(rows) || !Number.isInteger(cols) || rows < 1 || cols < 1) {
      throw new Error(`invalid shape ${rows}x${cols}`);
    }
    const size = rows * cols;
    if (data && data.length !== size) {
      throw new Error(`data length ${data.length} does not match ${rows}x${cols}`);
    }
    this.rows = rows;
    this.cols = cols;
    this.data = data ?? new Float64Array(size);
  }

  static zeros(rows: number, cols: number): Mat {
    return new Mat(rows, cols);
  }

  static fromRows(rows: number[][]): Mat {
    if (rows.length === 0 || rows[0].length === 0) {
      throw new Error('fromRows needs at least one value');
    }
    const cols = rows[0].length;
    const data = new Float64Array(rows.length * cols);
    for (let r = 0; r < rows.length; r++) {
      if (rows[r].length !== cols) throw new Error('ragged rows');
      for (let c = 0; c < cols; c++) data[r * cols + c] = rows[r][c];
    }
    return new Mat(rows.length, cols, data);
  }

  at(row: number, col: number): number {
    return this.data[row * this.cols + col];
  }

  set(row: number, col: number, value: number): void {
    this.data[row * this.cols + col] = value;
  }

  clone(): Mat {
    return new Mat(this.rows, this.cols, new Float64Array(this.data));
  }

  sameShape(other: Mat): boolean {
    return this.rows === other.rows && this.cols === other.cols;
  }

  assertSame(other: Mat, op: string): void {
    if (!this.sameShape(other)) {
      throw new Error(`${op} shape ${this.rows}x${this.cols} vs ${other.rows}x${other.cols}`);
    }
  }

  map(fn: (value: number, index: number) => number): Mat {
    const data = new Float64Array(this.data.length);
    for (let i = 0; i < this.data.length; i++) data[i] = fn(this.data[i], i);
    return new Mat(this.rows, this.cols, data);
  }

  add(other: Mat): Mat {
    this.assertSame(other, 'add');
    return this.map((value, i) => value + other.data[i]);
  }

  sub(other: Mat): Mat {
    this.assertSame(other, 'sub');
    return this.map((value, i) => value - other.data[i]);
  }

  scale(factor: number): Mat {
    return this.map((value) => value * factor);
  }

  hadamard(other: Mat): Mat {
    this.assertSame(other, 'hadamard');
    return this.map((value, i) => value * other.data[i]);
  }

  /** Add a (1 x cols) row to every row. */
  addRow(row: Mat): Mat {
    if (row.rows !== 1 || row.cols !== this.cols) {
      throw new Error(`addRow expected 1x${this.cols}, got ${row.rows}x${row.cols}`);
    }
    const out = this.clone();
    for (let r = 0; r < this.rows; r++) {
      const offset = r * this.cols;
      for (let c = 0; c < this.cols; c++) out.data[offset + c] += row.data[c];
    }
    return out;
  }

  matmul(other: Mat): Mat {
    if (this.cols !== other.rows) {
      throw new Error(`matmul ${this.rows}x${this.cols} by ${other.rows}x${other.cols}`);
    }
    const out = Mat.zeros(this.rows, other.cols);
    const n = this.cols;
    const cols = other.cols;
    for (let i = 0; i < this.rows; i++) {
      for (let k = 0; k < n; k++) {
        const aik = this.data[i * n + k];
        const bRow = k * cols;
        const oRow = i * cols;
        for (let j = 0; j < cols; j++) {
          out.data[oRow + j] += aik * other.data[bRow + j];
        }
      }
    }
    return out;
  }

  transpose(): Mat {
    const out = Mat.zeros(this.cols, this.rows);
    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        out.data[c * this.rows + r] = this.data[r * this.cols + c];
      }
    }
    return out;
  }

  sumRows(): Mat {
    const out = Mat.zeros(1, this.cols);
    for (let r = 0; r < this.rows; r++) {
      const offset = r * this.cols;
      for (let c = 0; c < this.cols; c++) out.data[c] += this.data[offset + c];
    }
    return out;
  }

  sum(): number {
    let total = 0;
    for (let i = 0; i < this.data.length; i++) total += this.data[i];
    return total;
  }

  maxAbs(): number {
    let max = 0;
    for (let i = 0; i < this.data.length; i++) {
      const value = Math.abs(this.data[i]);
      if (value > max) max = value;
    }
    return max;
  }

  toRows(): number[][] {
    const rows: number[][] = [];
    for (let r = 0; r < this.rows; r++) {
      const row: number[] = [];
      for (let c = 0; c < this.cols; c++) row.push(this.at(r, c));
      rows.push(row);
    }
    return rows;
  }
}
