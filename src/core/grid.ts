/**
 * Triangle indices for a grid of `rows` rings of `columns` vertices each (vertex j * columns + i),
 * two triangles per cell, counter-clockwise seen from +y when rings run outward and columns turn
 * clockwise from above. With `wrap`, the last column joins back to the first (a full circle).
 */
export function gridIndex(columns: number, rows: number, wrap: boolean): Uint32Array {
  const across = wrap ? columns : columns - 1;
  const index = new Uint32Array(across * (rows - 1) * 6);
  let k = 0;
  for (let j = 0; j < rows - 1; j++) {
    for (let i = 0; i < across; i++) {
      const a = j * columns + i;
      const b = j * columns + ((i + 1) % columns);
      const c = a + columns;
      const d = b + columns;
      index[k++] = a;
      index[k++] = b;
      index[k++] = c;
      index[k++] = b;
      index[k++] = d;
      index[k++] = c;
    }
  }
  return index;
}
