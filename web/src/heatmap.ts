// Canvas heatmaps for causal attention maps (T x T, zero above the diagonal).

/** Dense causal map: rows[i][j] for j <= i. */
export type AttnMap = Float64Array; // (T, T) row-major

// dark blue -> violet -> amber -> near white
const STOPS: [number, number, number, number][] = [
  [0, 17, 19, 26], [0.25, 52, 42, 110], [0.5, 150, 60, 130], [0.75, 236, 128, 70], [1, 255, 236, 180],
];

export function colormap(v: number): [number, number, number] {
  const x = Math.min(1, Math.max(0, v));
  for (let s = 1; s < STOPS.length; s++) {
    const [p1, r1, g1, b1] = STOPS[s]!;
    const [p0, r0, g0, b0] = STOPS[s - 1]!;
    if (x <= p1) {
      const t = (x - p0) / (p1 - p0);
      return [r0 + t * (r1 - r0), g0 + t * (g1 - g0), b0 + t * (b1 - b0)].map(Math.round) as [number, number, number];
    }
  }
  return [255, 236, 180];
}

export function css(v: number, alpha = 1): string {
  const [r, g, b] = colormap(v);
  return `rgba(${r},${g},${b},${alpha})`;
}

export interface DrawOptions {
  sqrt: boolean;
  selectedRow?: number | null;
  labels?: string[]; // one per position, drawn along the axes when there is room
}

export function drawHeatmap(canvas: HTMLCanvasElement, map: AttnMap, T: number, opts: DrawOptions): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const size = canvas.width;
  const pad = opts.labels ? 18 : 0;
  const cell = (size - pad) / T;
  ctx.fillStyle = "#0b0c10";
  ctx.fillRect(0, 0, size, size);
  for (let i = 0; i < T; i++) {
    for (let j = 0; j <= i; j++) {
      const w = map[i * T + j]!;
      ctx.fillStyle = css(opts.sqrt ? Math.sqrt(w) : w);
      ctx.fillRect(pad + j * cell, pad + i * cell, Math.ceil(cell), Math.ceil(cell));
    }
  }
  if (opts.labels && cell >= 7) {
    ctx.fillStyle = "#9aa3b2";
    ctx.font = `${Math.min(12, cell)}px ui-monospace, monospace`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    opts.labels.forEach((c, k) => {
      ctx.fillText(c, pad + (k + 0.5) * cell, pad / 2);
      ctx.fillText(c, pad / 2, pad + (k + 0.5) * cell);
    });
  }
  if (opts.selectedRow != null && opts.selectedRow < T) {
    ctx.strokeStyle = "#7dd3fc";
    ctx.lineWidth = 2;
    ctx.strokeRect(pad + 1, pad + opts.selectedRow * cell, size - pad - 2, cell);
  }
}

/** Row index under a mouse event, or null. */
export function rowAt(canvas: HTMLCanvasElement, ev: MouseEvent, T: number, labelled: boolean): number | null {
  const r = canvas.getBoundingClientRect();
  const pad = labelled ? 18 : 0;
  const y = ((ev.clientY - r.top) / r.height) * canvas.height - pad;
  const i = Math.floor(y / ((canvas.height - pad) / T));
  return i >= 0 && i < T ? i : null;
}
