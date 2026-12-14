// Temperature / top-k / top-p sampling, same order of operations as
// tiny_transformer/sampling.py: divide by T, mask outside the top k, softmax,
// keep the smallest prefix of the sorted distribution whose mass reaches p.

export interface SamplingOptions {
  temperature: number;
  topK?: number | null; // null / 0 / >= V: off
  topP?: number | null; // null / >= 1: off
}

export function softmax(z: ArrayLike<number>): Float64Array {
  let mx = -Infinity;
  for (let i = 0; i < z.length; i++) if (z[i]! > mx) mx = z[i]!;
  const out = new Float64Array(z.length);
  let s = 0;
  for (let i = 0; i < z.length; i++) {
    const e = Math.exp(z[i]! - mx);
    out[i] = e;
    s += e;
  }
  for (let i = 0; i < z.length; i++) out[i]! /= s;
  return out;
}

export function probsFromLogits(logits: ArrayLike<number>, opts: SamplingOptions): Float64Array {
  const V = logits.length;
  const { temperature } = opts;
  if (!(temperature >= 0)) throw new Error("temperature must be >= 0");
  if (temperature === 0) {
    let best = 0;
    for (let i = 1; i < V; i++) if (logits[i]! > logits[best]!) best = i;
    const out = new Float64Array(V);
    out[best] = 1;
    return out;
  }
  const z = new Float64Array(V);
  for (let i = 0; i < V; i++) z[i] = logits[i]! / temperature;
  const k = opts.topK;
  if (k && k > 0 && k < V) {
    const kth = Float64Array.from(z).sort()[V - k]!; // ties at the k-th value are kept
    for (let i = 0; i < V; i++) if (z[i]! < kth) z[i] = -Infinity;
  }
  let p = softmax(z);
  const topP = opts.topP;
  if (topP != null && topP < 1) {
    if (topP <= 0) throw new Error("top_p must be in (0, 1]");
    // stable sort by descending probability (matches np.argsort(-p, kind="stable"))
    const order = Array.from({ length: V }, (_, i) => i).sort((a, b) => p[b]! - p[a]! || a - b);
    const keep = new Uint8Array(V);
    let before = 0;
    for (const i of order) {
      if (before < topP) keep[i] = 1;
      before += p[i]!;
    }
    let s = 0;
    for (let i = 0; i < V; i++) if (keep[i]) s += p[i]!;
    const out = new Float64Array(V);
    for (let i = 0; i < V; i++) out[i] = keep[i] ? p[i]! / s : 0;
    p = out;
  }
  return p;
}

/** Inverse-CDF draw from a distribution, never landing on a zero-probability entry. */
export function sampleIndex(probs: ArrayLike<number>, u: number): number {
  let total = 0;
  for (let i = 0; i < probs.length; i++) total += probs[i]!;
  const target = u * total;
  let c = 0;
  let last = 0;
  for (let i = 0; i < probs.length; i++) {
    if (probs[i]! > 0) last = i;
    c += probs[i]!;
    if (c > target && probs[i]! > 0) return i;
  }
  return last;
}

/** Small seeded PRNG (mulberry32) so a seed reproduces a sample in the browser. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function entropy(p: ArrayLike<number>): number {
  let h = 0;
  for (let i = 0; i < p.length; i++) if (p[i]! > 0) h -= p[i]! * Math.log(p[i]!);
  return h;
}
