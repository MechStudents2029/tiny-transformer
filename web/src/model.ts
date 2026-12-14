// Forward pass of the tiny-transformer checkpoint in TypeScript, float64 throughout.
// Mirrors tiny_transformer/model.py + layers.py operation for operation:
//   x = W_tok[idx] + W_pos[0..T-1]
//   per block: x += proj(attn(LN1(x)));  x += mlp(LN2(x))
//   logits = head(LN_f(x))

export interface Config {
  vocab_size: number;
  block_size: number;
  n_layer: number;
  n_head: number;
  n_embd: number;
  pos: string;
}

export interface TensorInfo {
  name: string;
  shape: number[];
  offset: number; // in elements
  size: number;
}

export interface Manifest {
  format: string;
  checkpoint: string;
  weights: string;
  weights_sha256: string;
  dtype: "float16";
  num_params: number;
  config: Config;
  vocab: string;
  val_loss?: number;
  full_val_loss?: number;
  steps?: number;
  tensors: TensorInfo[];
}

export const WEB_FORMAT = "tiny-transformer-web/1";

/** IEEE 754 half -> number (exact: every float16 is representable in float64). */
export function halfToFloat(h: number): number {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x03ff;
  if (e === 0) return s * f * 2 ** -24; // subnormal
  if (e === 0x1f) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * 2 ** (e - 15);
}

export function decodeFloat16(buf: ArrayBuffer | Uint8Array, offset: number, size: number): Float64Array {
  const bytes = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const out = new Float64Array(size);
  for (let i = 0; i < size; i++) out[i] = halfToFloat(view.getUint16(2 * (offset + i), true));
  return out;
}

interface Linear { W: Float64Array; b: Float64Array; nIn: number; nOut: number }
interface LN { gamma: Float64Array; beta: Float64Array }
interface Block { ln1: LN; qkv: Linear; proj: Linear; ln2: LN; fc: Linear; mproj: Linear }

export interface ForwardResult {
  T: number;
  /** (T, V) row-major */
  logits: Float64Array;
  /** per layer, (H, T, T) row-major attention probabilities; only with returnAttn */
  attn?: Float64Array[];
}

const GELU_C = Math.sqrt(2 / Math.PI);
const LN_EPS = 1e-5;

export class TinyTransformer {
  readonly config: Config;
  readonly vocab: string[];
  private readonly stoi: Map<string, number>;
  private readonly tok: Float64Array;
  private readonly pos: Float64Array;
  private readonly blocks: Block[];
  private readonly lnF: LN;
  private readonly head: Linear;

  constructor(manifest: Manifest, weights: ArrayBuffer | Uint8Array) {
    if (manifest.format !== WEB_FORMAT) throw new Error(`unknown weights format ${manifest.format}`);
    if (manifest.config.pos !== "learned") throw new Error("only learned position embeddings are supported");
    this.config = manifest.config;
    this.vocab = Array.from(manifest.vocab);
    this.stoi = new Map(this.vocab.map((c, i) => [c, i]));
    const byName = new Map(manifest.tensors.map((t) => [t.name, t]));
    const get = (name: string, shape: number[]): Float64Array => {
      const t = byName.get(name);
      if (!t) throw new Error(`missing tensor ${name}`);
      if (t.shape.join(",") !== shape.join(",")) throw new Error(`${name}: shape ${t.shape} != ${shape}`);
      return decodeFloat16(weights, t.offset, t.size);
    };
    const { n_embd: C, vocab_size: V, block_size: Tmax } = this.config;
    const lin = (p: string, nIn: number, nOut: number): Linear => ({
      W: get(`${p}.W`, [nIn, nOut]), b: get(`${p}.b`, [nOut]), nIn, nOut,
    });
    const ln = (p: string): LN => ({ gamma: get(`${p}.gamma`, [C]), beta: get(`${p}.beta`, [C]) });
    this.tok = get("tok.W", [V, C]);
    this.pos = get("pos.W", [Tmax, C]);
    this.blocks = [];
    for (let l = 0; l < this.config.n_layer; l++) {
      const p = `blocks.${l}`;
      this.blocks.push({
        ln1: ln(`${p}.ln1`), qkv: lin(`${p}.attn.qkv`, C, 3 * C), proj: lin(`${p}.attn.proj`, C, C),
        ln2: ln(`${p}.ln2`), fc: lin(`${p}.mlp.fc`, C, 4 * C), mproj: lin(`${p}.mlp.proj`, 4 * C, C),
      });
    }
    this.lnF = ln("ln_f");
    this.head = lin("head", C, V);
  }

  encode(text: string): number[] {
    return Array.from(text, (c) => {
      const i = this.stoi.get(c);
      if (i === undefined) throw new Error(`character ${JSON.stringify(c)} is not in the vocabulary`);
      return i;
    });
  }

  decode(ids: number[]): string {
    return ids.map((i) => this.vocab[i] ?? "").join("");
  }

  /** Characters of `text` that the model cannot encode. */
  unknownChars(text: string): string[] {
    return [...new Set(Array.from(text).filter((c) => !this.stoi.has(c)))];
  }

  forward(ids: number[], returnAttn = false): ForwardResult {
    const T = ids.length;
    const { n_embd: C, n_head: H, block_size: Tmax, vocab_size: V } = this.config;
    if (T < 1 || T > Tmax) throw new Error(`sequence length ${T} not in 1..${Tmax}`);
    const D = C / H;
    const scale = 1 / Math.sqrt(D);

    const x = new Float64Array(T * C);
    for (let t = 0; t < T; t++) {
      const id = ids[t]!;
      for (let c = 0; c < C; c++) x[t * C + c] = this.tok[id * C + c]! + this.pos[t * C + c]!;
    }
    const attnOut: Float64Array[] = [];
    const h = new Float64Array(T * C);
    const att = new Float64Array(T * T);
    const merged = new Float64Array(T * C);
    for (const blk of this.blocks) {
      // attention branch
      layerNorm(x, T, C, blk.ln1, h);
      const qkv = linear(h, T, blk.qkv);
      const P = returnAttn ? new Float64Array(H * T * T) : null;
      for (let hd = 0; hd < H; hd++) {
        const qo = hd * D, ko = C + hd * D, vo = 2 * C + hd * D;
        for (let i = 0; i < T; i++) {
          let mx = -Infinity;
          for (let j = 0; j <= i; j++) {
            let s = 0;
            for (let d = 0; d < D; d++) s += qkv[i * 3 * C + qo + d]! * qkv[j * 3 * C + ko + d]!;
            s *= scale;
            att[i * T + j] = s;
            if (s > mx) mx = s;
          }
          let sum = 0;
          for (let j = 0; j <= i; j++) {
            const e = Math.exp(att[i * T + j]! - mx);
            att[i * T + j] = e;
            sum += e;
          }
          for (let j = 0; j <= i; j++) att[i * T + j]! /= sum;
          for (let d = 0; d < D; d++) {
            let o = 0;
            for (let j = 0; j <= i; j++) o += att[i * T + j]! * qkv[j * 3 * C + vo + d]!;
            merged[i * C + hd * D + d] = o;
          }
          if (P) {
            const base = hd * T * T + i * T;
            for (let j = 0; j <= i; j++) P[base + j] = att[i * T + j]!;
          }
        }
      }
      if (P) attnOut.push(P);
      const a = linear(merged, T, blk.proj);
      for (let k = 0; k < T * C; k++) x[k]! += a[k]!;
      // MLP branch
      layerNorm(x, T, C, blk.ln2, h);
      const f = linear(h, T, blk.fc);
      for (let k = 0; k < f.length; k++) {
        const v = f[k]!;
        f[k] = 0.5 * v * (1 + Math.tanh(GELU_C * (v + 0.044715 * v * v * v)));
      }
      const m = linear(f, T, blk.mproj);
      for (let k = 0; k < T * C; k++) x[k]! += m[k]!;
    }
    layerNorm(x, T, C, this.lnF, h);
    const logits = linear(h, T, this.head);
    if (logits.length !== T * V) throw new Error("bad logits shape");
    return returnAttn ? { T, logits, attn: attnOut } : { T, logits };
  }

  /** Logits of the next character after `ids` (cropped to the last block_size tokens). */
  nextLogits(ids: number[]): Float64Array {
    const ctx = ids.slice(-this.config.block_size);
    const { logits, T } = this.forward(ctx);
    const V = this.config.vocab_size;
    return logits.slice((T - 1) * V, T * V);
  }
}

function layerNorm(x: Float64Array, T: number, C: number, p: LN, out: Float64Array): void {
  for (let t = 0; t < T; t++) {
    const o = t * C;
    let mu = 0;
    for (let c = 0; c < C; c++) mu += x[o + c]!;
    mu /= C;
    let v = 0;
    for (let c = 0; c < C; c++) {
      const d = x[o + c]! - mu;
      v += d * d;
    }
    v /= C;
    const rstd = 1 / Math.sqrt(v + LN_EPS);
    for (let c = 0; c < C; c++) out[o + c] = p.gamma[c]! * ((x[o + c]! - mu) * rstd) + p.beta[c]!;
  }
}

function linear(x: Float64Array, T: number, L: Linear): Float64Array {
  const { W, b, nIn, nOut } = L;
  const y = new Float64Array(T * nOut);
  for (let t = 0; t < T; t++) {
    const yo = t * nOut, xo = t * nIn;
    for (let i = 0; i < nIn; i++) {
      const xi = x[xo + i]!;
      const wo = i * nOut;
      for (let j = 0; j < nOut; j++) y[yo + j]! += xi * W[wo + j]!;
    }
    for (let j = 0; j < nOut; j++) y[yo + j]! += b[j]!;
  }
  return y;
}
