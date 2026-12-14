// The TypeScript forward pass and sampler against NumPy reference values exported by
// scripts/export_web.py (same float16 weights, float64 NumPy model).
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { describe, expect, it } from "vitest";
import { TinyTransformer, halfToFloat, type Manifest } from "../src/model";
import { probsFromLogits } from "../src/sampling";

const root = new URL("../", import.meta.url);
const manifest = JSON.parse(readFileSync(new URL("public/model/day2_shakespeare.json", root), "utf8")) as Manifest;
const weights = readFileSync(new URL(`public/model/${manifest.weights}`, root));
const fx = JSON.parse(readFileSync(new URL("test/fixtures/parity.json", root), "utf8")) as {
  prompt: string;
  ids: number[];
  logits: number[][];
  attn: number[][][][];
  logits_float32_last: number[];
  sampling: { temperature: number; top_k: number | null; top_p: number | null; probs: number[] }[];
  greedy: { prompt: string; n: number; text: string }[];
};
const model = new TinyTransformer(manifest, weights);
const V = manifest.config.vocab_size;

describe("weights asset", () => {
  it("matches the manifest", () => {
    expect(weights.byteLength).toBe(2 * manifest.num_params);
    expect(createHash("sha256").update(weights).digest("hex")).toBe(manifest.weights_sha256);
    expect(manifest.num_params).toBe(112577);
    const total = manifest.tensors.reduce((s, t) => s + t.size, 0);
    expect(total).toBe(manifest.num_params);
  });

  it("decodes float16 exactly", () => {
    expect(halfToFloat(0x3c00)).toBe(1);
    expect(halfToFloat(0xc000)).toBe(-2);
    expect(halfToFloat(0x7bff)).toBe(65504);
    expect(halfToFloat(0x0001)).toBe(2 ** -24);
    expect(halfToFloat(0x3555)).toBeCloseTo(0.333251953125, 15);
    expect(halfToFloat(0x7c00)).toBe(Infinity);
  });
});

describe("forward pass vs NumPy", () => {
  it("encodes the prompt like the Python tokenizer", () => {
    expect(model.encode(fx.prompt)).toEqual(fx.ids);
    expect(model.decode(fx.ids)).toBe(fx.prompt);
  });

  const { logits, attn } = model.forward(fx.ids, true);

  it("logits match at every position (max abs diff < 1e-9)", () => {
    let worst = 0;
    fx.logits.forEach((row, t) => row.forEach((v, j) => {
      worst = Math.max(worst, Math.abs(logits[t * V + j]! - v));
    }));
    console.log(`max |logit_ts - logit_numpy| = ${worst.toExponential(2)} over ${fx.logits.length * V} logits`);
    expect(worst).toBeLessThan(1e-9);
  });

  it("attention maps match for every layer and head (max abs diff < 1e-12)", () => {
    const T = fx.ids.length;
    let worst = 0;
    fx.attn.forEach((layer, l) => layer.forEach((head, h) => head.forEach((row, i) => {
      row.forEach((v, j) => { worst = Math.max(worst, Math.abs(attn![l]![h * T * T + i * T + j]! - v)); });
      for (let j = i + 1; j < T; j++) expect(attn![l]![h * T * T + i * T + j]).toBe(0);
    })));
    console.log(`max |attn_ts - attn_numpy| = ${worst.toExponential(2)}`);
    expect(worst).toBeLessThan(1e-12);
  });

  it("is close to the float32 NumPy model the CLI uses", () => {
    const last = model.nextLogits(fx.ids);
    const worst = Math.max(...fx.logits_float32_last.map((v, j) => Math.abs(last[j]! - v)));
    console.log(`max |logit_ts - logit_numpy_float32| (last position) = ${worst.toExponential(2)}`);
    expect(worst).toBeLessThan(1e-3);
  });

  it("returning attention does not change the logits", () => {
    expect(Array.from(model.forward(fx.ids).logits)).toEqual(Array.from(logits));
  });

  it("is causal: appending characters does not change earlier logits", () => {
    const prefix = fx.ids.slice(0, 20);
    const a = model.forward(prefix).logits;
    const b = model.forward(fx.ids).logits.slice(0, 20 * V);
    expect(Array.from(a)).toEqual(Array.from(b));
  });
});

describe("sampling vs NumPy", () => {
  const last = model.nextLogits(fx.ids);
  for (const c of fx.sampling) {
    it(`probs_from_logits(T=${c.temperature}, top_k=${c.top_k}, top_p=${c.top_p})`, () => {
      const p = probsFromLogits(last, { temperature: c.temperature, topK: c.top_k, topP: c.top_p });
      const worst = Math.max(...c.probs.map((v, j) => Math.abs(p[j]! - v)));
      expect(worst).toBeLessThan(1e-9);
      expect(Array.from(p).map((v) => v > 0)).toEqual(c.probs.map((v) => v > 0)); // same support
    });
  }

  for (const g of fx.greedy) {
    it(`greedy continuation of ${JSON.stringify(g.prompt.slice(0, 12))} matches generate(temperature=0)`, () => {
      const ids = model.encode(g.prompt);
      for (let i = 0; i < g.n; i++) {
        const p = probsFromLogits(model.nextLogits(ids), { temperature: 0 });
        ids.push(p.indexOf(1));
      }
      expect(model.decode(ids)).toBe(g.text);
    });
  }
});
