import { describe, expect, it } from "vitest";
import { entropy, mulberry32, probsFromLogits, sampleIndex, softmax } from "../src/sampling";

const logits = [2.0, 1.0, 0.5, 0.5, -1.0, -3.0];

describe("sampling", () => {
  it("rows sum to 1 for every setting", () => {
    for (const temperature of [0.3, 1, 2]) for (const topK of [null, 1, 3]) for (const topP of [null, 0.5, 0.9]) {
      const p = probsFromLogits(logits, { temperature, topK, topP });
      expect(p.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 12);
    }
  });

  it("top-k keeps exactly k tokens (ties at the k-th value are kept)", () => {
    expect(probsFromLogits(logits, { temperature: 1, topK: 2 }).filter((v) => v > 0).length).toBe(2);
    expect(probsFromLogits(logits, { temperature: 1, topK: 3 }).filter((v) => v > 0).length).toBe(4);
  });

  it("top-p keeps the smallest prefix reaching p and always the argmax", () => {
    const full = softmax(logits);
    const p = probsFromLogits(logits, { temperature: 1, topP: 0.6 });
    const kept = Array.from(p).map((v) => v > 0);
    expect(full[0]! + full[1]!).toBeGreaterThan(0.6);
    expect(full[0]!).toBeLessThan(0.6);
    expect(kept).toEqual([true, true, false, false, false, false]);
    expect(probsFromLogits(logits, { temperature: 1, topP: 1e-9 })[0]).toBe(1);
  });

  it("temperature lowers entropy monotonically and T = 0 is argmax", () => {
    const hs = [0.25, 0.5, 1, 2, 4].map((t) => entropy(probsFromLogits(logits, { temperature: t })));
    for (let i = 1; i < hs.length; i++) expect(hs[i]!).toBeGreaterThan(hs[i - 1]!);
    expect(Array.from(probsFromLogits(logits, { temperature: 0 }))).toEqual([1, 0, 0, 0, 0, 0]);
  });

  it("inverse-CDF sampling never draws a zero-probability token and matches frequencies", () => {
    const p = [0.5, 0, 0.3, 0.2, 0];
    const rng = mulberry32(1);
    const counts = [0, 0, 0, 0, 0];
    const n = 20000;
    for (let i = 0; i < n; i++) counts[sampleIndex(p, rng())]!++;
    expect(counts[1]).toBe(0);
    expect(counts[4]).toBe(0);
    p.forEach((v, i) => expect(Math.abs(counts[i]! / n - v)).toBeLessThan(0.015));
    expect(sampleIndex(p, 0.999999999)).toBe(3);
  });

  it("the PRNG is deterministic per seed", () => {
    const a = mulberry32(42), b = mulberry32(42);
    for (let i = 0; i < 5; i++) expect(a()).toBe(b());
  });
});
