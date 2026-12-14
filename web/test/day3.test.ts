// The precomputed Day 3 maps the demo can show (public/day3_attention.json, written by
// NumPy) agree with the attention the TypeScript forward pass computes live for the
// same prompts, so switching between "precomputed" and "live" in the demo is consistent.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { TinyTransformer, type Manifest } from "../src/model";

const root = new URL("../", import.meta.url);
const manifest = JSON.parse(readFileSync(new URL("public/model/day2_shakespeare.json", root), "utf8")) as Manifest;
const model = new TinyTransformer(manifest, readFileSync(new URL(`public/model/${manifest.weights}`, root)));
const day3 = JSON.parse(readFileSync(new URL("public/day3_attention.json", root), "utf8")) as {
  format: string; scale: number; n_layer: number; n_head: number;
  prompts: { text: string; tokens: string[]; maps: number[][][][] }[];
  head_stats: { labels: string[] }[][];
};

describe("Day 3 attention file vs the live TypeScript model", () => {
  it("has the layout the demo decodes", () => {
    expect(day3.format).toBe("tiny-transformer-attention/1");
    expect([day3.n_layer, day3.n_head]).toEqual([manifest.config.n_layer, manifest.config.n_head]);
    expect(day3.head_stats[0]![2]!.labels).toEqual(["previous character (0.89)"]);
  });

  for (const p of day3.prompts) {
    it(`stored maps are within rounding of live attention: ${JSON.stringify(p.text.slice(0, 20))}`, () => {
      expect(Array.from(p.text)).toEqual(p.tokens);
      const T = p.tokens.length;
      const { attn } = model.forward(model.encode(p.text), true);
      let worst = 0;
      for (let l = 0; l < day3.n_layer; l++) {
        for (let h = 0; h < day3.n_head; h++) {
          const rows = p.maps[l]![h]!;
          expect(rows.length).toBe(T);
          rows.forEach((row, i) => {
            expect(row.length).toBe(i + 1);
            row.forEach((w, j) => {
              worst = Math.max(worst, Math.abs(w / day3.scale - attn![l]![h * T * T + i * T + j]!));
            });
          });
        }
      }
      // stored as round(p * scale) from the float32 model: 0.5 / scale rounding + float32 noise
      expect(worst).toBeLessThanOrEqual(0.5 / day3.scale + 1e-5);
    });
  }
});
