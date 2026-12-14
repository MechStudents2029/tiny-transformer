import "./style.css";
import { TinyTransformer, type Manifest } from "./model";
import { entropy, mulberry32, probsFromLogits, sampleIndex, type SamplingOptions } from "./sampling";
import { css, drawHeatmap, rowAt, type AttnMap } from "./heatmap";

interface Day3Prompt { text: string; tokens: string[]; maps: number[][][][] }
interface Day3 {
  format: string;
  scale: number;
  n_layer: number;
  n_head: number;
  prompts: Day3Prompt[];
  head_stats?: { labels: string[] }[][];
}

/** One text whose attention we can show: per layer, (H, T, T) maps. */
interface AttnSource { name: string; chars: string[]; maps: Float64Array[]; origin: string }

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const el = {
  prompt: $<HTMLTextAreaElement>("prompt"), warn: $("prompt-warn"),
  temp: $<HTMLInputElement>("temp"), topk: $<HTMLInputElement>("topk"), topp: $<HTMLInputElement>("topp"),
  len: $<HTMLInputElement>("len"), seed: $<HTMLInputElement>("seed"),
  go: $<HTMLButtonElement>("go"), stop: $<HTMLButtonElement>("stop"), stats: $("stats"),
  output: $("output"), next: $("next"),
  source: $<HTMLSelectElement>("source"), heads: $("heads"), headLabel: $("head-label"),
  heatmap: $<HTMLCanvasElement>("heatmap"), tokens: $("tokens"), rowInfo: $("row-info"),
};

const show = (c: string) => (c === "\n" ? "↵" : c === " " ? "␣" : c);

let model: TinyTransformer;
let day3: Day3 | null = null;
let sources: AttnSource[] = [];
let state = { source: 0, layer: 0, head: 2, row: null as number | null, sqrt: false };
let stopRequested = false;

function readOpts(): SamplingOptions {
  const k = Number(el.topk.value), p = Number(el.topp.value);
  return { temperature: Number(el.temp.value), topK: k > 0 ? k : null, topP: p < 1 ? p : null };
}

function syncOutputs(): void {
  const o = readOpts();
  $("temp-out").textContent = o.temperature.toFixed(2) + (o.temperature === 0 ? " (greedy)" : "");
  $("topk-out").textContent = o.topK ? String(o.topK) : "off";
  $("topp-out").textContent = o.topP ? o.topP.toFixed(2) : "off";
  $("len-out").textContent = el.len.value;
}

function checkPrompt(): boolean {
  const bad = model ? model.unknownChars(el.prompt.value) : [];
  el.warn.hidden = bad.length === 0 && el.prompt.value.length > 0;
  if (el.prompt.value.length === 0) el.warn.textContent = "Type a prompt (at least one character).";
  else if (bad.length) el.warn.textContent =
    `Not in the 65-character vocabulary: ${bad.map((c) => JSON.stringify(c)).join(" ")}. ` +
    "The model knows A–Z, a–z, space, newline and  ! $ & ' , - . 3 : ; ?";
  if (model) el.go.disabled = !el.warn.hidden;
  return el.warn.hidden;
}

/** Attention of the live model over the last block_size characters of `text`. */
function liveSource(text: string, name: string): AttnSource {
  const chars = Array.from(text).slice(-model.config.block_size);
  const { attn } = model.forward(model.encode(chars.join("")), true);
  return { name, chars, maps: attn!, origin: "computed live in TypeScript" };
}

function day3Sources(d: Day3): AttnSource[] {
  return d.prompts.map((p, k) => {
    const T = p.tokens.length;
    const maps = p.maps.map((layer) => {
      const out = new Float64Array(d.n_head * T * T);
      layer.forEach((rows, h) => rows.forEach((row, i) => row.forEach((w, j) => {
        out[h * T * T + i * T + j] = w / d.scale;
      })));
      return out;
    });
    const first = p.text.split("\n")[0]!;
    return { name: `Day 3 prompt ${k + 1}: ${first}${p.text.includes("\n") ? " ↵ …" : ""}`, chars: p.tokens, maps,
      origin: "precomputed by NumPy (results/day3_attention.json)" };
  });
}

function headMap(src: AttnSource, l: number, h: number): AttnMap {
  const T = src.chars.length;
  return src.maps[l]!.subarray(h * T * T, (h + 1) * T * T);
}

function renderSourceSelect(): void {
  el.source.innerHTML = "";
  sources.forEach((s, k) => {
    const o = document.createElement("option");
    o.value = String(k);
    o.textContent = s.name;
    el.source.append(o);
  });
  el.source.value = String(state.source);
}

function renderHeads(): void {
  const src = sources[state.source]!;
  const T = src.chars.length;
  el.heads.innerHTML = "";
  for (let l = 0; l < model.config.n_layer; l++) {
    for (let h = 0; h < model.config.n_head; h++) {
      const b = document.createElement("button");
      b.className = "head" + (l === state.layer && h === state.head ? " active" : "");
      b.title = `layer ${l}, head ${h}` + (day3?.head_stats ? ` · ${day3.head_stats[l]![h]!.labels.join(", ")}` : "");
      const c = document.createElement("canvas");
      c.width = c.height = 64;
      drawHeatmap(c, headMap(src, l, h), T, { sqrt: true });
      const s = document.createElement("span");
      s.textContent = `L${l}H${h}`;
      b.append(c, s);
      b.onclick = () => { state.layer = l; state.head = h; renderAttention(); };
      el.heads.append(b);
    }
  }
}

function renderAttention(): void {
  const src = sources[state.source];
  if (!src) return;
  const T = src.chars.length;
  if (state.row == null || state.row >= T) state.row = T - 1;
  renderHeads();
  const map = headMap(src, state.layer, state.head);
  drawHeatmap(el.heatmap, map, T, { sqrt: state.sqrt, selectedRow: state.row, labels: src.chars.map(show) });
  const stats = day3?.head_stats?.[state.layer]?.[state.head];
  el.headLabel.innerHTML = `<b>Layer ${state.layer}, head ${state.head}</b> · ${T} characters, ${src.origin}` +
    (stats ? ` · measured over 1,742 validation windows: <i>${stats.labels.join(", ")}</i>` : "");

  const i = state.row!;
  el.tokens.innerHTML = "";
  src.chars.forEach((c, j) => {
    const s = document.createElement("span");
    const w = j <= i ? map[i * T + j]! : 0;
    s.textContent = c === "\n" ? "↵" : c;
    s.className = "tok" + (j === i ? " query" : "") + (c === "\n" ? " nl" : "") + (j > i ? " future" : "");
    if (j <= i && j !== i) s.style.background = css(Math.sqrt(w), 0.95);
    if (j === i) s.style.boxShadow = `inset 0 -3px 0 ${css(Math.sqrt(w))}`;
    s.title = `position ${j}: weight ${w.toFixed(3)}`;
    s.onclick = () => { state.row = j; renderAttention(); };
    el.tokens.append(s);
    if (c === "\n") el.tokens.append(document.createElement("br"));
  });
  const top = Array.from({ length: i + 1 }, (_, j) => [j, map[i * T + j]!] as const)
    .sort((a, b) => b[1] - a[1]).slice(0, 5);
  el.rowInfo.innerHTML = `<div class="muted">Query ${i} <code>${show(src.chars[i]!)}</code> puts its weight on:</div>` +
    top.map(([j, w]) => `<div class="bar"><code>${j} ${show(src.chars[j]!)}</code>` +
      `<span style="width:${(w * 100).toFixed(1)}%;background:${css(Math.sqrt(w))}"></span>` +
      `<em>${w.toFixed(3)}${j === i ? " (itself)" : j === i - 1 ? " (prev)" : ` (${i - j} back)`}</em></div>`).join("");
}

function renderNext(logits: Float64Array, opts: SamplingOptions): void {
  const p = probsFromLogits(logits, opts);
  const full = probsFromLogits(logits, { temperature: 1 });
  const top = Array.from(p, (v, k) => [k, v] as const).filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1]).slice(0, 8);
  el.next.innerHTML = `<div class="muted">Next character after this text (sampling distribution, ` +
    `entropy ${entropy(p).toFixed(2)} nats; model at T = 1: ${entropy(full).toFixed(2)} nats):</div>` +
    top.map(([k, v]) => `<div class="bar"><code>${show(model.vocab[k]!)}</code>` +
      `<span style="width:${(v * 100).toFixed(1)}%"></span><em>${v.toFixed(3)}</em></div>`).join("");
}

async function generate(): Promise<void> {
  if (!checkPrompt()) return;
  const opts = readOpts();
  const n = Number(el.len.value);
  const rng = mulberry32(Number(el.seed.value) || 0);
  const prompt = el.prompt.value;
  const ids = model.encode(prompt);
  el.output.innerHTML = "";
  const pSpan = document.createElement("span");
  pSpan.className = "prompt-text";
  pSpan.textContent = prompt;
  const gSpan = document.createElement("span");
  el.output.append(pSpan, gSpan);
  el.go.disabled = true;
  el.stop.disabled = false;
  stopRequested = false;
  document.body.dataset.generating = "1";
  let generated = "";
  let computeMs = 0;
  const t0 = performance.now();
  let lastLogits = model.nextLogits(ids);
  while (generated.length < n && !stopRequested) {
    const frameEnd = performance.now() + 14;
    while (generated.length < n && performance.now() < frameEnd) {
      const s = performance.now();
      const next = sampleIndex(probsFromLogits(lastLogits, opts), rng());
      ids.push(next);
      generated += model.vocab[next];
      lastLogits = model.nextLogits(ids);
      computeMs += performance.now() - s;
    }
    gSpan.textContent = generated;
    el.stats.textContent = `${generated.length} / ${n} characters`;
    await new Promise((r) => requestAnimationFrame(() => r(null)));
  }
  const wall = (performance.now() - t0) / 1000;
  const msPerChar = computeMs / Math.max(1, generated.length);
  el.stats.textContent = `${generated.length} characters in ${wall.toFixed(2)} s · ` +
    `${msPerChar.toFixed(2)} ms per character of compute (${Math.round(1000 / msPerChar)} chars/s), ` +
    `one full forward pass over up to 64 characters per step`;
  document.body.dataset.msPerChar = msPerChar.toFixed(3);
  document.body.dataset.generated = String(generated.length);
  delete document.body.dataset.generating;
  el.go.disabled = false;
  el.stop.disabled = true;
  renderNext(lastLogits, opts);
  sources[0] = liveSource(prompt + generated, "Generated text (last 64 characters, live)");
  state.source = 0;
  state.row = null;
  renderSourceSelect();
  renderAttention();
}

async function main(): Promise<void> {
  const base = import.meta.env.BASE_URL;
  const manifest = (await (await fetch(`${base}model/day2_shakespeare.json`)).json()) as Manifest;
  const [weights, d3] = await Promise.all([
    fetch(`${base}model/${manifest.weights}`).then((r) => r.arrayBuffer()),
    fetch(`${base}day3_attention.json`).then((r) => (r.ok ? r.json() : null)).catch(() => null),
  ]);
  model = new TinyTransformer(manifest, weights);
  day3 = d3 && (d3 as Day3).format === "tiny-transformer-attention/1" ? (d3 as Day3) : null;
  $("nparams").textContent = manifest.num_params.toLocaleString("en-US");
  $("wsize").textContent = `${Math.round(weights.byteLength / 1000)} KB`;
  if (manifest.val_loss) $("valloss").textContent = manifest.val_loss.toFixed(4);

  sources = [liveSource(el.prompt.value || "ROMEO:", "Prompt (live)"), ...(day3 ? day3Sources(day3) : [])];
  renderSourceSelect();
  renderAttention();

  el.go.textContent = "Generate";
  checkPrompt();
  syncOutputs();
  for (const i of [el.temp, el.topk, el.topp, el.len]) i.addEventListener("input", syncOutputs);
  el.prompt.addEventListener("input", checkPrompt);
  el.go.onclick = () => void generate();
  el.stop.onclick = () => { stopRequested = true; };
  el.source.onchange = () => { state.source = Number(el.source.value); state.row = null; renderAttention(); };
  el.heatmap.onclick = (ev) => {
    const T = sources[state.source]!.chars.length;
    const r = rowAt(el.heatmap, ev, T, true);
    if (r != null) { state.row = r; renderAttention(); }
  };
  const sq = document.createElement("label");
  sq.className = "sqrt";
  sq.innerHTML = `<input type="checkbox" id="sqrt" /> color ∝ √weight (shows small weights)`;
  el.heatmap.parentElement!.append(sq);
  (sq.querySelector("input") as HTMLInputElement).onchange = (e) => {
    state.sqrt = (e.target as HTMLInputElement).checked;
    renderAttention();
  };
  document.body.dataset.ready = "1";
}

main().catch((err) => {
  el.go.textContent = "Failed to load";
  el.stats.textContent = String(err);
  document.body.dataset.error = String(err);
});
