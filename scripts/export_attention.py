"""Export per-layer, per-head attention maps for a few prompts.

    python scripts/export_attention.py checkpoints/day2_shakespeare.npz \
        --json results/day3_attention.json --png-dir docs/attention \
        --stats results/day3_head_stats.json

Writes one compact JSON file (input for the Day 4 browser demo) and, if
matplotlib is installed, one PNG per prompt with a heatmap for every head.
Without matplotlib the PNGs are skipped and the JSON is still written.

JSON layout (format "tiny-transformer-attention/1"):
    {"format", "checkpoint", "n_layer", "n_head", "block_size", "scale",
     "prompts": [{"text", "tokens", "maps"}], "head_stats" (optional)}
maps[layer][head][i] lists the i + 1 weights query i puts on keys 0..i as
integers round(p * scale) (the causal part only; everything above the
diagonal is zero). Divide by scale to get probabilities.
"""

import argparse
import json
from pathlib import Path

from tiny_transformer import load_checkpoint
from tiny_transformer.attention import EXPORT_FORMAT, export_maps

DEFAULT_PROMPTS = [
    "ROMEO:\nWhat light through yonder window breaks?",
    "First Citizen:\nBefore we proceed any further, hear me speak.",
    "To be, or not to be, that is the question:",
]


def build_export(model, tok, prompts, checkpoint="", scale=1000):
    T = model.config.block_size
    out = {"format": EXPORT_FORMAT, "checkpoint": checkpoint, "n_layer": model.config.n_layer,
           "n_head": model.config.n_head, "block_size": T, "scale": scale, "prompts": []}
    for text in prompts:
        unknown = sorted(set(text) - set(tok.chars))
        if unknown:
            raise ValueError(f"prompt has characters outside the vocabulary: {unknown}")
        if len(text) > T:
            raise ValueError(f"prompt longer than block_size {T}: {text!r}")
        _, attn = model.forward(tok.encode(text)[None, :], return_attn=True)
        out["prompts"].append(export_maps(text, [a[0] for a in attn], scale))
    return out


def label(c):
    return {"\n": "\\n", " ": "␣"}.get(c, c)


def save_png(entry, path, n_layer, n_head, scale=1000):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tiny_transformer.attention import expand_map

    toks = [label(c) for c in entry["tokens"]]
    T = len(toks)
    fig, axes = plt.subplots(n_layer, n_head, figsize=(3.2 * n_head, 3.4 * n_layer), squeeze=False)
    for l in range(n_layer):
        for h in range(n_head):
            ax = axes[l][h]
            ax.imshow(expand_map(entry["maps"][l][h], scale), cmap="viridis", vmin=0, vmax=1)
            ax.set_title(f"layer {l} head {h}", fontsize=9)
            ticks = range(T)
            ax.set_xticks(ticks, toks, fontsize=4, rotation=90)
            ax.set_yticks(ticks, toks, fontsize=4)
            ax.set_xlabel("key (attended to)", fontsize=7)
            ax.set_ylabel("query", fontsize=7)
    fig.suptitle(repr(entry["text"]), fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--prompt", action="append", help="repeatable; defaults to three built-in snippets")
    ap.add_argument("--json", default="results/day3_attention.json")
    ap.add_argument("--png-dir", default="docs/attention")
    ap.add_argument("--no-png", action="store_true")
    ap.add_argument("--stats", default=None, help="head-stats JSON from scripts/head_stats.py to embed")
    ap.add_argument("--scale", type=int, default=1000, help="weights stored as round(p * scale)")
    args = ap.parse_args()

    model, tok, _ = load_checkpoint(args.checkpoint)
    data = build_export(model, tok, args.prompt or DEFAULT_PROMPTS, Path(args.checkpoint).as_posix(), args.scale)
    if args.stats:
        data["head_stats"] = json.loads(Path(args.stats).read_text())["heads"]
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(f"wrote {args.json} ({Path(args.json).stat().st_size:,} bytes, {len(data['prompts'])} prompts)")

    if args.no_png:
        return
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("matplotlib not installed: skipping PNG heatmaps (pip install matplotlib)")
        return
    Path(args.png_dir).mkdir(parents=True, exist_ok=True)
    for k, entry in enumerate(data["prompts"]):
        path = Path(args.png_dir) / f"prompt{k}.png"
        save_png(entry, path, data["n_layer"], data["n_head"], data["scale"])
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
