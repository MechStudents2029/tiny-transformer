"""Measure per-head attention statistics on the Tiny Shakespeare validation split.

    python scripts/head_stats.py checkpoints/day2_shakespeare.npz --json results/day3_head_stats.json

Runs the model over every non-overlapping block_size window of the validation
split (the same windows as scripts/evaluate.py), collects the attention
probabilities of every layer and head, and averages the statistics defined in
tiny_transformer/attention.py over all windows and query rows i >= 1.
"""

import argparse
import json
import platform
import time

import numpy as np

from tiny_transformer import download_shakespeare, load_checkpoint, train_val_split
from tiny_transformer.attention import average_stats, describe_head, head_stats, offset_profile
from tiny_transformer.data import DEFAULT_DATA_DIR

COLUMNS = [("entropy", "entropy (nats)"), ("entropy_norm", "entropy / ln(i+1)"),
           ("distance", "mean look-back"), ("max_weight", "max weight"), ("self", "self"),
           ("prev", "prev char"), ("first", "first pos"), ("same_char", "same char"),
           ("whitespace", "whitespace"), ("after_whitespace", "word start")]


def table(stats):
    head = "| head | " + " | ".join(name for _, name in COLUMNS) + " | label |"
    sep = "|" + "---|" * (len(COLUMNS) + 2)
    lines = [head, sep]
    for l, layer in enumerate(stats):
        for h, s in enumerate(layer):
            cells = [f"{s[k]:.3f}" if k != "distance" else f"{s[k]:.2f}" for k, _ in COLUMNS]
            lines.append(f"| L{l}H{h} | " + " | ".join(cells) + " | " + "; ".join(describe_head(s)) + " |")
    s = stats[0][0]
    base = ["–", "1.000", f"{s['distance_uniform']:.2f}", "–"] + [
        f"{s[k + '_uniform']:.3f}" for k in ("self", "prev", "first", "same_char", "whitespace", "after_whitespace")]
    lines.append("| uniform | " + " | ".join(base) + " | (reference) |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-offset", type=int, default=8, help="offset profile up to d characters back")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    t0 = time.time()
    model, tok, meta = load_checkpoint(args.checkpoint)
    text = download_shakespeare(args.data_dir).read_text(encoding="utf-8")
    _, val = train_val_split(tok.encode(text), 0.1)
    T = model.config.block_size
    n = len(val) // T
    windows = val[: n * T].reshape(n, T)
    parts = []
    L, H, D = model.config.n_layer, model.config.n_head, args.max_offset
    offsets = np.zeros((L, H, D + 1))
    for b in range(0, n, args.batch_size):
        x = windows[b:b + args.batch_size]
        _, attn = model.forward(x, return_attn=True)
        parts.append((len(x), head_stats(attn, x, tok.chars)))
        offsets += np.stack([offset_profile(P, D) for P in attn]) * len(x)
    stats = average_stats(parts)
    offsets /= n
    for l in range(L):
        for h in range(H):
            stats[l][h]["offsets"] = [float(v) for v in offsets[l, h]]
    elapsed = time.time() - t0

    print(f"{args.checkpoint}: {n} validation windows x {T} chars "
          f"({n * (T - 1):,} query rows averaged), {elapsed:.1f} s\n")
    print(table(stats))
    T1 = np.arange(1, T + 1)
    uni = [float((1 / T1[max(d, 1):]).mean()) for d in range(D + 1)]
    print(f"\nmean weight on the key d characters back (d = 0 is the current character)\n")
    print("| head | " + " | ".join(f"d={d}" for d in range(D + 1)) + " |")
    print("|" + "---|" * (D + 2))
    for l in range(L):
        for h in range(H):
            print(f"| L{l}H{h} | " + " | ".join(f"{v:.3f}" for v in offsets[l, h]) + " |")
    print("| uniform | " + " | ".join(f"{v:.3f}" for v in uni) + " |")
    if args.json:
        out = {
            "checkpoint": args.checkpoint, "windows": n, "block_size": T,
            "query_rows": n * (T - 1), "seconds": round(elapsed, 2),
            "python": platform.python_version(), "numpy": np.__version__,
            "heads": [[{"layer": l, "head": h,
                        **{k: (round(v, 5) if k != "offsets" else [round(x, 5) for x in v]) for k, v in s.items()},
                        "labels": describe_head(s)} for h, s in enumerate(layer)]
                      for l, layer in enumerate(stats)],
        }
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
