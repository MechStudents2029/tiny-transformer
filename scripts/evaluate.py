"""Evaluate a checkpoint on the full Tiny Shakespeare validation split.

    python scripts/evaluate.py checkpoints/day2_shakespeare.npz
"""

import argparse

from tiny_transformer import download_shakespeare, load_checkpoint, train_val_split
from tiny_transformer.data import DEFAULT_DATA_DIR
from tiny_transformer.evaluate import full_split_loss


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    args = ap.parse_args()
    model, tok, meta = load_checkpoint(args.checkpoint)
    text = download_shakespeare(args.data_dir).read_text(encoding="utf-8")
    _, val_ids = train_val_split(tok.encode(text), 0.1)
    loss = full_split_loss(model, val_ids, model.config.block_size)
    print(f"{args.checkpoint}: {model.num_params():,} params, full val loss {loss:.4f} nats/char "
          f"(saved at training time: {meta.get('full_val_loss', float('nan')):.4f})")


if __name__ == "__main__":
    main()
