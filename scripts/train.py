"""Train the tiny transformer on Tiny Shakespeare (char level) on CPU.

Prints the initial loss next to ln(vocab), unigram/bigram baselines, train/val
loss during training and generated samples; optionally writes everything to JSON
and the final weights + vocabulary to a .npz checkpoint (see scripts/generate.py).

Learning rate: linear warmup for --warmup steps, then cosine decay to
--min-lr-ratio * --lr at the last step (see docs/sampling-and-schedules.md).
"""

import argparse
import json
import math
import os
import platform
import time

import numpy as np

from tiny_transformer import (
    Adam, CharTokenizer, Config, TinyTransformer, bigram_loss, clip_grad_norm,
    download_shakespeare, get_batch, train_val_split, unigram_loss,
)
from tiny_transformer.checkpoint import save_checkpoint
from tiny_transformer.evaluate import full_split_loss
from tiny_transformer.data import DEFAULT_DATA_DIR
from tiny_transformer.schedule import cosine_lr


def estimate_loss(model, ids, batch_size, block_size, n_batches, seed):
    """Mean loss over a fixed set of random windows (same windows every call)."""
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(n_batches):
        x, y = get_batch(ids, batch_size, block_size, rng)
        losses.append(model.loss(x, y)[0])
    return float(np.mean(losses))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--n-layer", type=int, default=2)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--n-embd", type=int, default=64)
    ap.add_argument("--pos", default="learned", choices=["learned", "sinusoidal"])
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sample-len", type=int, default=300)
    ap.add_argument("--prompt", default="ROMEO:")
    ap.add_argument("--temperatures", default="1.0",
                    help="comma-separated temperatures for the final samples, e.g. 0,0.5,0.8,1.0")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--json", help="write config, history and samples here")
    ap.add_argument("--checkpoint", help="write final weights + vocab to this .npz")
    ap.add_argument("--ckpt-dtype", default="float16", choices=["float16", "float32"],
                    help="storage dtype for checkpoint parameters")
    args = ap.parse_args()

    text = download_shakespeare(args.data_dir).read_text(encoding="utf-8")
    tok = CharTokenizer(text)
    ids = tok.encode(text)
    train_ids, val_ids = train_val_split(ids, 0.1)
    V = tok.vocab_size
    print(f"data: {len(ids):,} chars, vocab {V}, train {len(train_ids):,} / val {len(val_ids):,}")

    base = {
        "uniform (ln V)": math.log(V),
        "unigram": unigram_loss(train_ids, val_ids, V),
        "bigram": bigram_loss(train_ids, val_ids, V),
    }
    for k, v in base.items():
        print(f"baseline val loss, {k}: {v:.4f}")

    cfg = Config(vocab_size=V, block_size=args.block_size, n_layer=args.n_layer, n_head=args.n_head,
                 n_embd=args.n_embd, pos=args.pos, seed=args.seed, dtype=args.dtype)
    model = TinyTransformer(cfg)
    params = list(model.named_parameters())
    opt = Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    print(f"model: {model.num_params():,} params, {cfg}")

    ev = lambda split_ids, seed: estimate_loss(model, split_ids, args.batch_size, args.block_size,
                                               args.eval_batches, seed)
    history = [{"step": 0, "train": ev(train_ids, 1), "val": ev(val_ids, 2), "time_s": 0.0}]
    print(f"step 0: train {history[0]['train']:.4f}  val {history[0]['val']:.4f}  (ln V = {math.log(V):.4f})")

    rng = np.random.default_rng(args.seed)
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        opt.lr = cosine_lr(step - 1, args.steps, args.lr, args.warmup, args.min_lr_ratio)
        x, y = get_batch(train_ids, args.batch_size, args.block_size, rng)
        loss, dlogits = model.loss(x, y)
        model.backward(dlogits)
        if args.clip:
            clip_grad_norm(params, args.clip)
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            h = {"step": step, "lr": opt.lr, "batch_loss": loss, "train": ev(train_ids, 1), "val": ev(val_ids, 2),
                 "time_s": time.perf_counter() - t0}
            history.append(h)
            print(f"step {step}: batch {loss:.4f}  train {h['train']:.4f}  val {h['val']:.4f}  "
                  f"lr {opt.lr:.2e}  {h['time_s']:.1f}s")
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    full_val = full_split_loss(model, val_ids, args.block_size)
    print(f"full validation split loss: {full_val:.4f} ({time.perf_counter() - t1:.1f}s)")

    samples = []
    for temp in [float(t) for t in args.temperatures.split(",")]:
        sample_ids = model.generate(tok.encode(args.prompt), args.sample_len,
                                    np.random.default_rng(args.seed), temperature=temp,
                                    top_k=args.top_k, top_p=args.top_p)
        text_out = tok.decode(sample_ids[0])
        samples.append({"temperature": temp, "top_k": args.top_k, "top_p": args.top_p,
                        "seed": args.seed, "text": text_out})
        print(f"\n--- sample (temperature {temp}, top_k {args.top_k}, top_p {args.top_p}, "
              f"seed {args.seed}) ---\n{text_out}\n---")
    print(f"train time {train_time:.1f}s ({1000 * train_time / args.steps:.1f} ms/step incl. evals)")

    if args.checkpoint:
        save_checkpoint(args.checkpoint, model, tok, param_dtype=args.ckpt_dtype,
                        extra={"steps": args.steps, "val_loss": history[-1]["val"],
                               "full_val_loss": full_val})
        print(f"checkpoint: {args.checkpoint} ({os.path.getsize(args.checkpoint):,} bytes, {args.ckpt_dtype})")

    if args.json:
        with open(args.json, "w") as f:
            json.dump({"args": vars(args), "config": model.config_dict(), "params": model.num_params(),
                       "baselines": base, "history": history, "train_time_s": train_time,
                       "full_val_loss": full_val, "samples": samples,
                       "sample": samples[0]["text"], "python": platform.python_version(),
                       "numpy": np.__version__, "cpu_count": os.cpu_count()}, f, indent=2)


if __name__ == "__main__":
    main()
