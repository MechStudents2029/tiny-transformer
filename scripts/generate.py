"""Generate text from a saved checkpoint.

    python scripts/generate.py checkpoints/day2_shakespeare.npz --prompt "ROMEO:" \
        --temperature 0.8 --top-k 20 --n 300 --seed 0

--temperature 0 is greedy decoding. --show-entropy prints the mean entropy (nats)
of the sampling distribution at each step, before and after truncation.
"""

import argparse

import numpy as np

from tiny_transformer import entropy, load_checkpoint, probs_from_logits, sample


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--prompt", default="ROMEO:")
    ap.add_argument("--n", type=int, default=300, help="characters to generate")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show-entropy", action="store_true")
    args = ap.parse_args()

    model, tok, meta = load_checkpoint(args.checkpoint)
    unknown = sorted(set(args.prompt) - set(tok.chars))
    if unknown:
        raise SystemExit(f"prompt has characters outside the vocabulary: {unknown}")
    rng = np.random.default_rng(args.seed)
    idx = tok.encode(args.prompt)[None, :]
    H_full, H_used = [], []
    for _ in range(args.n):
        logits = model.forward(idx[:, -model.config.block_size:])[:, -1, :]
        if args.show_entropy:
            H_full.append(float(entropy(probs_from_logits(logits))[0]))
            H_used.append(float(entropy(probs_from_logits(logits, args.temperature, args.top_k, args.top_p))[0]))
        nxt = sample(logits, rng, args.temperature, args.top_k, args.top_p)
        idx = np.concatenate([idx, nxt[:, None]], axis=1)
    print(tok.decode(idx[0]))
    if args.show_entropy:
        print(f"\nmean entropy per char: model {np.mean(H_full):.3f} nats, "
              f"sampled distribution {np.mean(H_used):.3f} nats "
              f"(T={args.temperature}, top_k={args.top_k}, top_p={args.top_p})")


if __name__ == "__main__":
    main()
