"""Export the checkpoint and a parity fixture for the in-browser demo (web/).

    python scripts/export_web.py checkpoints/day2_shakespeare.npz

Writes (all committed, regenerate with the command above):

    web/public/model/day2_shakespeare.bin    every parameter as raw little-endian float16,
                                             concatenated in manifest order (the checkpoint
                                             already stores float16, so this is lossless)
    web/public/model/day2_shakespeare.json   manifest: format, config, vocabulary, and
                                             {name, shape, offset, size} per tensor
    web/public/day3_attention.json           copy of results/day3_attention.json
    web/test/fixtures/parity.json            NumPy reference values for the vitest
                                             parity tests: full logits and attention
                                             maps (float64 model), sampling
                                             distributions, a greedy continuation

The browser computes in float64 (JavaScript numbers), so the reference is the same
float16 weights loaded into a float64 NumPy model. Logits of the float32 model that
scripts/generate.py uses are included too, to report that gap separately.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from tiny_transformer import Config, TinyTransformer, load_checkpoint, probs_from_logits

ROOT = Path(__file__).resolve().parents[1]
WEB_FORMAT = "tiny-transformer-web/1"
PARITY_PROMPT = "ROMEO:\nWhat light through yonder window breaks?"
SAMPLING_CASES = [
    {"temperature": 1.0, "top_k": None, "top_p": None},
    {"temperature": 0.8, "top_k": 20, "top_p": None},
    {"temperature": 0.8, "top_k": None, "top_p": 0.9},
    {"temperature": 1.3, "top_k": 10, "top_p": 0.95},
    {"temperature": 0.0, "top_k": None, "top_p": None},
]
GREEDY_PROMPTS = [("ROMEO:", 80), (PARITY_PROMPT, 40)]


def float64_model(npz_path):
    """The checkpoint's float16 weights in a float64 model (what the browser computes)."""
    m32, tok, meta = load_checkpoint(npz_path)
    cfg = dict(meta["config"], dtype="float64")
    m64 = TinyTransformer(Config(**cfg))
    with np.load(npz_path, allow_pickle=False) as f:
        m64.load_state_dict({k[2:]: f[k] for k in f.files if k.startswith("p.")})
    return m64, m32, tok, meta


def export_weights(npz_path, bin_path, manifest_path):
    with np.load(npz_path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        names = [k for k in f.files if k.startswith("p.")]
        tensors, chunks, offset = [], [], 0
        for k in names:
            a = np.ascontiguousarray(f[k].astype("<f2"))
            tensors.append({"name": k[2:], "shape": list(a.shape), "offset": offset, "size": int(a.size)})
            chunks.append(a.tobytes())
            offset += a.size
    blob = b"".join(chunks)
    bin_path.write_bytes(blob)
    manifest = {
        "format": WEB_FORMAT,
        "checkpoint": Path(npz_path).as_posix().split("/")[-1],
        "checkpoint_sha256": hashlib.sha256(Path(npz_path).read_bytes()).hexdigest(),
        "weights": bin_path.name,
        "weights_sha256": hashlib.sha256(blob).hexdigest(),
        "dtype": "float16",
        "num_params": offset,
        "config": meta["config"],
        "vocab": meta["vocab"],
        "val_loss": meta.get("val_loss"),
        "full_val_loss": meta.get("full_val_loss"),
        "steps": meta.get("steps"),
        "tensors": tensors,
    }
    manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    return manifest


def build_fixture(m64, m32, tok):
    ids = tok.encode(PARITY_PROMPT)
    logits, attn = m64.forward(ids[None, :], return_attn=True)
    logits = logits[0]
    last = logits[-1]
    T = len(ids)
    fx = {
        "prompt": PARITY_PROMPT,
        "ids": [int(i) for i in ids],
        "logits": [[float(v) for v in row] for row in logits],
        # lower triangle only: attn[l][h][i] has i + 1 weights
        "attn": [[[[float(v) for v in a[0, h, i, : i + 1]] for i in range(T)]
                  for h in range(a.shape[1])] for a in attn],
        "logits_float32_last": [float(v) for v in m32.forward(ids[None, :])[0, -1]],
        "sampling": [dict(case, probs=[float(v) for v in probs_from_logits(
            last, case["temperature"], case["top_k"], case["top_p"])]) for case in SAMPLING_CASES],
        "greedy": [],
    }
    for prompt, n in GREEDY_PROMPTS:
        out = m64.generate(tok.encode(prompt), n, np.random.default_rng(0), temperature=0)
        fx["greedy"].append({"prompt": prompt, "n": n, "text": tok.decode(out[0])})
    return fx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", nargs="?", default=str(ROOT / "checkpoints" / "day2_shakespeare.npz"))
    ap.add_argument("--out", default=str(ROOT / "web"), help="web/ directory to write into")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "public" / "model").mkdir(parents=True, exist_ok=True)
    (out / "test" / "fixtures").mkdir(parents=True, exist_ok=True)
    stem = Path(args.checkpoint).stem
    manifest = export_weights(args.checkpoint, out / "public" / "model" / f"{stem}.bin",
                              out / "public" / "model" / f"{stem}.json")
    shutil.copyfile(ROOT / "results" / "day3_attention.json", out / "public" / "day3_attention.json")
    m64, m32, tok = float64_model(args.checkpoint)[:3]
    fx = build_fixture(m64, m32, tok)
    (out / "test" / "fixtures" / "parity.json").write_text(json.dumps(fx, separators=(",", ":")) + "\n")
    print(f"{manifest['num_params']:,} params -> {stem}.bin ({manifest['num_params'] * 2:,} bytes), "
          f"sha256 {manifest['weights_sha256'][:12]}")
    print(f"parity fixture: {len(fx['ids'])} tokens, {len(fx['sampling'])} sampling cases, "
          f"{len(fx['greedy'])} greedy continuations")


if __name__ == "__main__":
    main()
