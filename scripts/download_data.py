"""Download Tiny Shakespeare (public, ~1.1 MB) into ./data (gitignored)."""

import argparse

from tiny_transformer.data import DEFAULT_DATA_DIR, SHAKESPEARE_URL, download_shakespeare, sha256

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--url", default=SHAKESPEARE_URL)
    args = ap.parse_args()
    path = download_shakespeare(args.data_dir, args.url)
    text = path.read_text(encoding="utf-8")
    print(f"{path}: {len(text):,} chars, {len(set(text))} distinct, sha256 {sha256(path)}")
